"""The slow part of a run, in processes of its own (spec section 2.1 and ADR-5).

    python -m offdiagonal.worker <run_id>

This starts a second process that does the work, and only watches over it. A thread could not do
that: while a library such as umap is busy, no other Python code in its process may get a turn,
so the heartbeat would stop and the time limit would not be noticed.

Only the second process loads the slow libraries, and nothing else may load umap.
"""

import argparse
import logging
import os
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from offdiagonal.core.compare import PAIRS, pair_rows
from offdiagonal.core.loading import load_predictions, quote
from offdiagonal.core.logs import describe_crash, log_to_stderr
from offdiagonal.core.reading import Limits, LoadError, unsupported
from offdiagonal.core.split import inherit_split, item_keys, normalise, split_rows
from offdiagonal.core.store import (
    NotFoundError,
    Run,
    RunEndedError,
    Split,
    Store,
    is_disk_full,
)
from offdiagonal.core.thumbs import save_thumbs
from offdiagonal.runs import start_next, time_limit, worker_command

HEARTBEAT_SECONDS = 5.0

logger = logging.getLogger("offdiagonal.worker")  # __name__ is "__main__" in the real process


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="offdiagonal.worker")
    parser.add_argument("run_id")
    parser.add_argument("--process", action="store_true", help="do the work, without a watcher")
    arguments = parser.parse_args(argv)
    log_to_stderr()  # which is the run's log
    logger.setLevel(logging.INFO)
    try:
        store = Store()
        if arguments.process:
            _work(store, arguments.run_id)
        else:
            supervise(store, arguments.run_id)
    except Exception as error:
        logger.error("Stopped by an error\n%s", describe_crash(error))
        return 1
    return 0


def supervise(store: Store, run_id: str, limit_seconds: float | None = None) -> None:
    """Claim a waiting run, have it processed, and see to it that it ends in one way or another."""
    if not store.claim_run(run_id, os.getpid()):
        logger.info("Nothing to do: another process has this run, or is busy with a different one")
        return
    try:
        _watch(store, run_id, time_limit() * 60 if limit_seconds is None else limit_seconds)
    except (NotFoundError, RunEndedError):
        logger.info("The run was ended or deleted by another process")
    except Exception as error:
        logger.error("The watcher failed\n%s", describe_crash(error))
    try:
        if store.get_run(run_id).status == "running":
            logger.error("The process that did the work is gone")
            store.interrupt_run(run_id)
        if store.get_run(run_id).status != "ready":
            store.discard_files(run_id)
    except (NotFoundError, RunEndedError):
        pass
    start_next(store)


def _watch(store: Store, run_id: str, limit_seconds: float) -> None:
    deadline = time.monotonic() + limit_seconds
    process = _start_work(run_id)
    try:
        while True:
            try:
                process.wait(timeout=min(HEARTBEAT_SECONDS, max(deadline - time.monotonic(), 0)))
                return
            except subprocess.TimeoutExpired:
                pass
            if time.monotonic() >= deadline:
                _stop(process)
                store.discard_files(run_id)
                store.fail_run(
                    run_id,
                    "TIMEOUT",
                    f"Processing took longer than {limit_seconds / 60:.0f} minutes, which is the "
                    "limit. Load fewer rows, or raise OFFDIAGONAL_WORKER_TIMEOUT",
                )
                return
            try:
                if not store.beat(run_id):
                    if store.get_run(run_id).status == "ready":
                        return  # it finished just now
                    raise RunEndedError(run_id)
            except sqlite3.OperationalError:
                logger.warning("The database was busy, so a heartbeat was skipped")
    finally:
        _stop(process)


def _start_work(run_id: str) -> subprocess.Popen[bytes]:
    # Below other programs, so the computer stays pleasant to use.
    flags = subprocess.BELOW_NORMAL_PRIORITY_CLASS if sys.platform == "win32" else 0
    return subprocess.Popen(  # noqa: S603 - a fixed command, and an ID from the database
        worker_command(run_id, "--process"), stdin=subprocess.DEVNULL, creationflags=flags
    )


def _stop(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        process.kill()
        process.wait()


def _work(store: Store, run_id: str) -> None:
    if sys.platform != "win32":
        os.nice(10)
    threading.Thread(target=_exit_if_abandoned, args=(store, run_id), daemon=True).start()
    process_run(store, run_id)


def _exit_if_abandoned(store: Store, run_id: str) -> None:
    """Stop if the watcher is gone or the run was ended. Nobody would use the result."""
    times_missing = 0
    while times_missing < 2:  # just after the computer wakes up, one heartbeat may be late
        time.sleep(HEARTBEAT_SECONDS)
        try:
            times_missing = 0 if store.has_worker(run_id) else times_missing + 1
        except sqlite3.OperationalError:
            continue
    logger.error("Stopped, because nothing is watching over this process any more")
    os._exit(1)


def process_run(store: Store, run_id: str) -> Run:
    """Take a run whose rows or file are saved, and make it ready to explore."""
    try:
        return _process(store, run_id)
    except (NotFoundError, RunEndedError):
        raise  # someone else ended it, so there is nothing to record
    except Exception as error:
        store.discard_files(run_id)  # first, because the disk may be full
        store.fail_run(run_id, *_explain(error))
        raise


def _explain(error: Exception) -> tuple[str, str]:
    """A code and a message. Not the error's own message, which could quote a held-out row."""
    if isinstance(error, MemoryError):
        return "OUT_OF_MEMORY", "There was not enough memory. Close other programs or load less"
    if isinstance(error, LoadError):
        return error.code, str(error)  # written for the user, and quotes no rows
    if is_disk_full(error):
        return "DISK_FULL", "The disk is full. Make some space and load the data again"
    return "INTERNAL", f"Processing stopped with {type(error).__name__}"


def _process(store: Store, run_id: str) -> Run:
    # Slow to import, so only here: the watcher and the server load this module too.
    from offdiagonal.core.cluster import (
        UNCLUSTERED,
        cluster_rows,
        name_clusters,
        name_clusters_by_label,
    )
    from offdiagonal.core.models import TFIDF
    from offdiagonal.core.project import MAP_MAX, project

    def begin(stage: str, progress: float) -> None:
        store.set_stage(run_id, stage, progress)
        logger.info("Now %s", stage)

    config = store.get_run(run_id).config
    seed = int(config["seed"])

    warnings: Sequence[str] = ()
    if file := store.source_file(run_id):
        begin("reading the file", 0.0)
        loaded = load_predictions(file, config["columns"])
        rows, warnings = loaded.rows, loaded.warnings
    else:
        rows = store.load_rows(run_id)

    blocks: Sequence[NDArray[np.float32]] = ()
    if "image" in rows:
        begin("reading the images", 0.01)
        rows, blocks, notes = _read_images(store, run_id, rows)
        warnings = [*warnings, *notes]
    store.forget_sources(run_id)

    begin("splitting", 0.05)
    keys = item_keys(rows)
    is_error = np.array(rows["y_true"]) != np.array(rows["y_pred"])
    if older := config.get("compare_with"):
        old_rows, old_split = _load_older(store, older)
        pairs, notes = pair_rows(rows, old_rows)
        warnings = [*warnings, *notes]
        store.save_arrays(run_id, PAIRS, {"old_row": pairs.old_row, "was_error": pairs.was_error})
        confirm = inherit_split(keys, is_error, seed, item_keys(old_rows), old_split.confirm)
    else:
        confirm = split_rows(keys, is_error, seed)
    store.save_split(run_id, Split(seed, confirm))
    if warnings:
        labels = np.array([rows["y_true"], rows["y_pred"]])
        held_out = set(labels.ravel().tolist()) - set(labels[:, ~confirm].ravel().tolist())
        store.save_warnings(run_id, _hide(held_out, warnings))

    if len({normalise(key) for key in keys}) < 2:
        # Identical texts have no similarities to draw, so they share one spot, in no group.
        positions = np.full((len(keys), 2), (MAP_MAX + 1) // 2, dtype=np.uint16)
        clusters = np.full(len(keys), UNCLUSTERED, dtype=np.int32)
    else:
        begin("embedding", 0.1)
        vectors = _embed(rows, blocks, seed, config.get("embedder", TFIDF))
        begin("clustering", 0.2)
        clusters = cluster_rows(vectors)
        begin("drawing the map", 0.3)
        positions, _ = project(vectors, seed)

    if "text" in rows:
        names = name_clusters(rows["text"], clusters, confirm)
    else:
        names = name_clusters_by_label(rows["y_true"], clusters, confirm)
    store.save_arrays(run_id, "coords", {"xy": positions})
    rows["cluster"] = clusters.tolist()
    rows["cluster_name"] = [names.get(number) for number in rows["cluster"]]
    store.save_rows(run_id, rows)
    logger.info("Done")
    return store.finish_run(run_id, n_rows=len(keys), n_errors=int(is_error.sum()))


def _read_images(
    store: Store, run_id: str, rows: dict[str, list[Any]]
) -> tuple[dict[str, list[Any]], Sequence[NDArray[np.float32]], list[str]]:
    """Read the images of a run. Returns only the rows that have one, with what was measured."""
    from offdiagonal.core.images import load_images

    limit = Limits.from_environment().max_images
    if len(rows["image"]) > limit:
        raise unsupported(
            f"The file has more than {limit:,} images, which is the limit. Use a random sample of "
            "the rows, or raise OFFDIAGONAL_MAX_IMAGES"
        )
    folder = store.image_folder(run_id)
    if folder is None:
        raise unsupported("It is not known where the images are. Load the file again")

    def show(share: float) -> None:
        store.set_stage(run_id, f"reading the images ({share:.0%})", 0.01 + 0.04 * share)

    loaded = load_images(rows["image"], folder, show)
    if not loaded.kept:
        raise unsupported(f"None of the images could be used. {' '.join(loaded.warnings)}")
    kept = {name: [values[row] for row in loaded.kept] for name, values in rows.items()}
    if kept["y_true"] == kept["y_pred"]:
        raise LoadError(
            "NO_ERRORS_FOUND",
            "All rows whose image could be read were predicted right, so there are no errors to "
            f"look at. {' '.join(loaded.warnings)}",
        )
    save_thumbs(store, run_id, loaded.thumbs)
    return {**kept, **loaded.columns}, loaded.blocks, loaded.warnings


def _embed(
    rows: dict[str, list[Any]], blocks: Sequence[NDArray[np.float32]], seed: int, embedder: str
) -> NDArray[np.float32]:
    if "text" in rows:
        from offdiagonal.core.embed import embed

        return embed(rows["text"], seed, embedder)
    from offdiagonal.core.images import embed_images

    return embed_images(blocks, seed)


def _load_older(store: Store, run_id: str) -> tuple[dict[str, list[Any]], Split]:
    try:
        store.get_run(run_id)
        return store.load_rows(run_id), store.load_split(run_id)
    except (NotFoundError, FileNotFoundError) as error:
        raise LoadError(
            "NOT_COMPARABLE", "The run to compare with was deleted in the meantime"
        ) from error


def _hide(labels: Iterable[str], warnings: Sequence[str]) -> list[str]:
    """Take out labels that only held-out rows have. The warnings are shown to the agent."""
    hidden = list(warnings)
    for label in labels:
        hidden = [text.replace(quote(label), "(a label in the held-out half)") for text in hidden]
    return hidden


if __name__ == "__main__":
    sys.exit(main())

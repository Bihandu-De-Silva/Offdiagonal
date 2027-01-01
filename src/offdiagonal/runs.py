"""Gets runs processed, each by a worker process of its own (spec section ADR-5).

The server and the command line both use this. Nothing here may load the slow libraries.
"""

import logging
import os
import subprocess
import sys
import threading
from importlib.metadata import version

from offdiagonal.core.models import MODELS, chosen_embedder
from offdiagonal.core.reading import whole_number_setting
from offdiagonal.core.store import WORKER_LOG, JsonObject, NotFoundError, Run, RunEndedError, Store

TIME_LIMIT_MINUTES = 15

logger = logging.getLogger(__name__)


def run_config(seed: int = 0, compare_with: str | None = None) -> JsonObject:
    """The settings that decide what a run looks like. The same data and settings give one run.

    `compare_with` is the run of an older model on the same rows. Raises LoadError if the chosen
    embedder can't be used.
    """
    embedder = chosen_embedder()
    # A different version of any of these can draw a different map.
    packages = ("offdiagonal", "scikit-learn", "umap-learn")
    versions = {package: version(package) for package in packages}
    if embedder in MODELS:
        versions |= {"model2vec": version("model2vec"), embedder: MODELS[embedder].revision}
    config = {"seed": seed, "embedder": embedder, "versions": versions}
    return {**config, "compare_with": compare_with} if compare_with else config


def is_image_run(run: Run) -> bool:
    return "image" in run.config.get("columns", {})


def start_next(store: Store) -> None:
    """Start a worker for the oldest waiting run, unless one is busy. Safe to call at any time."""
    run_id = store.next_to_start()
    if run_id is None:
        return
    try:
        _start_worker(store, run_id)
    except OSError as error:
        logger.warning("The worker could not be started: %s", type(error).__name__)
        try:
            reason = f"The worker process could not be started ({type(error).__name__})"
            store.fail_run(run_id, "INTERNAL", reason)
        except (NotFoundError, RunEndedError):
            pass  # someone else dealt with it


def time_limit() -> int:
    """How many minutes a run may take. Raises LoadError if the setting is not a number."""
    return whole_number_setting("OFFDIAGONAL_WORKER_TIMEOUT", TIME_LIMIT_MINUTES)


def worker_command(run_id: str, *options: str) -> list[str]:
    # -P: never load code from the current folder, which could hold a file such as json.py.
    return [sys.executable, "-P", "-m", "offdiagonal.worker", run_id, *options]


def _start_worker(store: Store, run_id: str) -> None:
    """Start a process that outlives this one, so closing the chat app doesn't lose the work."""
    folder = store.folder.absolute()
    environment = {**os.environ, "OFFDIAGONAL_HOME": str(folder)}
    with (store.run_folder(run_id) / WORKER_LOG).open("ab") as log:

        def start(flags: int = 0) -> subprocess.Popen[bytes]:
            return subprocess.Popen(  # noqa: S603 - a fixed command, and an ID from the database
                worker_command(run_id),
                stdin=subprocess.DEVNULL,
                stdout=log,  # never ours, which belongs to the protocol
                stderr=log,
                cwd=folder,
                env=environment,
                start_new_session=True,  # has no effect on Windows
                creationflags=flags,
            )

        if sys.platform == "win32":
            # Without its own hidden console, a black window would appear.
            flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
            try:
                worker = start(flags | subprocess.CREATE_BREAKAWAY_FROM_JOB)
            except PermissionError:
                # The chat app insists that its processes end when it does. Then a run that is
                # cut off becomes "interrupted".
                worker = start(flags)
        else:
            worker = start()
    # Someone has to wait for a process that ends, or the system keeps it listed.
    threading.Thread(target=worker.wait, daemon=True).start()


def describe_progress(run: Run) -> str:
    if run.status == "queued":
        return "The run is waiting to start."
    return f"The run is {run.progress:.0%} done, now {run.stage}."

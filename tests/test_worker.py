import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Generator
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from mcp import Client

from offdiagonal import runs, worker
from offdiagonal.core import store as store_module
from offdiagonal.core.cluster import UNCLUSTERED
from offdiagonal.core.store import Run, Store
from offdiagonal.demo import generate, queue_demo_run
from offdiagonal.server.app import mcp

# Python runs a module with this name whenever it starts, so it also reaches the worker. Any
# attempt to use the network is an error, and each process leaves a file to show it was checked.
OFFLINE = """
import os, sys
def refuse(event, arguments):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.gethostbyname"):
        raise RuntimeError(f"Tried to use the network: {event}")
sys.addaudithook(refuse)
open(os.path.join(os.path.dirname(__file__), f"{os.getpid()}.checked"), "w").close()
"""
DEMO = "from offdiagonal.cli import main; raise SystemExit(main(['demo']))"


def run_demo(home: Path) -> str:
    offline = home / "offline"
    offline.mkdir(exist_ok=True)
    (offline / "sitecustomize.py").write_text(OFFLINE)
    result = subprocess.run(  # noqa: S603 - runs only the script above
        [sys.executable, "-c", DEMO],
        env={**os.environ, "OFFDIAGONAL_HOME": str(home), "PYTHONPATH": str(offline)},
        capture_output=True,
        text=True,
        timeout=400,  # loading umap for the first time compiles it, which is slow
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.fixture(scope="module")
def demos(tmp_path_factory: pytest.TempPathFactory) -> tuple[Store, Store]:
    """Two demo runs built separately, each by its own process with its own data folder."""
    folders = [tmp_path_factory.mktemp("demo") for _ in range(2)]
    for folder in folders:
        run_demo(folder)
    return Store(folders[0]), Store(folders[1])


def new_run(store: Store, texts: list[str]) -> Run:
    run = store.create_run("Test", "test.csv", "abc123", {"seed": 0})
    labels = ["a"] * len(texts)
    store.save_rows(run.run_id, {"text": texts, "y_true": labels, "y_pred": ["b", *labels[1:]]})
    return run


def test_the_demo_command_builds_a_complete_run(demos: tuple[Store, Store]) -> None:
    store = demos[0]
    (run,) = store.list_runs()
    rows = store.load_rows(run.run_id)
    demo = generate(0)

    assert (run.status, run.n_rows) == ("ready", len(demo.rows))
    # The command, the watcher and the process that does the work.
    assert len(list((store.folder / "offline").glob("*.checked"))) >= 3
    assert run.n_errors == sum(row.y_true != row.y_pred for row in demo.rows)
    assert rows["text"] == [row.text for row in demo.rows]
    assert len(store.load_split(run.run_id).confirm) == len(demo.rows)
    xy = store.load_arrays(run.run_id, "coords")["xy"]
    assert (xy.dtype, xy.shape) == (np.uint16, (len(demo.rows), 2))
    assert (xy.min(), xy.max()) == (0, 4095)
    for number, name in zip(rows["cluster"], rows["cluster_name"], strict=True):
        assert (name is None) == (number == UNCLUSTERED)


def test_the_same_data_gives_the_same_map(demos: tuple[Store, Store]) -> None:
    first, second = ((store, store.list_runs()[0].run_id) for store in demos)
    assert first[0].load_rows(first[1]) == second[0].load_rows(second[1])
    np.testing.assert_array_equal(
        first[0].load_arrays(first[1], "coords")["xy"],
        second[0].load_arrays(second[1], "coords")["xy"],
    )


@pytest.mark.anyio
async def test_the_whole_analysis_works_in_a_text_only_client(
    demos: tuple[Store, Store], monkeypatch: pytest.MonkeyPatch
) -> None:
    """As an agent in a terminal would do it, following only what the tools say."""
    monkeypatch.setenv("OFFDIAGONAL_HOME", str(demos[0].folder))
    texts: list[str] = []
    async with Client(mcp) as client:

        async def ask(tool: str, **arguments: object) -> dict[str, Any]:
            result = await client.call_tool(tool, arguments)
            texts.append(str(result.content))
            assert not result.is_error, result.content
            return result.structured_content or {}

        run_id = (await ask("load_predictions", path="demo"))["run_id"]
        assert (await ask("get_run", run_id=run_id))["accuracy"] > 0.8
        opened = await ask("open_error_map", run_id=run_id)
        cluster_id = int(re.findall(r"cluster (\d+) \(", opened["summary"])[0])
        assert "select_rows" in opened["summary"]
        cluster = await ask("select_rows", run_id=run_id, cluster_id=cluster_id)
        assert cluster["n_errors"] > 0
        assert (await ask("describe_selection", run_id=run_id))["differences"]

        rule = {"field": "word_count", "op": "lte", "value": 5}
        await ask("select_rows", run_id=run_id, rule=rule)
        described = await ask("describe_selection", run_id=run_id)
        assert described["inside"]["error_rate"] > 0.3
        tested = await ask(
            "test_hypothesis", run_id=run_id, statement="Short", selection_id="latest"
        )
        assert (tested["verdict"], tested["rule"]) == ("supported", rule)
        saved = await ask(
            "save_failure_mode",
            **{"run_id": run_id, "name": "Very short", "severity": "high"},
            test_id=tested["test_id"],
        )
        assert saved["failure_mode"]["evidence"] == "supported"
    assert not re.search(r"\b(press|click|button|the user sees)\b", " ".join(texts), re.IGNORECASE)


def test_a_finished_demo_is_not_built_again(demos: tuple[Store, Store]) -> None:
    assert "already exists" in run_demo(demos[0].folder)
    assert len(demos[0].list_runs()) == 1


def test_three_of_the_four_planted_patterns_group_on_the_map(demos: tuple[Store, Store]) -> None:
    """The fourth, very_short, spreads out: those tickets share a length, not a topic."""
    store = demos[0]
    xy = store.load_arrays(store.list_runs()[0].run_id, "coords")["xy"].astype(np.float64)
    demo = generate(0)
    group_of = {row_id: group.name for group in demo.truth.groups for row_id in group.row_ids}
    groups = np.array([group_of.get(row.id, "ordinary") for row in demo.rows])

    def share_of_neighbours(name: str) -> float:
        """Of the 15 tickets nearest to each member, how many are members too?"""
        shares: list[float] = []
        for row in np.flatnonzero(groups == name):
            distance = ((xy - xy[row]) ** 2).sum(axis=1)
            distance[row] = np.inf
            shares.append(float((groups[np.argsort(distance)[:15]] == name).mean()))
        return float(np.mean(shares))

    for name in ("quoted_ticket", "error_log", "call_transcript"):
        assert share_of_neighbours(name) > 0.9, name


@pytest.mark.parametrize("texts", [["same", "Same "] * 20, ["only one"]])
def test_identical_texts_share_one_spot(tmp_path: Path, texts: list[str]) -> None:
    store = Store(tmp_path)
    run = worker.process_run(store, new_run(store, texts).run_id)

    assert (run.status, run.n_rows, run.n_errors) == ("ready", len(texts), 1)
    assert set(store.load_rows(run.run_id)["cluster"]) == {UNCLUSTERED}
    xy = store.load_arrays(run.run_id, "coords")["xy"]
    assert xy.tolist() == [[2048, 2048]] * len(texts)


def test_a_failure_is_recorded_without_quoting_any_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(texts: list[str], seed: int, embedder: str) -> None:
        raise ValueError(f"could not handle {texts[0]}")

    monkeypatch.setattr("offdiagonal.core.embed.embed", fail)
    store = Store(tmp_path)
    run_id = new_run(store, ["private text", "another"]).run_id
    with pytest.raises(ValueError, match="private text"):
        worker.process_run(store, run_id)

    run = store.get_run(run_id)
    assert (run.status, run.stage, run.error_code) == ("failed", "embedding", "INTERNAL")
    assert run.error_message == "Processing stopped with ValueError"


def test_a_full_disk_is_reported_and_the_run_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Store(tmp_path)
    run_id = new_run(store, ["same"] * 3).run_id

    def fail(*_: object) -> None:
        raise OSError(28, "No space left on device", "/home/me/secret")

    monkeypatch.setattr(store, "save_arrays", fail)
    with pytest.raises(OSError, match="No space"):
        worker.process_run(store, run_id)
    run = store.get_run(run_id)
    assert (run.status, run.error_code) == ("failed", "DISK_FULL")
    assert "disk is full" in (run.error_message or "")
    assert list(store.run_folder(run_id).iterdir()) == []


# The worker process


def wait_for(condition: Callable[[], bool], seconds: float = 60) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "It took too long"
        time.sleep(0.05)


def pretend_work(script: str) -> Callable[[str], subprocess.Popen[bytes]]:
    """Stands in for the process that does the work."""

    def start(_: str) -> subprocess.Popen[bytes]:
        return subprocess.Popen([sys.executable, "-c", script])  # noqa: S603

    return start


SLEEP = "import time; time.sleep(60)"


def test_a_worker_logs_its_work_and_starts_the_run_that_waited(tmp_path: Path) -> None:
    store = Store(tmp_path)
    first, second = (new_run(store, ["same"] * 3).run_id for _ in range(2))
    runs.start_next(store)
    wait_for(lambda: store.get_run(second).status == "ready")

    assert store.get_run(first).status == "ready"
    for run_id in (first, second):
        log = (store.run_folder(run_id) / "worker.log").read_text()
        assert "Now splitting" in log
        assert "Done" in log
        assert str(tmp_path) not in log


def test_a_crash_is_logged_without_rows_or_paths(tmp_path: Path) -> None:
    store = Store(tmp_path)
    run_id = new_run(store, ["private text"]).run_id
    (store.run_folder(run_id) / "rows.parquet").write_bytes(b"private text")
    runs.start_next(store)
    wait_for(lambda: store.get_run(run_id).status == "failed")
    wait_for(lambda: len(list(store.run_folder(run_id).iterdir())) == 1)
    log = (store.run_folder(run_id) / "worker.log").read_text()
    assert "offdiagonal.core.store" in log
    assert "private" not in log
    assert str(tmp_path) not in log


def test_work_that_dies_gives_interrupted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """As when the computer runs out of memory, or someone ends the process."""
    monkeypatch.setattr(worker, "_start_work", pretend_work("import os; os._exit(9)"))
    store = Store(tmp_path)
    run_id = new_run(store, ["a"]).run_id
    worker.supervise(store, run_id)
    assert store.get_run(run_id).status == "interrupted"
    assert list(store.run_folder(run_id).iterdir()) == []


def test_the_time_limit_stops_the_work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(worker, "_start_work", pretend_work(SLEEP))
    store = Store(tmp_path)
    run_id = new_run(store, ["a"]).run_id
    started = time.monotonic()
    worker.supervise(store, run_id, limit_seconds=0.2)
    assert time.monotonic() - started < 10
    run = store.get_run(run_id)
    assert (run.status, run.error_code) == ("failed", "TIMEOUT")
    assert "OFFDIAGONAL_WORKER_TIMEOUT" in (run.error_message or "")
    assert list(store.run_folder(run_id).iterdir()) == []


def test_work_goes_on_past_a_heartbeat_and_stops_when_the_run_is_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(worker, "_start_work", pretend_work(SLEEP))
    monkeypatch.setattr(worker, "HEARTBEAT_SECONDS", 0.05)
    store = Store(tmp_path)
    run_id = new_run(store, ["a"]).run_id
    beats: list[bool] = []
    beat = store.beat

    def count_beats(run_id: str) -> bool:
        if len(beats) == 3:
            store.delete_run(run_id)
        beats.append(beat(run_id))
        return beats[-1]

    monkeypatch.setattr(store, "beat", count_beats)
    worker.supervise(store, run_id)
    assert beats == [True, True, True, False]
    assert store.list_runs() == []


def test_work_without_a_watcher_stops_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Stopped(Exception):
        pass

    def stop(_: int) -> None:
        raise Stopped

    monkeypatch.setattr(worker, "HEARTBEAT_SECONDS", 0.01)
    monkeypatch.setattr(worker.os, "_exit", stop)
    store = Store(tmp_path)
    run_id = new_run(store, ["a"]).run_id
    store.claim_run(run_id, 1)
    monkeypatch.setattr(store_module, "STALE_AFTER", timedelta(seconds=0.3))
    started = time.monotonic()
    with pytest.raises(Stopped):
        worker._exit_if_abandoned(store, run_id)  # pyright: ignore[reportPrivateUsage]
    assert time.monotonic() - started > 0.25


def test_a_worker_that_cannot_be_started_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Store(tmp_path)
    run_id = new_run(store, ["a"]).run_id
    monkeypatch.setattr(sys, "executable", str(tmp_path / "missing"))
    runs.start_next(store)
    assert "FileNotFoundError" in (store.get_run(run_id).error_message or "")


@pytest.fixture
def busy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[tuple[Store, str]]:
    """A real worker in the middle of the demo data, and a data folder the server uses too."""
    monkeypatch.setenv("OFFDIAGONAL_HOME", str(tmp_path))
    store = Store()
    run_id = queue_demo_run(store).run_id
    runs.start_next(store)
    wait_for(lambda: store.get_run(run_id).stage not in (None, "starting"))
    yield store, run_id
    if store.get_run(run_id).status == "running":
        store.interrupt_run(run_id)  # the worker notices this and stops


def test_killing_the_worker_gives_interrupted(
    busy: tuple[Store, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run_id = busy
    pid = store.get_run(run_id).worker_pid
    assert pid
    os.kill(pid, signal.SIGTERM)  # on Windows, this ends a process at once
    monkeypatch.setattr(store_module, "STALE_AFTER", timedelta(seconds=1))
    # The process that does the work may still report a new stage a few times.
    wait_for(lambda: store.next_to_start() is None and store.get_run(run_id).status != "running")
    assert store.get_run(run_id).status == "interrupted"


@pytest.mark.anyio
async def test_other_tools_answer_quickly_while_a_run_is_processed(
    busy: tuple[Store, str],
) -> None:
    store, run_id = busy
    other = worker.process_run(store, new_run(store, ["same"] * 3).run_id).run_id
    async with Client(mcp) as client:
        for _ in range(5):
            for arguments in ({"run_id": other}, {"run_id": run_id}, {}):
                started = time.monotonic()
                result = await client.call_tool("get_run", arguments)
                assert time.monotonic() - started < 1
                assert not result.is_error
    assert store.get_run(run_id).status == "running"

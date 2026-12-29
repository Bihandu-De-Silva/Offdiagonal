import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from offdiagonal import worker
from offdiagonal.core.cluster import UNCLUSTERED
from offdiagonal.core.store import Run, Store
from offdiagonal.demo import generate

# Runs the real command in a new process, where any attempt to use the network is an error.
OFFLINE_DEMO = """
import sys
def refuse(event, arguments):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.gethostbyname"):
        raise RuntimeError(f"Tried to use the network: {event}")
sys.addaudithook(refuse)
from offdiagonal.cli import main
sys.exit(main(["demo"]))
"""


def run_demo(home: Path) -> str:
    result = subprocess.run(  # noqa: S603 - runs only the script above
        [sys.executable, "-c", OFFLINE_DEMO],
        env={**os.environ, "OFFDIAGONAL_HOME": str(home)},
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
    def fail(texts: list[str], seed: int) -> None:
        raise ValueError(f"could not handle {texts[0]}")

    monkeypatch.setattr(worker, "embed", fail)
    store = Store(tmp_path)
    run_id = new_run(store, ["private text", "another"]).run_id
    with pytest.raises(ValueError, match="private text"):
        worker.process_run(store, run_id)

    run = store.get_run(run_id)
    assert (run.status, run.stage, run.error_code) == ("failed", "embedding", "INTERNAL")
    assert run.error_message == "Processing stopped with ValueError"

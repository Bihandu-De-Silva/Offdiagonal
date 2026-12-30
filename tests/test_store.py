import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from platformdirs import user_data_path

from offdiagonal.core import store as store_module
from offdiagonal.core.store import (
    MIGRATIONS,
    NewerDatabaseError,
    NotFoundError,
    Run,
    Split,
    SplitExistsError,
    Store,
    data_folder,
)

TRIANGLE = {"kind": "polygon", "points": [[0, 0], [10, 0], [0, 10]]}

# Each process says it is ready, then waits, so that they all start working at the same moment.
WAIT_FOR_START = """
import sys
from pathlib import Path
from offdiagonal.core.store import Store
print("ready", flush=True)
sys.stdin.readline()
store = Store(Path(sys.argv[1]))
"""
SAVE_100 = """
for _ in range(100):
    store.create_selection(sys.argv[2], {}, "view", 1, 0)
"""


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "data")


@pytest.fixture
def run(store: Store) -> Run:
    return new_run(store)


def new_run(store: Store) -> Run:
    return store.create_run("Demo", "demo.csv", "abc123", {"seed": 0})


def run_together(script: str, count: int, *arguments: str) -> None:
    processes = [
        subprocess.Popen(  # noqa: S603 - runs only the scripts above
            [sys.executable, "-c", script, *arguments],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(count)
    ]
    try:
        for process in processes:
            assert process.stdout
            assert process.stdout.readline() == "ready\n"
        for process in processes:
            assert process.stdin
            process.stdin.write("\n")
            process.stdin.flush()
        for process in processes:
            _, errors = process.communicate(timeout=60)
            assert process.returncode == 0, errors
    finally:
        for process in processes:
            process.kill()


def test_every_connection_has_the_required_settings(store: Store) -> None:
    for _ in range(2):
        with store.connect() as connection:
            assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            assert connection.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
            assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1


def test_state_survives_reopening(store: Store, run: Run) -> None:
    selection = store.create_selection(run.run_id, TRIANGLE, "view", 7, 3)

    reopened = Store(store.folder)

    assert reopened.get_run(run.run_id) == run
    assert reopened.get_selection(run.run_id) == selection
    assert (run.status, run.config) == ("queued", {"seed": 0})
    assert (selection.region, selection.n_rows, selection.n_errors) == (TRIANGLE, 7, 3)


def test_the_data_folder_can_be_moved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OFFDIAGONAL_HOME", str(tmp_path / "elsewhere"))
    assert Store().folder == tmp_path / "elsewhere"


def test_on_windows_the_data_folder_is_outside_app_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Packaged apps get a private copy of AppData, so a terminal and a chat app would differ."""
    monkeypatch.delenv("OFFDIAGONAL_HOME", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(sys, "platform", "win32")
    assert data_folder() == tmp_path / ".offdiagonal"


def test_elsewhere_the_data_folder_is_the_usual_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OFFDIAGONAL_HOME", raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    assert data_folder() == user_data_path("offdiagonal", appauthor=False)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no permission bits")
def test_only_the_current_user_can_read_the_data(store: Store, run: Run) -> None:
    for path in (store.folder, store.run_folder(run.run_id)):
        assert path.stat().st_mode & 0o777 == 0o700
    assert (store.folder / "offdiagonal.db").stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("source", ["/home/me/tickets.csv", r"C:\Users\me\tickets.csv"])
def test_only_the_file_name_of_the_source_is_kept(store: Store, source: str) -> None:
    assert store.create_run("Mine", source, "abc123", {}).source_name == "tickets.csv"


def test_runs_are_listed_newest_first(store: Store) -> None:
    runs = [new_run(store) for _ in range(3)]
    assert store.list_runs() == runs[::-1]


def test_migration_adds_only_the_missing_steps(
    store: Store, run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    second = "CREATE TABLE extra (x); PRAGMA user_version = 2;"
    monkeypatch.setattr(store_module, "MIGRATIONS", (*MIGRATIONS, second))

    migrated = Store(store.folder)

    with migrated.connect() as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 2
        assert connection.execute("SELECT * FROM extra").fetchall() == []
    assert migrated.get_run(run.run_id) == run


def test_a_failed_migration_changes_nothing(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    broken = "CREATE TABLE extra (x); PRAGMA user_version = 2; NOT SQL;"
    monkeypatch.setattr(store_module, "MIGRATIONS", (*MIGRATIONS, broken))

    with pytest.raises(sqlite3.OperationalError):
        Store(store.folder)

    with store.connect() as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 1
        tables = {row["name"] for row in connection.execute("SELECT name FROM sqlite_schema")}
    assert "extra" not in tables


def test_a_newer_database_is_refused(store: Store) -> None:
    with store.connect() as connection:
        connection.execute("PRAGMA user_version = 99")
    with pytest.raises(NewerDatabaseError):
        Store(store.folder)


def test_processes_can_create_the_database_at_the_same_time(tmp_path: Path) -> None:
    # Without the retry in _use_write_ahead_log, this fails in some rounds but not all.
    for round_number in range(5):
        folder = tmp_path / str(round_number)
        run_together(WAIT_FOR_START, 6, str(folder))
        assert Store(folder).list_runs() == []


def test_two_processes_never_share_a_sequence_number(store: Store, run: Run) -> None:
    run_together(WAIT_FOR_START + SAVE_100, 2, str(store.folder), run.run_id)

    with store.connect() as connection:
        rows = connection.execute("SELECT seq FROM selections ORDER BY seq").fetchall()
    assert [row["seq"] for row in rows] == list(range(1, 201))


def test_each_run_has_its_own_latest_selection(store: Store, run: Run) -> None:
    other = new_run(store)
    first = store.create_selection(run.run_id, TRIANGLE, "view", 1, 0)
    second = store.create_selection(run.run_id, TRIANGLE, "agent", 2, 0)
    elsewhere = store.create_selection(other.run_id, TRIANGLE, "view", 3, 0)

    assert (first.seq, second.seq, elsewhere.seq) == (1, 2, 1)
    assert store.get_selection(run.run_id) == second
    assert store.get_selection(run.run_id, first.selection_id) == first
    with pytest.raises(NotFoundError):
        store.get_selection(run.run_id, elsewhere.selection_id)


def test_deleting_a_run_removes_its_rows_and_folder(store: Store, run: Run) -> None:
    kept = new_run(store)
    for run_id in (run.run_id, kept.run_id):
        store.create_selection(run_id, TRIANGLE, "view", 1, 0)
        store.save_arrays(run_id, "coords", {"xy": np.zeros((2, 2))})
        with store.connect() as connection:
            connection.execute(
                "INSERT INTO tests VALUES (?, ?, 's', '{}', 'h', 1, 1, 1, 1, 0.5, 'now')",
                (f"test_{run_id}", run_id),
            )
            connection.execute(
                "INSERT INTO failure_modes VALUES (?, ?, ?, 'n', '', 'low', 'proposed', '', '')",
                (f"mode_{run_id}", run_id, f"test_{run_id}"),
            )

    store.delete_run(run.run_id)

    with store.connect() as connection:
        owners = connection.execute(
            "SELECT run_id FROM runs UNION ALL SELECT run_id FROM selections"
            " UNION ALL SELECT run_id FROM tests UNION ALL SELECT run_id FROM failure_modes"
        ).fetchall()
    assert [row["run_id"] for row in owners] == [kept.run_id] * 4
    assert [path.name for path in (store.folder / "runs").iterdir()] == [kept.run_id]


def test_a_run_stays_listed_if_its_files_cannot_be_deleted(
    store: Store, run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(_: Path) -> None:
        raise PermissionError

    with monkeypatch.context() as patch:
        patch.setattr(store_module.shutil, "rmtree", refuse)
        with pytest.raises(PermissionError):
            store.delete_run(run.run_id)
    assert store.list_runs() == [run]

    store.delete_run(run.run_id)
    assert store.list_runs() == []


@pytest.mark.parametrize("run_id", ["run_0123456789abcdef", "../..", "", "run_0123456789abcdef\n"])
def test_unknown_runs_are_not_found(store: Store, run_id: str) -> None:
    with pytest.raises(NotFoundError):
        store.get_run(run_id)
    with pytest.raises(NotFoundError):
        store.delete_run(run_id)
    with pytest.raises(NotFoundError):
        store.create_selection(run_id, TRIANGLE, "view", 1, 0)
    with pytest.raises(NotFoundError):
        store.get_selection(run_id)


@pytest.mark.parametrize("run_id", ["../..", "/etc", "", "run_0123456789abcdef/../.."])
def test_a_run_id_cannot_point_outside_the_data_folder(store: Store, run_id: str) -> None:
    with pytest.raises(NotFoundError):
        store.run_folder(run_id)


def test_arrays_survive_a_round_trip(store: Store, run: Run) -> None:
    xy = np.array([[0, 4095], [17, 42]], dtype=np.uint16)
    store.save_arrays(run.run_id, "coords", {"xy": xy})

    loaded = store.load_arrays(run.run_id, "coords")

    assert list(loaded) == ["xy"]
    assert loaded["xy"].dtype == np.uint16
    np.testing.assert_array_equal(loaded["xy"], xy)
    assert [path.name for path in store.run_folder(run.run_id).iterdir()] == ["coords.npz"]


def test_rows_survive_a_round_trip_and_can_be_replaced(store: Store, run: Run) -> None:
    rows = {"text": ["¿Dónde está?", "two\nlines"], "meta.channel": ["email", None]}
    store.save_rows(run.run_id, rows)
    assert store.load_rows(run.run_id) == rows

    store.save_rows(run.run_id, {**rows, "cluster": [0, -1]})
    assert store.load_rows(run.run_id) == {**rows, "cluster": [0, -1]}
    assert [path.name for path in store.run_folder(run.run_id).iterdir()] == ["rows.parquet"]


def test_a_run_moves_from_queued_to_ready(store: Store, run: Run) -> None:
    running = store.set_stage(run.run_id, "embedding", 0.1)
    assert (running.status, running.stage, running.progress) == ("running", "embedding", 0.1)

    ready = store.finish_run(run.run_id, n_rows=10, n_errors=2)
    assert (ready.status, ready.stage, ready.progress) == ("ready", None, 1)
    assert (ready.n_rows, ready.n_errors) == (10, 2)
    assert store.get_run(run.run_id) == ready


def test_a_failed_run_keeps_the_stage_it_reached(store: Store, run: Run) -> None:
    store.set_stage(run.run_id, "embedding", 0.1)
    failed = store.fail_run(run.run_id, "INTERNAL", "It broke")
    assert (failed.status, failed.stage) == ("failed", "embedding")
    assert (failed.error_code, failed.error_message) == ("INTERNAL", "It broke")


def test_updating_an_unknown_run_is_an_error(store: Store) -> None:
    with pytest.raises(NotFoundError):
        store.set_stage("run_0000000000000000", "embedding", 0.1)


def test_only_a_ready_run_with_the_same_data_and_settings_is_found(store: Store, run: Run) -> None:
    assert store.find_ready_run("abc123", {"seed": 0}) is None  # still queued
    ready = store.finish_run(run.run_id, 1, 0)
    assert store.find_ready_run("abc123", {"seed": 0}) == ready
    assert store.find_ready_run("abc123", {"seed": 1}) is None
    assert store.find_ready_run("other", {"seed": 0}) is None


def test_pickled_objects_are_refused(store: Store, run: Run) -> None:
    objects = np.array([{"not": "a number"}], dtype=object)
    with pytest.raises(ValueError, match="allow_pickle"):
        store.save_arrays(run.run_id, "coords", {"xy": objects})
    assert list(store.run_folder(run.run_id).iterdir()) == []

    np.savez(store.run_folder(run.run_id) / "coords.npz", xy=objects)
    with pytest.raises(ValueError, match="allow_pickle"):
        store.load_arrays(run.run_id, "coords")


def test_a_split_is_kept_with_its_run_and_cannot_be_replaced(store: Store, run: Run) -> None:
    confirm = np.array([True, False, True])
    store.save_split(run.run_id, Split(seed=7, confirm=confirm))
    with pytest.raises(SplitExistsError):
        store.save_split(run.run_id, Split(seed=8, confirm=~confirm))

    saved = Store(store.folder).load_split(run.run_id)
    assert (saved.seed, saved.confirm.tolist()) == (7, [True, False, True])
    assert saved.confirm.dtype == np.bool_


def test_a_split_needs_an_existing_run(store: Store) -> None:
    with pytest.raises(NotFoundError):
        store.save_split("run_0000000000000000", Split(seed=0, confirm=np.array([True])))

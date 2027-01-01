from importlib.metadata import version

import pytest

from offdiagonal.cli import main
from offdiagonal.core.store import Store


def test_version_matches_the_installed_package(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(["--version"])
    assert stopped.value.code == 0
    assert capsys.readouterr().out.strip() == f"offdiagonal {version('offdiagonal')}"


def test_no_arguments_shows_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "usage: offdiagonal" in capsys.readouterr().out


def test_runs_can_be_listed_and_deleted(store: Store, capsys: pytest.CaptureFixture[str]) -> None:
    keep, gone = (store.create_run(name, "a.csv", "abc", {}).run_id for name in ("Keep", "Gone"))
    assert main(["runs", "list"]) == 0
    listed = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in listed] == [gone, keep]
    folder = store.run_folder(gone)
    assert main(["runs", "rm", gone]) == 0
    assert not folder.exists()
    assert [run.run_id for run in store.list_runs()] == [keep]
    for unknown in (gone, "../.."):
        assert main(["runs", "rm", unknown]) == 1
    assert "no such run" in capsys.readouterr().err


def test_a_run_that_is_being_prepared_is_not_deleted(store: Store) -> None:
    run_id = store.create_run("Busy", "a.csv", "abc", {}).run_id
    assert store.claim_run(run_id, 1)
    assert main(["runs", "rm", run_id]) == 1
    assert store.get_run(run_id).status == "running"

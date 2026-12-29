from importlib.metadata import version

import pytest

from offdiagonal.cli import main


def test_version_matches_the_installed_package(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(["--version"])
    assert stopped.value.code == 0
    assert capsys.readouterr().out.strip() == f"offdiagonal {version('offdiagonal')}"


def test_no_arguments_shows_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 1
    assert "usage: offdiagonal" in capsys.readouterr().out

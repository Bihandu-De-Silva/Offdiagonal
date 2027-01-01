import logging
from pathlib import Path

import pytest

from offdiagonal.core.logs import describe_crash, log_to_stderr


def crash(path: Path) -> None:
    try:
        path.read_text()
    except OSError as error:
        raise ValueError(f"private text from {path}") from error


def test_a_logged_crash_shows_the_place_but_no_message_or_path(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    root = logging.getLogger()
    before = root.handlers[:], root.level
    described = ""
    try:
        log_to_stderr()
        try:
            crash(tmp_path / "secret.csv")
        except ValueError as error:
            described = describe_crash(error)
            logging.getLogger("test").exception("It broke")
        logging.getLogger("test").info("not important")
    finally:
        root.handlers[:], root.level = before
    logged = capfd.readouterr().err
    first, rest = logged.strip().split("\n", 1)
    assert first.endswith("ERROR test: It broke")
    assert rest == described
    assert "ValueError" in described
    assert "FileNotFoundError" in described
    assert " in crash" in described
    for private in ("private text", "secret", str(tmp_path), str(Path(__file__).parent)):
        assert private not in logged

import os
import subprocess
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath

import pytest

from offdiagonal.core.folders import find_allowed_file, is_inside, names_unknown_share
from offdiagonal.core.reading import LoadError


@pytest.fixture
def allowed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An allowed folder with a file, next to a private one whose name starts the same."""
    monkeypatch.setenv("OFFDIAGONAL_HOME", str(tmp_path / "home"))
    for name in ("data", "data-private"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "file.csv").write_text("text,y_true,y_pred\n")
    folder = tmp_path / "data"
    monkeypatch.setenv("OFFDIAGONAL_ROOTS", str(folder))
    return folder


def refusal(path: str | Path) -> tuple[str, str]:
    with pytest.raises(LoadError) as caught:
        find_allowed_file(str(path))
    return caught.value.code, str(caught.value)


def link(place: Path, target: Path) -> None:
    try:
        place.symlink_to(target, target_is_directory=target.is_dir())
    except OSError:
        pytest.skip("Windows lets only administrators and developers make links")


def test_a_file_in_an_allowed_folder_is_found_by_full_or_relative_path(allowed: Path) -> None:
    (allowed / "deeper").mkdir()
    (allowed / "deeper" / "MORE.CSV").write_text("x")
    real = allowed.resolve()
    assert find_allowed_file(str(allowed / "file.csv")) == real / "file.csv"
    assert find_allowed_file("file.csv") == real / "file.csv"
    assert find_allowed_file("deeper/MORE.CSV") == real / "deeper" / "MORE.CSV"
    assert find_allowed_file("deeper/../file.csv") == real / "file.csv"


@pytest.mark.parametrize(
    "path", ["../data-private/file.csv", "../data-private/missing.csv", "../..", "~/x.csv"]
)
def test_a_relative_path_cannot_leave_the_folder(allowed: Path, path: str) -> None:
    code, message = refusal(path)
    assert code == "PATH_NOT_ALLOWED"
    assert str(allowed.resolve()) in message
    assert "OFFDIAGONAL_ROOTS" in message
    assert "data-private" not in message


@pytest.mark.usefixtures("allowed")
def test_an_impossible_name_is_refused() -> None:
    # Windows takes it for a missing file in the allowed folder. Either answer gives nothing away.
    assert refusal("\0")[0] in ("PATH_NOT_ALLOWED", "UNSUPPORTED_FILE")


def test_a_folder_with_a_similar_name_is_not_allowed(allowed: Path) -> None:
    private = allowed.parent / "data-private"
    outside = refusal(private / "file.csv")
    assert outside[0] == "PATH_NOT_ALLOWED"
    # The same words, so nobody can find out which files exist.
    assert refusal(private / "missing.csv") == outside
    assert refusal(allowed / ".." / "data-private" / "file.csv") == outside


def test_links_are_followed_before_the_check(allowed: Path) -> None:
    private = allowed.parent / "data-private"
    link(allowed / "innocent.csv", private / "file.csv")
    link(allowed / "folder", private)
    assert refusal("innocent.csv")[0] == "PATH_NOT_ALLOWED"
    assert refusal("folder/file.csv")[0] == "PATH_NOT_ALLOWED"
    assert refusal("folder/missing.csv")[0] == "PATH_NOT_ALLOWED"

    link(allowed / "same.csv", allowed / "file.csv")
    assert find_allowed_file("same.csv") == allowed.resolve() / "file.csv"
    (allowed / "notes.txt").write_text("x")
    link(allowed / "notes.csv", allowed / "notes.txt")
    assert refusal("notes.csv")[0] == "UNSUPPORTED_FILE"
    link(allowed / "loop.csv", allowed / "loop.csv")
    refusal("loop.csv")  # with a different code in Python 3.12 and 3.13


def test_an_allowed_folder_may_itself_be_a_link(
    allowed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shortcut = allowed.parent / "shortcut"
    link(shortcut, allowed)
    monkeypatch.setenv("OFFDIAGONAL_ROOTS", str(shortcut))
    for path in ("file.csv", shortcut / "file.csv", allowed / "file.csv"):
        assert find_allowed_file(str(path)) == allowed.resolve() / "file.csv"


@pytest.mark.skipif(sys.platform != "win32", reason="Only Windows has junctions")
def test_a_junction_out_of_the_folder_is_followed(allowed: Path) -> None:
    """Unlike links, anyone may create these."""
    target = allowed.parent / "data-private"
    subprocess.run(  # noqa: S603
        ["cmd", "/c", "mklink", "/J", str(allowed / "folder"), str(target)],  # noqa: S607
        check=True,
        capture_output=True,
    )
    assert refusal("folder/file.csv")[0] == "PATH_NOT_ALLOWED"


def test_only_files_of_the_three_types_are_opened(allowed: Path) -> None:
    for name in ("notes.txt", "data.pickle", "file.csv.exe", "nothing"):
        (allowed / name).write_text("x")
        assert refusal(name)[0] == "UNSUPPORTED_FILE"
    (allowed / "folder.csv").mkdir()
    assert "folder" in refusal("folder.csv")[1]
    assert "no such file" in refusal("missing.csv")[1]


def test_several_folders_are_separated_like_in_path(
    allowed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    second = allowed.parent / "second"
    second.mkdir()
    (second / "other.csv").write_text("x")
    roots = os.pathsep.join([str(allowed), "", "relative", str(allowed / "gone"), str(second)])
    monkeypatch.setenv("OFFDIAGONAL_ROOTS", roots)
    assert find_allowed_file("other.csv") == second.resolve() / "other.csv"
    assert find_allowed_file("file.csv") == allowed.resolve() / "file.csv"


@pytest.mark.parametrize("setting", [None, "", "  ", "relative", "."])
def test_without_a_usable_folder_nothing_is_allowed(
    allowed: Path, monkeypatch: pytest.MonkeyPatch, setting: str | None
) -> None:
    if setting is None:
        monkeypatch.delenv("OFFDIAGONAL_ROOTS")
    else:
        monkeypatch.setenv("OFFDIAGONAL_ROOTS", setting)
    monkeypatch.chdir(allowed)
    for path in ("file.csv", str(allowed / "file.csv")):
        code, message = refusal(path)
        assert code == "PATH_NOT_ALLOWED"
        assert "OFFDIAGONAL_ROOTS" in message


def test_saved_runs_cannot_be_loaded_as_files(
    allowed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """They hold the confirm half, and the data folder may be inside an allowed one."""
    monkeypatch.setenv("OFFDIAGONAL_HOME", str(allowed / "home"))
    (allowed / "home").mkdir()
    (allowed / "home" / "rows.parquet").write_bytes(b"x")
    assert refusal("home/rows.parquet")[0] == "PATH_NOT_ALLOWED"


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (r"D:\data\file.csv", True),
        (r"d:\DATA\deeper\file.csv", True),
        (r"D:\data-private\file.csv", False),
        (r"C:\data\file.csv", False),
        (r"\\server\data\file.csv", False),
    ],
)
def test_windows_paths_are_compared_by_folder_and_without_case(path: str, expected: bool) -> None:
    assert is_inside(PureWindowsPath(path), PureWindowsPath(r"D:\data")) is expected


def test_other_systems_compare_with_case() -> None:
    assert is_inside(PurePosixPath("/data/file.csv"), PurePosixPath("/data"))
    assert not is_inside(PurePosixPath("/DATA/file.csv"), PurePosixPath("/data"))


@pytest.mark.parametrize(
    ("path", "unknown"),
    [
        (r"D:\data\file.csv", False),
        ("file.csv", False),
        (r"\\office\Shared\team\file.csv", False),
        (r"\\stranger\shared\file.csv", True),
        ("//stranger/shared/file.csv", True),
        (r"\\?\C:\Windows\file.csv", True),
    ],
)
def test_shares_on_other_computers_must_be_allowed_themselves(path: str, unknown: bool) -> None:
    roots = [PureWindowsPath(r"D:\data"), PureWindowsPath(r"\\office\shared\team")]
    assert names_unknown_share(path, roots) is unknown

"""Decides which files may be opened: only those in folders the user allowed (spec, T2).

The path comes from the agent, and the agent reads text that nobody has checked. A row could
tell it to open a private file, so the answer never depends on what the agent says it needs.
"""

import os
import sys
from pathlib import Path, PurePath, PureWindowsPath

from offdiagonal.core.loading import kind_of
from offdiagonal.core.reading import LoadError, unsupported
from offdiagonal.core.store import data_folder

SETTING = "OFFDIAGONAL_ROOTS"


def allowed_folders() -> list[Path]:
    """The real paths of the folders in OFFDIAGONAL_ROOTS that exist.

    They are separated like the folders in PATH: with ; on Windows and with : elsewhere. A
    relative one would depend on where the chat app happened to start us, so it doesn't count.
    """
    found: list[Path] = []
    for entry in os.environ.get(SETTING, "").split(os.pathsep):
        if not entry.strip():
            continue
        try:
            folder = Path(entry.strip()).expanduser()
            if folder.is_absolute() and folder.is_dir():
                found.append(folder.resolve(strict=True))
        except (OSError, ValueError, RuntimeError):
            continue
    return found


def find_allowed_file(path: str) -> Path:
    """Return the real path of a file that may be loaded. Raises only LoadError.

    A relative path is looked up in each allowed folder. Always open the path this returns, not
    the one that was asked for: a link could lead somewhere else.
    """
    roots = allowed_folders()
    if not roots or _is_on_another_computer(path, roots):
        raise _not_allowed(roots)
    try:
        wanted = Path(path).expanduser()
    except (ValueError, RuntimeError) as error:
        raise _not_allowed(roots) from error

    missing = False
    for place in [wanted] if wanted.is_absolute() else [root / wanted for root in roots]:
        try:
            real = place.resolve(strict=True)
        except (OSError, ValueError, RuntimeError):
            # Nothing is there, or it can't be reached. Only say so about an allowed folder,
            # or the answer would tell which files exist elsewhere.
            missing = missing or _would_be_allowed(place, roots)
            continue
        if not _is_allowed(real, roots):
            continue
        if not real.is_file():
            raise unsupported("That is a folder, not a file. Name the file itself.")
        kind_of(real)  # refuses other types, also behind a link that is called .csv
        return real
    if missing:
        raise unsupported(
            "There is no such file, or it can't be opened. Check the name and the folder."
        )
    raise _not_allowed(roots)


def find_allowed_image(path: str, folder: Path, roots: list[Path]) -> Path | None:
    """The real path of an image that a predictions file names, or None if it may not be opened.

    `folder` is where that file is: a relative path starts there. The names come from the file, so
    they are checked as strictly as a path from the agent, and None gives no reason. Whether it is
    an image is decided by its content, not by its name.
    """
    if not roots or _is_on_another_computer(path, roots):
        return None
    try:
        real = (folder / path).resolve(strict=True)  # a full path replaces the folder
        # Not a folder, and not a device or a pipe, which could keep us waiting for ever.
        return real if _is_allowed(real, roots) and real.is_file() else None
    except (OSError, ValueError, RuntimeError):
        return None


def is_inside(path: PurePath, folder: PurePath) -> bool:
    """Compares whole folder names, so /data-private is not inside /data.

    Both must be real paths: this doesn't look at the disk, and leaves ".." as it is. Windows
    paths are compared without case.
    """
    return path.is_relative_to(folder)


def _is_allowed(real: Path, roots: list[Path]) -> bool:
    # Our own data folder holds the confirm half of every run, so it is never allowed.
    own = data_folder().resolve()
    return any(is_inside(real, root) for root in roots) and not is_inside(real, own)


def _would_be_allowed(place: Path, roots: list[Path]) -> bool:
    try:
        return _is_allowed(place.resolve(), roots)
    except (OSError, ValueError, RuntimeError):
        return False


def _is_on_another_computer(path: str, roots: list[Path]) -> bool:
    r"""Whether this is a path such as \\server\share\file.csv, on a share without allowed folders.

    Windows signs in to the other computer as soon as such a path is looked up, which gives a
    stranger's server something to crack the password with. So it is refused before looking.
    """
    if sys.platform != "win32":
        return False
    return names_unknown_share(path, roots)


def names_unknown_share(path: str, roots: list[Path] | list[PureWindowsPath]) -> bool:
    drive = PureWindowsPath(path.strip()).drive.lower()
    return drive.startswith("\\\\") and drive not in {root.drive.lower() for root in roots}


def _not_allowed(roots: list[Path]) -> LoadError:
    if roots:
        problem = (
            f"That file is outside the folders the user allowed: {', '.join(map(str, roots))}. "
            f"Ask the user to move it there, or to add its folder to {SETTING}"
        )
    elif os.environ.get(SETTING, "").strip():
        problem = (
            f"None of the folders in {SETTING} exists. Ask the user to correct it. It must hold "
            f'full paths, separated by "{os.pathsep}",'
        )
    else:
        problem = (
            "The user has not allowed any folder yet, so only the demo data can be used. Ask the "
            f"user to set {SETTING} to the full path of the folder with the file"
        )
    return LoadError(
        "PATH_NOT_ALLOWED",
        f"{problem} in the chat app's settings for this server, and to restart the app. "
        'In the settings of the desktop extension it is called "Folders with your predictions".',
    )

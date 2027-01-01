"""Logs that never hold a row or a full path (spec section 12.2).

The message of an exception can quote either one, and an ordinary traceback shows where the
program is installed, which often includes the user's name. The place in the code is enough.
"""

import logging
import sys
import traceback
import warnings
from pathlib import Path
from types import TracebackType
from typing import TextIO


def describe_crash(error: BaseException) -> str:
    """The kinds of error and the lines of code, without any message."""
    lines: list[str] = []
    step: BaseException | None = error
    while step is not None and len(lines) < 100:
        lines.append(type(step).__name__)
        lines += [
            f"  {frame.f_globals.get('__name__', '?')}:{line} in {frame.f_code.co_name}"
            for frame, line in traceback.walk_tb(step.__traceback__)
        ]
        step = step.__cause__ or (None if step.__suppress_context__ else step.__context__)
    return "\n".join(lines)


class _Formatter(logging.Formatter):
    def formatException(
        self,
        ei: tuple[type[BaseException], BaseException, TracebackType | None]
        | tuple[None, None, None],
    ) -> str:
        return describe_crash(ei[1]) if ei[1] else ""


def log_to_stderr() -> None:
    """Send warnings and errors to stderr. The MCP library logs each refusal in full at INFO."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.basicConfig(level=logging.WARNING, handlers=[handler], force=True)
    warnings.showwarning = _log_warning


def _log_warning(
    message: Warning | str,
    category: type[Warning],
    filename: str,
    lineno: int,
    file: TextIO | None = None,
    line: str | None = None,
) -> None:
    """Python prints the full path of the code that gave the warning."""
    place = f"{Path(filename).name}:{lineno}"
    logging.getLogger("warnings").warning("%s at %s", category.__name__, place)

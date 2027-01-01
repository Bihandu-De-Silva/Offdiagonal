"""The fields of a run: what a rule can use and what a description can compare (spec section 5.4).

Some are columns of the file. The others are worked out from the text when they are needed. They
are not stored, so a run made by an earlier version has them too.
"""

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

type Rows = Mapping[str, Sequence[Any]]
type Kind = Literal["number", "category", "text", "yes_no"]

DIGITS = re.compile(r"\d")
# One character before the @ is enough, and keeps the search fast on a long text without an @.
EMAIL = re.compile(r"\w@[\w-]+\.\w")
URL_STARTS = ("http://", "https://", "www.")


def _digit_ratio(text: str) -> float:
    return len(DIGITS.findall(text)) / max(len(text), 1)


def _upper_ratio(text: str) -> float:
    """Capitals as a share of the letters that have a small and a large form."""
    upper = sum(map(str.isupper, text))
    return upper / max(upper + sum(map(str.islower, text)), 1)


def _non_ascii_ratio(text: str) -> float:
    return 1 - len(text.encode("ascii", "ignore")) / max(len(text), 1)


def _has_url(text: str) -> bool:
    lowered = text.lower()
    return any(start in lowered for start in URL_STARTS)


DERIVED: dict[str, tuple[Kind, Callable[[str], float]]] = {
    "char_count": ("number", len),
    "word_count": ("number", lambda text: len(text.split())),
    "digit_ratio": ("number", _digit_ratio),
    "upper_ratio": ("number", _upper_ratio),
    "non_ascii_ratio": ("number", _non_ascii_ratio),
    "question_marks": ("number", lambda text: sum(map(text.count, "?？؟"))),
    "exclamation_marks": ("number", lambda text: sum(map(text.count, "!！"))),
    "has_url": ("yes_no", _has_url),
    "has_email": ("yes_no", lambda text: EMAIL.search(text) is not None),
    "line_count": ("number", lambda text: max(len(text.splitlines()), 1)),
}


def field_kinds(rows: Rows) -> dict[str, Kind]:
    """Every field that these rows have, and what kind of values it holds.

    `rows` holds the columns of the run. Those that only the map needs, such as the cluster, are
    not fields.
    """
    kinds: dict[str, Kind] = {"text": "text", "y_true": "category", "y_pred": "category"}
    kinds |= {name: kind for name, (kind, _) in DERIVED.items()}
    if "confidence" in rows:
        kinds["confidence"] = "number"
    for name, values in rows.items():
        if name.startswith("meta."):
            kinds[name] = _kind_of(values)
    return kinds


def _kind_of(values: Sequence[Any]) -> Kind:
    # The loader gave each column one type, so the first value that isn't missing tells.
    first = next((value for value in values if value is not None), None)
    if isinstance(first, bool):
        return "yes_no"
    return "number" if isinstance(first, int | float) else "category"


def numeric_values(rows: Rows, field: str) -> NDArray[np.float64]:
    """A number or yes/no field, with 1 for yes, 0 for no and NaN for a missing value."""
    if field in DERIVED:
        _, derive = DERIVED[field]
        return np.array([derive(text) for text in rows["text"]], dtype=np.float64)
    return np.array(rows[field], dtype=np.float64)  # turns None into NaN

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
type Link = Literal["errors", "y_true", "y_pred"]  # what a column gives away, see find_links

MIN_TO_JUDGE = 5  # with fewer errors, a column can line up with them by chance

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


# Of an image, worked out once by core/images.py and stored in rows.parquet, because the images
# themselves are not kept.
IMAGE_FIELDS = (
    *("image.width", "image.height", "image.aspect_ratio", "image.brightness", "image.contrast"),
    *("image.saturation", "image.sharpness", "image.is_grey"),
)


def item_names(rows: Rows) -> Sequence[str]:
    """What to call each row where it is shown: its text, or the name of its image."""
    return rows["text"] if "text" in rows else rows["image"]


def field_kinds(rows: Rows) -> dict[str, Kind]:
    """Every field that these rows have, and what kind of values it holds.

    `rows` holds the columns of the run. Those that only the map needs, such as the cluster, are
    not fields.
    """
    kinds: dict[str, Kind] = {"text": "text"} if "text" in rows else {}
    kinds |= {"y_true": "category", "y_pred": "category"}
    if "text" in rows:
        kinds |= {name: kind for name, (kind, _) in DERIVED.items()}
    if "confidence" in rows:
        kinds["confidence"] = "number"
    for name, values in rows.items():
        if name.startswith("meta.") or name in IMAGE_FIELDS:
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


def find_links(rows: Rows) -> dict[str, Link]:
    """Columns of the file that give away the errors, alone or together with a label.

    Prediction files often have a column such as is_correct, or the labels a second time as names
    or numbers. A rule that uses them can pick out the errors by definition, and would always seem
    to be right. Pass explore rows only, so that the answer says nothing about the held-out ones.
    """
    y_true, y_pred = rows["y_true"], rows["y_pred"]
    is_error = [true != pred for true, pred in zip(y_true, y_pred, strict=True)]
    if min(sum(is_error), len(is_error) - sum(is_error)) < MIN_TO_JUDGE:
        return {}
    links: dict[str, Link] = {}
    for name, values in rows.items():
        if name != "confidence" and not name.startswith("meta."):
            continue
        if _determines(values, is_error) or _splits(values, is_error):
            links[name] = "errors"
            continue
        # One that follows from both labels can't show where they disagree.
        match [
            _determines(values, label) or _determines(label, values) for label in (y_true, y_pred)
        ]:
            case [True, False]:
                links[name] = "y_true"
            case [False, True]:
                links[name] = "y_pred"
            case _:
                pass
    return links


def _determines(first: Sequence[Any], second: Sequence[Any]) -> bool:
    """Whether every value of `first` always comes with the same value of `second`."""
    partner: dict[Any, Any] = {}
    if any(partner.setdefault(a, b) != b for a, b in zip(first, second, strict=True)):
        return False
    # A column that never changes says nothing, and if most values occur once, as in an ID, this
    # is true of any two columns.
    return len(set(partner.values())) > 1 and len(partner) <= len(first) / 2


def _splits(values: Sequence[Any], is_error: Sequence[bool]) -> bool:
    """Whether all errors are above, or all below, every correct row, as for a yes/no score."""
    sides: tuple[list[float], list[float]] = ([], [])
    for value, wrong in zip(values, is_error, strict=True):
        if isinstance(value, str | bool):
            return False
        if value is not None:
            sides[wrong].append(value)
    right, wrong = sides
    if min(len(right), len(wrong)) < MIN_TO_JUDGE:
        return False
    return max(right) < min(wrong) or max(wrong) < min(right)

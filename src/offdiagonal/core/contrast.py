"""Describes a group of rows and compares it with the rest of the explore half (spec section 6.4).

Nothing here may look at the confirm half. Whatever is described here gets turned into a
hypothesis, and that has to be tested on rows that played no part in it.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from offdiagonal.core.split import normalise
from offdiagonal.core.summary import MAX_LABEL, Confusion
from offdiagonal.core.text import clean

CONTRAST_COLUMNS = ("text", "y_true", "y_pred")
MAX_EXAMPLE = 300


@dataclass(frozen=True)
class Tally:
    n_rows: int
    n_errors: int


@dataclass(frozen=True)
class Example:
    text: str
    y_true: str
    y_pred: str
    is_error: bool


@dataclass(frozen=True)
class Contrast:
    inside: Tally
    outside: Tally  # the rest of the explore half
    confusions: tuple[Confusion, ...]  # inside the group, most common first
    examples: tuple[Example, ...]


def describe_group(
    rows: Mapping[str, Sequence[Any]],
    group: NDArray[np.bool_],
    confirm: NDArray[np.bool_],
    seed: int,
    n_examples: int,
) -> Contrast:
    """Describe the explore rows of a group. `rows` needs the columns in CONTRAST_COLUMNS."""
    y_true, y_pred = rows["y_true"], rows["y_pred"]
    is_error = np.array(y_true) != np.array(y_pred)
    inside, outside = group & ~confirm, ~group & ~confirm

    confusions = Counter(
        (y_true[row], y_pred[row]) for row in np.flatnonzero(inside & is_error).tolist()
    )
    return Contrast(
        inside=_tally(inside, is_error),
        outside=_tally(outside, is_error),
        confusions=tuple(
            Confusion(clean(true, MAX_LABEL), clean(pred, MAX_LABEL), count)
            for (true, pred), count in sorted(
                confusions.items(), key=lambda item: (-item[1], item[0])
            )
        ),
        examples=tuple(
            Example(
                text=clean(rows["text"][row], MAX_EXAMPLE),
                y_true=clean(y_true[row], MAX_LABEL),
                y_pred=clean(y_pred[row], MAX_LABEL),
                is_error=bool(is_error[row]),
            )
            for row in _choose_examples(rows["text"], inside, is_error, seed, n_examples)
        ),
    )


def _tally(rows: NDArray[np.bool_], is_error: NDArray[np.bool_]) -> Tally:
    return Tally(int(rows.sum()), int((rows & is_error).sum()))


def _choose_examples(
    texts: Sequence[str],
    inside: NDArray[np.bool_],
    is_error: NDArray[np.bool_],
    seed: int,
    wanted: int,
) -> list[int]:
    """Pick errors and correct rows in turn, so that a shorter list is still a mix of both.

    With only errors to look at, anything the whole group shares would seem to be the cause. The
    correct rows show what is not. The choice is random, because the first rows of a file are
    often alike, and the seed makes it the same each time.
    """
    shuffled: list[int] = np.random.default_rng(seed).permutation(np.flatnonzero(inside)).tolist()
    seen: set[str] = set()
    errors: list[int] = []
    correct: list[int] = []
    for row in shuffled:
        kind = errors if is_error[row] else correct
        text = normalise(texts[row])
        if len(kind) == wanted or text in seen:  # a second copy would teach nothing new
            continue
        seen.add(text)
        kind.append(row)

    chosen: list[int] = []
    while len(chosen) < wanted and (errors or correct):
        chosen += [kind.pop(0) for kind in (errors, correct) if kind]
    return chosen[:wanted]

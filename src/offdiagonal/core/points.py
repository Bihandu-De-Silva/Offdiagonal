"""Chooses which rows the map draws, and packs them into short lists of numbers."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from offdiagonal.core.summary import MAX_LABEL
from offdiagonal.core.text import clean

POINT_COLUMNS = ("y_true", "y_pred", "cluster")
# Together these keep a page under the 120,000 characters of section 6.1, whatever the data.
MAX_POINTS = 4_000
MAX_LABELS = 20
OTHER_LABEL = -1


@dataclass(frozen=True)
class Points:
    """One page of points. Entry n of every list describes the same point."""

    x: list[int]
    y: list[int]
    error: list[int]  # 1 for a wrong prediction, otherwise 0
    y_true: list[int]  # position in `labels`, or OTHER_LABEL
    y_pred: list[int]
    cluster: list[int]
    labels: list[str]  # the labels with the most errors first
    n_rows: int  # the whole explore half, drawn or not
    n_errors: int
    next_cursor: int | None
    # What the older model did, if there is one: 1 for wrong, 0 for right, -1 for a row that isn't
    # in its run. Empty without an older model.
    was_error: list[int]


def choose_points(
    rows: Mapping[str, Sequence[Any]],
    xy: NDArray[np.uint16],
    confirm: NDArray[np.bool_],
    seed: int,
    start: int = 0,
    was_error: NDArray[np.int8] | None = None,
) -> Points:
    """Return up to MAX_POINTS explore rows, from place `start` on.

    Every error comes before the first correct row, because the errors are what the map is for. If
    there is an older model, the errors it made and the newer one doesn't come next.
    Within each kind the order is random, so a page that holds only some of them is a fair
    sample. The seed makes that order the same on every call, which is what lets pages line up.
    """
    y_true, y_pred = rows["y_true"], rows["y_pred"]
    explore = np.random.default_rng(seed).permutation(np.flatnonzero(~confirm)).tolist()
    errors = [row for row in explore if y_true[row] != y_pred[row]]
    correct = [row for row in explore if y_true[row] == y_pred[row]]
    if was_error is not None:
        correct.sort(key=lambda row: was_error[row] != 1)  # keeps the random order otherwise
    order = errors + correct

    by_errors = Counter(label for row in errors for label in (y_true[row], y_pred[row]))
    by_rows = Counter(y_true[row] for row in explore)
    labels = sorted(by_errors | by_rows, key=lambda name: (-by_errors[name], -by_rows[name], name))
    labels = labels[:MAX_LABELS]
    position = {label: number for number, label in enumerate(labels)}

    end = start + MAX_POINTS
    page = order[start:end]
    return Points(
        x=xy[page, 0].tolist(),
        y=xy[page, 1].tolist(),
        error=[int(y_true[row] != y_pred[row]) for row in page],
        y_true=[position.get(y_true[row], OTHER_LABEL) for row in page],
        y_pred=[position.get(y_pred[row], OTHER_LABEL) for row in page],
        cluster=[rows["cluster"][row] for row in page],
        labels=[clean(label, MAX_LABEL) for label in labels],
        n_rows=len(order),
        n_errors=len(errors),
        next_cursor=end if end < len(order) else None,
        was_error=[] if was_error is None else was_error[page].tolist(),
    )

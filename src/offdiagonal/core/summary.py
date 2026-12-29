"""Counts that describe a finished run: its most confused labels and its groups.

Everything here counts explore rows only. The confirm half has to stay unseen until a
hypothesis is tested on it, and even an error rate per group would give some of it away.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from offdiagonal.core.text import clean

SUMMARY_COLUMNS = ("y_true", "y_pred", "cluster", "cluster_name")
MAX_LABEL = 40
MAX_CLUSTER_NAME = 100


@dataclass(frozen=True)
class Confusion:
    y_true: str
    y_pred: str
    n_rows: int


@dataclass(frozen=True)
class Cluster:
    cluster_id: int
    name: str
    n_rows: int
    n_errors: int


@dataclass(frozen=True)
class Summary:
    n_rows: int
    n_errors: int
    confusions: tuple[Confusion, ...]  # most common first
    clusters: tuple[Cluster, ...]  # most errors first
    n_unclustered: int


def summarise(rows: Mapping[str, Sequence[Any]], confirm: NDArray[np.bool_]) -> Summary:
    """Summarise the explore half of a run. `rows` needs the columns in SUMMARY_COLUMNS."""
    confusions: Counter[tuple[str, str]] = Counter()
    sizes: Counter[int] = Counter()
    errors: Counter[int] = Counter()
    names: dict[int, str] = {}
    for row in np.flatnonzero(~confirm).tolist():
        y_true, y_pred = rows["y_true"][row], rows["y_pred"][row]
        cluster: int = rows["cluster"][row]
        sizes[cluster] += 1
        if cluster >= 0:
            names[cluster] = rows["cluster_name"][row]
        if y_true != y_pred:
            confusions[y_true, y_pred] += 1
            errors[cluster] += 1

    # The label or number settles ties, so the order never changes between calls.
    pairs = sorted(confusions.items(), key=lambda item: (-item[1], item[0]))
    order = sorted(names, key=lambda cluster: (-errors[cluster], -sizes[cluster], cluster))
    return Summary(
        n_rows=sizes.total(),
        n_errors=errors.total(),
        confusions=tuple(
            Confusion(clean(y_true, MAX_LABEL), clean(y_pred, MAX_LABEL), count)
            for (y_true, y_pred), count in pairs
        ),
        clusters=tuple(
            Cluster(number, clean(names[number], MAX_CLUSTER_NAME), sizes[number], errors[number])
            for number in order
        ),
        n_unclustered=sizes[-1],
    )

"""Splits a run's rows into an explore half and a confirm half (spec sections 1.3 and 5.3).

The user and the agent look for patterns in the explore half. Only the held-out test may use the
confirm half. A pattern tested on the rows it was spotted in would look real far too often.
"""

import hashlib
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


def split_rows(
    texts: Sequence[str], is_error: Sequence[bool] | NDArray[np.bool_], seed: int
) -> NDArray[np.bool_]:
    """Return one value per row: True for the confirm half, False for the explore half.

    Rows with the same normalised text always land in the same half. Otherwise a held-out row
    could be a copy of one that was already seen.
    """
    if len(texts) != len(is_error):
        raise ValueError(f"Got {len(texts)} texts but {len(is_error)} error flags")

    groups = [normalise(text) for text in texts]
    error_groups = {group for group, wrong in zip(groups, is_error, strict=True) if wrong}
    correct_groups = set(groups) - error_groups

    # Halving each kind separately gives both halves about the same error rate.
    confirm: set[str] = set()
    for kind in (error_groups, correct_groups):
        # Sorting by hash is a shuffle that depends only on the seed and the texts, not on the
        # order of the rows, the Python version or the operating system.
        ordered = sorted(kind, key=lambda group: _hash(seed, group))
        confirm.update(ordered[1::2])
    return np.array([group in confirm for group in groups], dtype=np.bool_)


def normalise(text: str) -> str:
    """Lowercase the text and collapse its whitespace. Texts that then match are duplicates."""
    return " ".join(text.lower().split())


def _hash(seed: int, group: str) -> bytes:
    # A normalised text has no line breaks, so seed 1 with "2a" can't be confused with seed 12
    # with "a". "surrogatepass" accepts the broken characters that JSON files can contain.
    return hashlib.sha256(f"{seed}\n{group}".encode("utf-8", "surrogatepass")).digest()

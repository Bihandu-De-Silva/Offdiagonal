"""Splits a run's rows into an explore half and a confirm half (spec sections 1.3 and 5.3).

The user and the agent look for patterns in the explore half. Only the held-out test may use the
confirm half. A pattern tested on the rows it was spotted in would look real far too often.
"""

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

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


def inherit_split(
    texts: Sequence[str],
    is_error: Sequence[bool] | NDArray[np.bool_],
    seed: int,
    old_texts: Sequence[str],
    old_confirm: NDArray[np.bool_],
) -> NDArray[np.bool_]:
    """Split the rows of a newer model the way they were split for the older one.

    Two models are often wrong about the same rows. With a split of its own, the newer run would
    show rows that the older run holds back, and test ideas on rows that were seen there. Rows that
    the older run doesn't have were never seen, so they are split as usual.
    """
    known = dict(zip(map(normalise, old_texts), old_confirm.tolist(), strict=True))
    halves = [known.get(normalise(text)) for text in texts]
    new = [row for row, half in enumerate(halves) if half is None]
    split = split_rows([texts[row] for row in new], [bool(is_error[row]) for row in new], seed)
    for row, half in zip(new, split.tolist(), strict=True):
        halves[row] = half
    return np.array(halves, dtype=np.bool_)


def item_keys(rows: Mapping[str, Sequence[Any]]) -> Sequence[str]:
    """What makes two rows copies of each other: the text, or for an image what it shows."""
    return rows["text"] if "text" in rows else rows["image_key"]


def normalise(text: str) -> str:
    """Lowercase the text and collapse its whitespace. Texts that then match are duplicates."""
    return " ".join(text.lower().split())


def _hash(seed: int, group: str) -> bytes:
    # A normalised text has no line breaks, so seed 1 with "2a" can't be confused with seed 12
    # with "a". "surrogatepass" accepts the broken characters that JSON files can contain.
    return hashlib.sha256(f"{seed}\n{group}".encode("utf-8", "surrogatepass")).digest()

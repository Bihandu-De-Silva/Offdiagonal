"""Keeps the small copies of a run's images, and hands out those of explore rows only."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from offdiagonal.core.store import Store

THUMBS = "thumbs"  # the file in the run's folder


def save_thumbs(store: Store, run_id: str, thumbs: Sequence[bytes]) -> None:
    ends = np.cumsum([len(thumb) for thumb in thumbs], dtype=np.int64)
    data = np.frombuffer(b"".join(thumbs), dtype=np.uint8)
    store.save_arrays(run_id, THUMBS, {"data": data, "ends": ends})


def load_thumbs(store: Store, run_id: str, rows: Sequence[int]) -> list[bytes]:
    """The small copies for these rows, as JPEG. A held-out row is a mistake in our own code."""
    confirm: NDArray[np.bool_] = store.load_split(run_id).confirm
    if any(confirm[row] for row in rows):
        raise ValueError("A picture of a held-out row was asked for")
    arrays = store.load_arrays(run_id, THUMBS)
    data, ends = arrays["data"], arrays["ends"].tolist()
    return [data[ends[row - 1] if row else 0 : ends[row]].tobytes() for row in rows]

"""Decides which map positions lie inside a shape the user drew."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

type Corner = tuple[int, int]


def in_polygon(xy: NDArray[np.integer], polygon: Sequence[Corner]) -> NDArray[np.bool_]:
    """Return True for each position inside the polygon or exactly on its outline.

    Where the outline crosses itself, the even-odd rule decides: a place is inside if a line from
    there to far away crosses the outline an odd number of times. The view fills shapes the same
    way, so what looks selected is selected.

    The outline has to count. A lasso around the whole map is cut off at the map's edge, and the
    outermost points lie exactly there.
    """
    # Signed 64-bit numbers. The stored 16-bit ones can't be negative, so differences would wrap.
    x, y = xy[:, 0].astype(np.int64), xy[:, 1].astype(np.int64)
    inside = np.zeros(len(xy), dtype=np.bool_)
    on_outline = np.zeros(len(xy), dtype=np.bool_)
    for number, (x2, y2) in enumerate(polygon):
        x1, y1 = polygon[number - 1]  # for the first corner, this is the last one
        # Which side of the line through both corners each position is on. 0 is on the line.
        side = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
        on_outline |= (
            (side == 0)
            & (np.minimum(x1, x2) <= x)
            & (x <= np.maximum(x1, x2))
            & (np.minimum(y1, y2) <= y)
            & (y <= np.maximum(y1, y2))
        )
        spans = (y1 > y) != (y2 > y)
        inside ^= spans & ((side > 0) == (y2 > y1))
    return inside | on_outline

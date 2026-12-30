"""Works out which rows a selection holds.

A selection is stored as a region, not as a list of rows. The view draws only some of the correct
rows, so only the server knows everything that lies inside a shape.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from offdiagonal.core.geometry import in_polygon


def rows_in_region(
    region: dict[str, Any], xy: NDArray[np.uint16], clusters: Sequence[int]
) -> NDArray[np.bool_]:
    """Return True for each row in the region, in both halves of the run.

    Whoever calls this must keep only one half: the explore half for anything that is shown.
    """
    match region["kind"]:
        case "polygon":
            return in_polygon(xy, region["points"])
        case "cluster":
            return np.asarray(clusters) == region["cluster_id"]
        case kind:
            raise ValueError(f"Unknown kind of region: {kind}")

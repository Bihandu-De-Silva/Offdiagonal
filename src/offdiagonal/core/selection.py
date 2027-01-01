"""Works out which rows a selection holds.

A selection is stored as a region, not as a list of rows: a shape, a cluster or a rule. The view
draws only some of the correct rows, so only the server knows everything that lies inside a shape.
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from offdiagonal.core.features import Rows, field_kinds
from offdiagonal.core.geometry import in_polygon
from offdiagonal.core.rules import matching_rows, parse_rule


def rows_in_region(region: dict[str, Any], rows: Rows, xy: NDArray[np.uint16]) -> NDArray[np.bool_]:
    """Return True for each row in the region, in both halves of the run.

    Whoever calls this must keep only one half: the explore half for anything that is shown. For a
    rule, `rows` holds all columns of the run. Otherwise the cluster is enough.
    """
    match region["kind"]:
        case "polygon":
            return in_polygon(xy, region["points"])
        case "cluster":
            return np.asarray(rows["cluster"]) == region["cluster_id"]
        case "rule":
            return matching_rows(parse_rule(region["rule"], field_kinds(rows)), rows)
        case kind:
            raise ValueError(f"Unknown kind of region: {kind}")

"""The tools only the view calls (spec section 6.3). app.py registers them.

Hosts are asked to hide them from the agent, but a host may not. Check their input as strictly
as any other tool's.
"""

from typing import Annotated, Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from offdiagonal.server.errors import find_ready_run, open_store, tool_error
from offdiagonal.server.tools_model import SelectionReport

Coord = Annotated[int, Field(ge=0, le=4095)]


class Polygon(BaseModel):
    kind: Literal["polygon"]
    points: list[tuple[Coord, Coord]] = Field(min_length=3, max_length=200)


def in_polygon(xy: NDArray[Any], polygon: list[tuple[int, int]]) -> NDArray[np.bool_]:
    """Even-odd rule, so self-crossing lassos have a defined meaning."""
    x, y = xy[:, 0], xy[:, 1]
    inside = np.zeros(len(xy), dtype=np.bool_)
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1], strict=True):
        if y1 == y2:
            continue
        crosses = (y1 > y) != (y2 > y)
        inside ^= crosses & (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1)
    return inside


def save_selection(run_id: str, region: Polygon) -> SelectionReport:
    """Store a region drawn on the map."""
    store = open_store()
    find_ready_run(store, run_id)
    xy = store.load_arrays(run_id, "coords")["xy"]
    inside = in_polygon(xy, region.points) & ~store.load_split(run_id).confirm
    if not inside.any():
        raise tool_error("EMPTY_SELECTION", "no rows in that region. Draw a larger shape.")

    rows = store.load_rows(run_id, ("y_true", "y_pred"))
    is_error = np.array(rows["y_true"]) != np.array(rows["y_pred"])
    saved = store.create_selection(
        run_id,
        region.model_dump(),
        origin="view",
        n_rows=int(inside.sum()),
        n_errors=int((inside & is_error).sum()),
    )
    return SelectionReport(
        selection_id=saved.selection_id, n_rows=saved.n_rows, n_errors=saved.n_errors
    )

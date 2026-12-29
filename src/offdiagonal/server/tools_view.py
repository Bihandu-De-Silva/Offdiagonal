"""The tools only the view calls (spec section 6.3). app.py registers them.

Hosts are asked to hide them from the agent, but a host may not. Check their input as strictly
as any other tool's.
"""

from typing import Annotated, Any, Literal

import numpy as np
from mcp_types import CallToolResult, TextContent
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from offdiagonal.core.points import POINT_COLUMNS, choose_points
from offdiagonal.server.errors import find_ready_run, open_store, tool_error
from offdiagonal.server.tools_model import SelectionReport

Coord = Annotated[int, Field(ge=0, le=4095)]


class Polygon(BaseModel):
    kind: Literal["polygon"]
    points: list[tuple[Coord, Coord]] = Field(min_length=3, max_length=200)


class MapPoints(BaseModel):
    """Compact on purpose: entry n of every list describes the same point."""

    model_config = ConfigDict(from_attributes=True)

    x: list[int]
    y: list[int]
    error: list[int] = Field(description="1 for a wrong prediction, 0 for a correct one")
    y_true: list[int] = Field(description="Position in labels, or -1 for a label not listed")
    y_pred: list[int]
    cluster: list[int] = Field(description="-1 for a row in no cluster")
    labels: list[str]
    n_rows: int = Field(description="Size of the explore half, including rows not sent")
    n_errors: int
    next_cursor: int | None


def get_map_points(
    run_id: str, cursor: Annotated[int, Field(ge=0)] = 0
) -> Annotated[CallToolResult, MapPoints]:
    """Get points to draw: every error first, then a random sample of the correct rows."""
    store = open_store()
    find_ready_run(store, run_id)
    split = store.load_split(run_id)
    points = MapPoints.model_validate(
        choose_points(
            store.load_rows(run_id, POINT_COLUMNS),
            store.load_arrays(run_id, "coords")["xy"],
            split.confirm,
            split.seed,
            cursor,
        )
    )
    # Returning the model itself would send the points twice, because the SDK repeats
    # structured content as text.
    text = f"{len(points.x):,} of {points.n_rows:,} points."
    return CallToolResult(
        content=[TextContent(type="text", text=text)], structured_content=points.model_dump()
    )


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

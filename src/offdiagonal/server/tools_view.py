"""The tools only the view calls (spec section 6.3). app.py registers them.

Hosts are asked to hide them from the agent, but a host may not. Check their input as strictly
as any other tool's.
"""

from typing import Annotated, Literal

import numpy as np
from mcp_types import CallToolResult, TextContent
from pydantic import BaseModel, ConfigDict, Field

from offdiagonal.core.points import POINT_COLUMNS, choose_points
from offdiagonal.core.selection import rows_in_region
from offdiagonal.server.errors import find_ready_run, open_store, tool_error

Coord = Annotated[int, Field(ge=0, le=4095)]


class Polygon(BaseModel):
    kind: Literal["polygon"]
    points: list[tuple[Coord, Coord]] = Field(min_length=3, max_length=200)


class Cluster(BaseModel):
    kind: Literal["cluster"]
    cluster_id: int = Field(ge=0)


Region = Annotated[Polygon | Cluster, Field(discriminator="kind")]


class SavedSelection(BaseModel):
    selection_id: str
    n_rows: int
    n_errors: int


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


def save_selection(run_id: str, region: Region) -> SavedSelection:
    """Store what the user selected on the map: a shape they drew, or a whole cluster."""
    store = open_store()
    find_ready_run(store, run_id)
    rows = store.load_rows(run_id, ("y_true", "y_pred", "cluster"))
    xy = store.load_arrays(run_id, "coords")["xy"]
    stored = region.model_dump()
    selected = rows_in_region(stored, xy, rows["cluster"]) & ~store.load_split(run_id).confirm
    if not selected.any():
        # The same words for a cluster that doesn't exist and one with only confirm rows.
        raise tool_error("EMPTY_SELECTION", "no rows there. Draw a larger shape.")

    is_error = np.array(rows["y_true"]) != np.array(rows["y_pred"])
    saved = store.create_selection(
        run_id,
        stored,
        origin="view",
        n_rows=int(selected.sum()),
        n_errors=int((selected & is_error).sum()),
    )
    return SavedSelection(
        selection_id=saved.selection_id, n_rows=saved.n_rows, n_errors=saved.n_errors
    )

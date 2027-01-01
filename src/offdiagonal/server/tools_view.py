"""The tools only the view calls (spec section 6.3). app.py registers them.

Hosts are asked to hide them from the agent, but a host may not. Check their input as strictly
as any other tool's.
"""

from typing import Annotated, Literal

from mcp_types import CallToolResult, TextContent
from pydantic import BaseModel, ConfigDict, Field

from offdiagonal.core.compare import load_pairs
from offdiagonal.core.points import POINT_COLUMNS, choose_points
from offdiagonal.core.store import NotFoundError
from offdiagonal.server.errors import find_ready_run, open_store, tool_error
from offdiagonal.server.groups import save_region
from offdiagonal.server.tools_findings import FailureModeReport, list_modes, report_mode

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


class RuleRegion(BaseModel):
    """A selection made with a rule. The map can't outline it, so it doesn't get the rule."""

    kind: Literal["rule"]


class LatestSelection(SavedSelection):
    region: Annotated[Polygon | Cluster | RuleRegion, Field(discriminator="kind")]


class MapState(BaseModel):
    """What the chat can change while the map is open, so the view asks for it now and then."""

    failure_modes: list[FailureModeReport]
    selection: LatestSelection | None = Field(description="Null if nothing was selected yet")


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
    was_error: list[int] = Field(
        description="1 if the older model was wrong, 0 if it was right, -1 if it has no such row. "
        "Empty if there is no older model"
    )


def get_map_points(
    run_id: str, cursor: Annotated[int, Field(ge=0)] = 0
) -> Annotated[CallToolResult, MapPoints]:
    """Get points to draw: every error first, then a random sample of the correct rows."""
    store = open_store()
    run = find_ready_run(store, run_id)
    split = store.load_split(run_id)
    points = MapPoints.model_validate(
        choose_points(
            store.load_rows(run_id, POINT_COLUMNS),
            store.load_arrays(run_id, "coords")["xy"],
            split.confirm,
            split.seed,
            cursor,
            load_pairs(store, run).was_error if "compare_with" in run.config else None,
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
    saved = save_region(store, run_id, region.model_dump(), rows, "view", "Draw a larger shape.")
    return SavedSelection(
        selection_id=saved.selection_id, n_rows=saved.n_rows, n_errors=saved.n_errors
    )


def get_map_state(run_id: str) -> MapState:
    """Get what the map shows beside the points: the saved failure modes and the newest selection.

    With the selection, a map that is loaded again can show it again.
    """
    store = open_store()
    find_ready_run(store, run_id)
    try:
        latest = store.get_selection(run_id)
    except NotFoundError:
        latest = None
    return MapState(
        failure_modes=list_modes(store, run_id),
        selection=latest
        and LatestSelection.model_validate(
            {
                "selection_id": latest.selection_id,
                "n_rows": latest.n_rows,
                "n_errors": latest.n_errors,
                "region": latest.region,
            }
        ),
    )


def confirm_failure_mode(mode_id: str) -> FailureModeReport:
    """Record that the user pressed Confirm on a proposal. Only the user can decide this."""
    store = open_store()
    try:
        mode = store.confirm_failure_mode(mode_id)
    except NotFoundError:
        raise tool_error(
            "NOT_FOUND", "this proposal was replaced or deleted. Look at the list again."
        ) from None
    return report_mode(store, mode)

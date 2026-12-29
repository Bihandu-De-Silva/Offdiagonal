"""Walking skeleton of the lasso-to-agent loop (issue 02).

It proves that a view renders in a chat host and that a selection made there reaches the
agent. The dataset is fake. Issues 05 to 08 replace it with stored runs and split this file up.
"""

import json
import os
import sqlite3
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from mcp.server.apps import APP_MIME_TYPE, EXTENSION_ID, Apps
from mcp.server.elicitation import AcceptedElicitation, ElicitationResult
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.resolve import Elicit, Resolve
from mcp.server.mcpserver.resources import TextResource
from mcp_types import CallToolResult, TextContent, ToolAnnotations
from numpy.typing import NDArray
from platformdirs import user_data_path
from pydantic import BaseModel, Field

from offdiagonal import __version__

VIEW_URI = "ui://offdiagonal/map.html"
VIEW_FILE = Path(__file__).parents[1] / "static" / "map.html"
VIEW_MISSING = (
    "<!doctype html><title>Offdiagonal</title>"
    "<p>The view has not been built. Run <code>npm run build</code> in the view folder, "
    "then restart the server.</p>"
)
DEMO_RUN = "demo"
READ_ONLY = ToolAnnotations(read_only_hint=True)

Coord = Annotated[int, Field(ge=0, le=4095)]
AnyContext = Context[Any]

_rng = np.random.default_rng(0)
XY = _rng.integers(0, 4096, size=(500, 2))
IS_ERROR = _rng.random(500) < 0.13


class Polygon(BaseModel):
    kind: Literal["polygon"]
    points: list[tuple[Coord, Coord]] = Field(min_length=3, max_length=200)


class Selection(BaseModel):
    selection_id: str
    n_rows: int
    n_errors: int


class Confirm(BaseModel):
    name: str
    decision: Literal["confirm", "keep_as_proposal"] = "confirm"


class SavedMode(BaseModel):
    name: str
    status: Literal["confirmed", "proposed", "not_saved"]


class HostReport(BaseModel):
    client: str
    protocol_version: str | None
    declares_apps: bool
    declares_elicitation: bool


def in_polygon(xy: NDArray[np.int64], polygon: list[tuple[int, int]]) -> NDArray[np.bool_]:
    """Even-odd rule, so self-crossing lassos have a defined meaning."""
    x, y = xy[:, 0], xy[:, 1]
    inside = np.zeros(len(xy), dtype=np.bool_)
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1], strict=True):
        if y1 == y2:
            continue
        crosses = (y1 > y) != (y2 > y)
        inside ^= crosses & (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1)
    return inside


@contextmanager
def database() -> Generator[sqlite3.Connection]:
    """Selections live on disk: the host may run one server for the view and one for the agent."""
    home = os.environ.get("OFFDIAGONAL_HOME")
    folder = Path(home) if home else user_data_path("offdiagonal", appauthor=False)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    connection = sqlite3.connect(folder / "skeleton.db", timeout=5)
    try:
        with connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS selections (seq INTEGER PRIMARY KEY, region TEXT)"
            )
            yield connection
    finally:
        connection.close()


def check_run(run_id: str) -> None:
    if run_id != DEMO_RUN:
        raise ToolError(f"NOT_FOUND: no such run. The only run in this version is '{DEMO_RUN}'.")


def summarise(seq: int, region: Polygon) -> Selection:
    mask = in_polygon(XY, region.points)
    return Selection(
        selection_id=f"sel_{seq}",
        n_rows=int(mask.sum()),
        n_errors=int(IS_ERROR[mask].sum()),
    )


apps = Apps()


@apps.tool(resource_uri=VIEW_URI, annotations=READ_ONLY)
def open_error_map(run_id: str = DEMO_RUN) -> CallToolResult:
    """Show the interactive error map. Read what the user selects on it with describe_selection."""
    check_run(run_id)
    text = f"The map shows {len(XY)} made-up rows, {int(IS_ERROR.sum())} of them errors."
    stamp = {"run_id": run_id, "created_at": time.time_ns() // 1_000_000}
    return CallToolResult(content=[TextContent(type="text", text=text)], structured_content=stamp)


@apps.tool(resource_uri=VIEW_URI, visibility=["app"])
def save_selection(run_id: str, region: Polygon) -> Selection:
    """Store a region drawn on the map."""
    check_run(run_id)
    if summarise(0, region).n_rows == 0:
        raise ToolError("EMPTY_SELECTION: no rows in that region. Draw a larger shape.")
    with database() as connection:
        seq = connection.execute(
            "INSERT INTO selections (region) VALUES (?)", (region.model_dump_json(),)
        ).lastrowid
    assert seq is not None  # noqa: S101 - always set after an INSERT
    return summarise(seq, region)


display_modes = ["inline", "fullscreen"]
apps.add_resource(
    TextResource(
        uri=VIEW_URI,
        name="Error map",
        mime_type=APP_MIME_TYPE,
        # An empty csp asks for no outside domains at all.
        meta={"ui": {"csp": {}, "prefersBorder": False, "availableDisplayModes": display_modes}},
        text=VIEW_FILE.read_text("utf-8") if VIEW_FILE.exists() else VIEW_MISSING,
    )
)

mcp = MCPServer(
    "offdiagonal",
    version=__version__,
    instructions=(
        "Shows a map of a classifier's errors. Open it with open_error_map. After the user "
        "selects something on it, call describe_selection. This early version has made-up data."
    ),
    extensions=[apps],
)


@mcp.tool(annotations=READ_ONLY)
def describe_selection(run_id: str = DEMO_RUN, selection_id: str = "latest") -> Selection:
    """Describe the rows the user selected on the map."""
    check_run(run_id)
    with database() as connection:
        if selection_id == "latest":
            row = connection.execute(
                "SELECT seq, region FROM selections ORDER BY seq DESC LIMIT 1"
            ).fetchone()
        else:
            row = connection.execute(
                "SELECT seq, region FROM selections WHERE 'sel_' || seq = ?", (selection_id,)
            ).fetchone()
    if row is None:
        raise ToolError("NOT_FOUND: no such selection. Ask the user to select a region on the map.")
    return summarise(row[0], Polygon.model_validate(json.loads(row[1])))


def ask_confirmation(name: str, ctx: AnyContext) -> Elicit[Confirm] | Confirm:
    capabilities = ctx.client_capabilities
    if capabilities is None or capabilities.elicitation is None:
        return Confirm(name=name, decision="keep_as_proposal")
    return Elicit(f"Save the failure mode '{name}'? You can edit the name.", Confirm)


@mcp.tool()
def save_failure_mode(
    name: str, answer: Annotated[ElicitationResult[Confirm], Resolve(ask_confirmation)]
) -> SavedMode:
    """Try out the confirmation step for naming a failure mode. Nothing is stored yet."""
    if not isinstance(answer, AcceptedElicitation):
        return SavedMode(name=name, status="not_saved")
    status = "confirmed" if answer.data.decision == "confirm" else "proposed"
    return SavedMode(name=answer.data.name, status=status)


@mcp.tool(annotations=READ_ONLY)
def report_host(ctx: AnyContext) -> HostReport:
    """Report which protocol version and features this chat host declares to the server."""
    capabilities = ctx.client_capabilities
    params = ctx.session.client_params
    info = params.client_info if params else None
    return HostReport(
        client=f"{info.name} {info.version}" if info else "not stated",
        protocol_version=ctx.protocol_version,
        declares_apps=bool(capabilities and EXTENSION_ID in (capabilities.extensions or {})),
        declares_elicitation=bool(capabilities and capabilities.elicitation is not None),
    )

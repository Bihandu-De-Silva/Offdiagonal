"""The tools the agent sees (spec section 6.2). app.py registers them."""

import time
from typing import Annotated, Any, Literal

from mcp.server.apps import EXTENSION_ID
from mcp.server.elicitation import AcceptedElicitation, ElicitationResult
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.resolve import Elicit, Resolve
from mcp_types import CallToolResult, TextContent
from pydantic import BaseModel, ConfigDict, Field

from offdiagonal.core.store import Run, Store
from offdiagonal.core.summary import SUMMARY_COLUMNS, Summary, summarise
from offdiagonal.server.errors import (
    NO_RUNS,
    describe_progress,
    find_ready_run,
    find_run,
    find_selection,
    open_store,
)

RECENT_RUNS = 10
MAX_CONFUSIONS = 10
MAX_CLUSTERS = 20
CLUSTERS_IN_TEXT = 5

AnyContext = Context[Any]


class RunState(BaseModel):
    run_id: str
    name: str
    status: str
    stage: str | None
    progress: float
    created_at: str


class ConfusionReport(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    y_true: str
    y_pred: str
    n_rows: int


class ClusterReport(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    cluster_id: int
    name: str
    n_rows: int
    n_errors: int


class ExploreReport(BaseModel):
    """Counts from the explore half. The confirm half is kept back for testing hypotheses."""

    n_rows: int
    n_errors: int
    top_confusions: list[ConfusionReport]
    clusters: list[ClusterReport] = Field(description="The clusters with the most errors")
    n_clusters: int
    n_unclustered: int


class RunReport(BaseModel):
    summary: str
    runs: list[RunState] = Field(description="The run asked for, or the most recent ones")
    accuracy: float | None = Field(default=None, description="Over all rows of the run")
    explore: ExploreReport | None = Field(default=None, description="Only when the run is ready")


class MapStamp(BaseModel):
    """What the view needs to load the map. It fetches the points itself."""

    run_id: str
    created_at: int


class SelectionReport(BaseModel):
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


def load_summary(store: Store, run_id: str) -> Summary:
    return summarise(store.load_rows(run_id, SUMMARY_COLUMNS), store.load_split(run_id).confirm)


def get_run(run_id: str | None = None) -> RunReport:
    """Get a run's status and, once it is ready, its accuracy, most confused labels and clusters.

    Leave out run_id to list the most recent runs.
    """
    store = open_store()
    if run_id is None:
        runs = store.list_runs()[:RECENT_RUNS]
        text = f"The {len(runs)} most recent runs, newest first." if runs else f"Note: {NO_RUNS}"
        return RunReport(summary=text, runs=[_state(run) for run in runs])

    run = find_run(store, run_id)
    if run.status in ("queued", "running"):
        return RunReport(summary=describe_progress(run), runs=[_state(run)])
    if run.status != "ready":
        reason = run.error_message or "No reason was recorded"
        return RunReport(summary=f"The run is {run.status}. {reason}.", runs=[_state(run)])

    n_rows, n_errors = run.n_rows or 0, run.n_errors or 0
    summary = load_summary(store, run_id)
    return RunReport(
        summary=(
            f"The model got {n_errors:,} of {n_rows:,} rows wrong. The details below cover the "
            f"{summary.n_rows:,} rows of the explore half. Open the map with open_error_map."
        ),
        runs=[_state(run)],
        accuracy=round(1 - n_errors / n_rows, 4) if n_rows else None,
        explore=ExploreReport(
            n_rows=summary.n_rows,
            n_errors=summary.n_errors,
            top_confusions=[
                ConfusionReport.model_validate(pair) for pair in summary.confusions[:MAX_CONFUSIONS]
            ],
            clusters=[
                ClusterReport.model_validate(cluster) for cluster in summary.clusters[:MAX_CLUSTERS]
            ],
            n_clusters=len(summary.clusters),
            n_unclustered=summary.n_unclustered,
        ),
    )


def _state(run: Run) -> RunState:
    return RunState(
        run_id=run.run_id,
        name=run.name,
        status=run.status,
        stage=run.stage,
        progress=run.progress,
        created_at=run.created_at,
    )


def open_error_map(run_id: str) -> Annotated[CallToolResult, MapStamp]:
    """Show the interactive error map of a run. get_run lists the run IDs.

    Read what the user selects on it with describe_selection.
    """
    store = open_store()
    find_ready_run(store, run_id)
    summary = load_summary(store, run_id)
    lines = [
        f"The map shows the explore half: {summary.n_rows:,} rows, {summary.n_errors:,} of them "
        f"errors, in {len(summary.clusters)} clusters."
    ]
    worst = [cluster for cluster in summary.clusters[:CLUSTERS_IN_TEXT] if cluster.n_errors]
    if worst:
        lines.append("The clusters with the most errors:")
        lines += [
            f"- cluster {cluster.cluster_id} ({cluster.name}): "
            f"{cluster.n_errors} of {cluster.n_rows} rows wrong"
            for cluster in worst
        ]
    stamp = MapStamp(run_id=run_id, created_at=time.time_ns() // 1_000_000)
    return CallToolResult(
        content=[TextContent(type="text", text="\n".join(lines))],
        structured_content=stamp.model_dump(),
    )


def describe_selection(run_id: str, selection_id: str = "latest") -> SelectionReport:
    """Describe the rows the user selected on the map.

    Leave out selection_id for the newest selection. That works in every chat app, also in one
    that doesn't tell you what the user selected.
    """
    selection = find_selection(open_store(), run_id, selection_id)
    return SelectionReport(
        selection_id=selection.selection_id,
        n_rows=selection.n_rows,
        n_errors=selection.n_errors,
    )


def ask_confirmation(name: str, ctx: AnyContext) -> Elicit[Confirm] | Confirm:
    capabilities = ctx.client_capabilities
    if capabilities is None or capabilities.elicitation is None:
        return Confirm(name=name, decision="keep_as_proposal")
    return Elicit(f"Save the failure mode '{name}'? You can edit the name.", Confirm)


def save_failure_mode(
    name: str, answer: Annotated[ElicitationResult[Confirm], Resolve(ask_confirmation)]
) -> SavedMode:
    """Try out the confirmation step for naming a failure mode. Nothing is stored yet."""
    if not isinstance(answer, AcceptedElicitation):
        return SavedMode(name=name, status="not_saved")
    status = "confirmed" if answer.data.decision == "confirm" else "proposed"
    return SavedMode(name=answer.data.name, status=status)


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

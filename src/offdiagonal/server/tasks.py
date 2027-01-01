"""Loading a file as a task of the protocol, for chat apps that support tasks (spec ADR-5).

The extension is specified at https://github.com/modelcontextprotocol/ext-tasks. The Python SDK
doesn't have it yet, so this is the server's side of it, as far as load_predictions needs it.

A task is only another way to look at a run: its ID is the run ID, and nothing else is kept. So a
task survives a restart, and get_run and open_error_map work with the same ID at the same time.
"""

from collections.abc import Sequence
from typing import Any, Literal

from anyio import to_thread
from mcp.server.context import CallNext, HandlerResult, ServerRequestContext
from mcp.server.extension import Extension, MethodBinding
from mcp.server.mcpserver import require_client_extension
from mcp.server.mcpserver.exceptions import ToolError
from mcp.shared.exceptions import MCPError
from mcp_types import (
    INVALID_PARAMS,
    CallToolRequestParams,
    CallToolResult,
    RequestParams,
    Result,
    TextContent,
)
from mcp_types.version import MODERN_PROTOCOL_VERSIONS

from offdiagonal.core.store import NotFoundError, Run, RunEndedError, Store
from offdiagonal.runs import describe_progress, start_next
from offdiagonal.server.errors import describe_failure, find_run, open_store, tool_error
from offdiagonal.server.tools_model import MAX_COLUMNS_LISTED, LoadReport

EXTENSION_ID = "io.modelcontextprotocol/tasks"
POLL_MILLISECONDS = 2_000

Context = ServerRequestContext[Any, Any]


class TaskParams(RequestParams):
    task_id: str


class TaskState(Result):
    """The specification's Task. ttl_ms stays null: a run is kept until the user deletes it."""

    result_type: Literal["task", "complete"] = "complete"
    task_id: str
    status: Literal["working", "completed", "cancelled"]
    status_message: str
    created_at: str
    last_updated_at: str
    ttl_ms: None = None
    poll_interval_ms: int = POLL_MILLISECONDS


class CompletedTask(TaskState):
    result: CallToolResult


class Tasks(Extension):
    identifier = EXTENSION_ID

    async def intercept_tool_call(
        self, params: CallToolRequestParams, ctx: Context, call_next: CallNext
    ) -> HandlerResult:
        """Answer load_predictions with a task, unless there is nothing left to wait for."""
        result = await call_next(ctx)
        if params.name != "load_predictions" or not _supports_tasks(ctx):
            return result
        if not isinstance(result, CallToolResult) or result.is_error:
            return result
        report = LoadReport.model_validate(result.structured_content)
        if report.status not in ("queued", "running"):
            return result
        task = await to_thread.run_sync(_look_up, report.run_id)
        if task.status != "working":
            return result
        return _on_the_wire(task.model_copy(update={"result_type": "task"}))

    def methods(self) -> Sequence[MethodBinding]:
        # Older versions of the protocol had a different kind of tasks under the same names.
        return [
            MethodBinding(method, TaskParams, handler, frozenset(MODERN_PROTOCOL_VERSIONS))
            for method, handler in (
                ("tasks/get", _get),
                ("tasks/update", _update),
                ("tasks/cancel", _cancel),
            )
        ]


def _supports_tasks(ctx: Context) -> bool:
    if ctx.protocol_version not in MODERN_PROTOCOL_VERSIONS:
        return False
    capabilities = ctx.session.client_capabilities
    return bool(capabilities and EXTENSION_ID in (capabilities.extensions or {}))


async def _get(ctx: Context, params: TaskParams) -> HandlerResult:
    require_client_extension(ctx, EXTENSION_ID)
    return _on_the_wire(await to_thread.run_sync(_look_up, params.task_id))


async def _update(ctx: Context, params: TaskParams) -> HandlerResult:
    """For answers to questions. We never ask any, and unknown answers are to be ignored."""
    require_client_extension(ctx, EXTENSION_ID)
    await to_thread.run_sync(_look_up, params.task_id)
    return {}


async def _cancel(ctx: Context, params: TaskParams) -> HandlerResult:
    require_client_extension(ctx, EXTENSION_ID)
    await to_thread.run_sync(_stop, params.task_id)
    return {}


def _look_up(task_id: str) -> TaskState:
    store = open_store()
    run = _find(store, task_id)
    if run.status in ("queued", "running"):
        # The run ID lets an agent that sees this open the map, which also shows the progress.
        return _describe(run, "working", f"{describe_progress(run)} Its ID is {run.run_id}.")
    if run.status == "cancelled":
        return _describe(run, "cancelled", describe_failure(store, run))
    if run.status == "ready":
        result, text = _loaded(store, run), "The error map is ready."
    else:
        # Not the status "failed": that one is for errors of the protocol, not of a tool.
        text = str(tool_error("RUN_FAILED", describe_failure(store, run)))
        result = CallToolResult(content=[TextContent(type="text", text=text)], is_error=True)
    return CompletedTask(**dict(_describe(run, "completed", text)), result=result)


def _find(store: Store, task_id: str) -> Run:
    try:
        return find_run(store, task_id)
    except ToolError:
        raise MCPError(code=INVALID_PARAMS, message="There is no such task") from None


def _describe(
    run: Run, status: Literal["working", "completed", "cancelled"], text: str
) -> TaskState:
    return TaskState(
        task_id=run.run_id,
        status=status,
        status_message=text,
        created_at=run.created_at,
        last_updated_at=run.heartbeat_at or run.created_at,
    )


def _loaded(store: Store, run: Run) -> CallToolResult:
    """What load_predictions would have said if it had waited."""
    names = store.load_rows(run.run_id)
    other = [name.removeprefix("meta.") for name in names if name.startswith("meta.")]
    report = LoadReport(
        summary="The file is loaded. Show it with open_error_map, and see get_run for its accuracy "
        "and for problems found in the file.",
        run_id=run.run_id,
        name=run.name,
        status=run.status,
        columns=run.config.get("columns", {}),
        other_columns=other[:MAX_COLUMNS_LISTED],
    )
    return CallToolResult(
        content=[TextContent(type="text", text=report.model_dump_json(indent=2))],
        structured_content=report.model_dump(),
    )


def _stop(task_id: str) -> None:
    """End the run. Its worker notices at the next heartbeat, and then stops and cleans up."""
    store = open_store()
    run = _find(store, task_id)
    if run.status not in ("queued", "running"):
        return
    try:
        store.cancel_run(task_id)
    except (NotFoundError, RunEndedError):
        return  # it ended by itself just now
    if run.status == "queued":
        store.discard_files(task_id)  # no worker had it yet, so nobody else would
    start_next(store)


def _on_the_wire(task: TaskState) -> dict[str, Any]:
    # exclude_none would drop ttlMs, which must be there even if it is null.
    data = task.model_dump(by_alias=True, mode="json", exclude={"result", "meta"})
    if isinstance(task, CompletedTask):
        data["result"] = task.result.model_dump(by_alias=True, mode="json", exclude_none=True)
    return data

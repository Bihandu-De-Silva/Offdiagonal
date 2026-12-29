"""Tool errors the agent can act on (spec section 6.5). Each says what to do next.

Any other exception reaches the agent only as "Error executing tool", because its message could
contain a file path or a row. The SDK writes the details to stderr.
"""

from typing import Literal

from mcp.server.mcpserver.exceptions import ToolError

from offdiagonal.core.store import NewerDatabaseError, NotFoundError, Run, Selection, Store

IDS_TO_LIST = 5

Code = Literal["RUN_NOT_READY", "RUN_FAILED", "NOT_FOUND", "EMPTY_SELECTION"]


def tool_error(code: Code, message: str) -> ToolError:
    return ToolError(f"{code}: {message}")


def open_store() -> Store:
    try:
        return Store()
    except NewerDatabaseError as error:
        raise ToolError(str(error)) from error


def find_run(store: Store, run_id: str) -> Run:
    try:
        return store.get_run(run_id)
    except NotFoundError:
        pass
    runs = store.list_runs()[:IDS_TO_LIST]
    if not runs:
        raise tool_error("NOT_FOUND", NO_RUNS)
    known = ", ".join(f"{run.run_id} ({run.status})" for run in runs)
    raise tool_error("NOT_FOUND", f"no such run. The most recent runs are: {known}.")


NO_RUNS = (
    "there are no runs yet. Ask the user to run `offdiagonal demo` in a terminal. If they "
    "already did, the terminal and the chat app are using different data folders: set "
    "OFFDIAGONAL_HOME to the same folder for both."
)


def find_ready_run(store: Store, run_id: str) -> Run:
    """The run, if it can be explored. If not, say why."""
    run = find_run(store, run_id)
    if run.status == "ready":
        return run
    if run.status in ("queued", "running"):
        raise tool_error("RUN_NOT_READY", f"{describe_progress(run)} Call get_run to check again.")
    reason = run.error_message or f"It was {run.status}"
    raise tool_error("RUN_FAILED", f"{reason}. Ask the user to create the run again.")


def describe_progress(run: Run) -> str:
    if run.status == "queued":
        return "The run is waiting to start."
    return f"The run is {run.progress:.0%} done, now {run.stage}."


def find_selection(store: Store, run_id: str, selection_id: str) -> Selection:
    find_run(store, run_id)
    try:
        return store.get_selection(run_id, selection_id)
    except NotFoundError:
        pass
    try:
        latest = store.get_selection(run_id)
    except NotFoundError:
        raise tool_error(
            "NOT_FOUND", "nothing is selected yet. Ask the user to select a region on the map."
        ) from None
    raise tool_error(
        "NOT_FOUND",
        f"this run has no such selection. The latest is {latest.selection_id}.",
    )

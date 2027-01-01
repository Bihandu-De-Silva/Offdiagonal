"""Tool errors the agent can act on (spec section 6.5). Each says what to do next.

Any other exception reaches the agent only as "Error executing tool", because its message could
contain a file path or a row. The SDK writes the details to stderr.
"""

from typing import Literal

from mcp.server.mcpserver.exceptions import ToolError

from offdiagonal.core.reading import LoadErrorCode
from offdiagonal.core.store import (
    WORKER_LOG,
    NewerDatabaseError,
    NotFoundError,
    Run,
    Selection,
    Store,
)
from offdiagonal.runs import describe_progress, start_next
from offdiagonal.server.host import is_public_demo

IDS_TO_LIST = 5

Code = (
    Literal["RUN_NOT_READY", "RUN_FAILED", "NOT_FOUND", "EMPTY_SELECTION", "DISK_FULL"]
    | Literal["INVALID_RULE", "NOTHING_TO_COMPARE", "NAME_TAKEN", "INVALID_NAME", "BUSY"]
    | LoadErrorCode
)


def tool_error(code: Code, message: str) -> ToolError:
    return ToolError(f"{code}: {message}")


def open_store() -> Store:
    try:
        return Store()
    except NewerDatabaseError as error:
        raise ToolError(str(error)) from error


def find_run(store: Store, run_id: str) -> Run:
    """The run as it is now. Asking about one that isn't finished also keeps things moving.

    There is no process that watches over the runs, so this is when a worker that died is noticed
    and when a run that was waiting behind it is started.
    """
    try:
        run = store.get_run(run_id)
        if run.status not in ("queued", "running"):
            return run
        start_next(store)
        return store.get_run(run_id)
    except NotFoundError:
        pass
    if is_public_demo():  # a run ID is all it takes to see a run, so never name another one
        raise tool_error("NOT_FOUND", NO_DEMO)
    runs = store.list_runs()[:IDS_TO_LIST]
    if not runs:
        raise tool_error("NOT_FOUND", NO_RUNS)
    known = ", ".join(f"{run.run_id} ({run.status})" for run in runs)
    raise tool_error("NOT_FOUND", f"no such run. The most recent runs are: {known}.")


NO_DEMO = "there is no such demo. Each one is deleted after a while. Begin again with start_demo."
NO_RUNS = (
    'there are no runs yet. Load a file with load_predictions, or use "demo" as its path for '
    "made-up data. If the user already ran `offdiagonal demo` in a terminal, the terminal and the "
    "chat app are using different data folders: set OFFDIAGONAL_HOME to the same one for both."
)


def find_ready_run(store: Store, run_id: str) -> Run:
    """The run, if it can be explored. If not, say why."""
    run = find_run(store, run_id)
    if run.status == "ready":
        return run
    if run.status in ("queued", "running"):
        raise tool_error("RUN_NOT_READY", f"{describe_progress(run)} Call get_run to check again.")
    raise tool_error("RUN_FAILED", describe_failure(store, run))


def describe_failure(store: Store, run: Run) -> str:
    text = f"The run {run.status}. " if run.status == "failed" else f"The run was {run.status}. "
    text += (run.error_message or "No reason was recorded").rstrip(".") + "."
    log = store.run_folder(run.run_id) / WORKER_LOG
    return f"{text} The user can find details in {log}." if log.exists() else text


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
            "NOT_FOUND",
            "nothing is selected yet. Select a group with select_rows. If the user sees the map, "
            "they can also draw around one there.",
        ) from None
    raise tool_error(
        "NOT_FOUND",
        f"this run has no such selection. The latest is {latest.selection_id}.",
    )

"""Command line entry point."""

import argparse
import os
import sys
import time
from collections.abc import Sequence

from offdiagonal import __version__

POLL_SECONDS = 0.5


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="offdiagonal",
        description="Find and verify patterns in a text classifier's mistakes.",
    )
    parser.add_argument("--version", action="version", version=f"offdiagonal {__version__}")
    commands = parser.add_subparsers(dest="command")
    serve = commands.add_parser(
        "serve", help="run the MCP server over stdio, for a chat host to start"
    )
    serve.add_argument(
        "folders",
        nargs="*",
        help="folders the server may open files in, instead of the ones in OFFDIAGONAL_ROOTS",
    )
    commands.add_parser("demo", help="build a run from made-up support tickets, to try things out")
    runs = commands.add_parser("runs", help="list the saved runs, or delete one")
    actions = runs.add_subparsers(dest="action", required=True)
    actions.add_parser("list", help="show every run, newest first")
    remove = actions.add_parser(
        "rm", help="delete a run for good: its copy of the data, tests, failure modes and report"
    )
    remove.add_argument("run_id")
    arguments = parser.parse_args(argv)

    if arguments.command == "serve":
        from offdiagonal.core.logs import log_to_stderr
        from offdiagonal.server.app import mcp  # slow to import, so only when serving

        log_to_stderr()
        _allow(arguments.folders)
        mcp.run()
        return 0
    if arguments.command == "demo":
        return _demo()
    if arguments.command == "runs":
        return _list_runs() if arguments.action == "list" else _delete_run(arguments.run_id)
    parser.print_help()
    return 0


def _allow(folders: Sequence[str]) -> None:
    """Allow these folders. The desktop extension passes the ones picked in its settings this way.

    An app may pass on the name of a setting that was left empty, such as ${user_config.folders}.
    """
    from offdiagonal.core.folders import SETTING

    chosen: list[str] = []
    for folder in folders:
        if not folder.strip() or folder.startswith("${"):
            continue
        if os.pathsep in folder:
            # It would be read as two folders, and the first could be one nobody meant to allow.
            sys.stderr.write(f'A folder with "{os.pathsep}" in its name can\'t be allowed.\n')
            continue
        chosen.append(folder)
    if chosen:
        os.environ[SETTING] = os.pathsep.join(chosen)


def _list_runs() -> int:
    from offdiagonal.core.store import Store

    for run in Store().list_runs():
        sys.stdout.write(f"{run.run_id}  {run.created_at[:16]}  {run.status}  {run.name}\n")
    return 0


def _delete_run(run_id: str) -> int:
    from offdiagonal.core.store import NotFoundError, Store

    store = Store()
    try:
        if store.has_worker(run_id):
            sys.stderr.write("This run is still being prepared. Delete it when that has ended.\n")
            return 1
        store.delete_run(run_id)
    except NotFoundError:
        sys.stderr.write("There is no such run. See `offdiagonal runs list`.\n")
        return 1
    sys.stdout.write(f"Deleted {run_id}\n")
    return 0


def _demo() -> int:
    from offdiagonal.core.store import WORKER_LOG, Store
    from offdiagonal.demo import queue_demo_run
    from offdiagonal.runs import describe_progress, start_next

    store = Store()
    run = queue_demo_run(store)
    if run.status == "ready":
        sys.stdout.write("The demo run already exists.\n")
    else:
        sys.stdout.write("Building the demo run. The first time can take a minute or two.\n")
        # A separate process does the work, as it does for the chat app. It carries on if this
        # command is stopped.
        shown = ""
        while run.status in ("queued", "running"):
            if shown != (shown := describe_progress(run)):
                sys.stdout.write(f"{shown}\n")
                sys.stdout.flush()
            start_next(store)
            time.sleep(POLL_SECONDS)
            run = store.get_run(run.run_id)
        if run.status != "ready":
            log = store.run_folder(run.run_id) / WORKER_LOG
            sys.stderr.write(f"The run is {run.status}. {run.error_message}.\nSee {log}\n")
            return 1
    sys.stdout.write(
        f"{run.run_id}: {run.n_rows} tickets, {run.n_errors} classified wrongly\n"
        f"Saved in {store.folder}\n"
    )
    return 0

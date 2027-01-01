"""Command line entry point."""

import argparse
import sys
from collections.abc import Sequence

from offdiagonal import __version__


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="offdiagonal",
        description="Find and verify patterns in a text classifier's mistakes.",
    )
    parser.add_argument("--version", action="version", version=f"offdiagonal {__version__}")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("serve", help="run the MCP server over stdio, for a chat host to start")
    commands.add_parser("demo", help="build a run from made-up support tickets, to try things out")
    arguments = parser.parse_args(argv)

    if arguments.command == "serve":
        from offdiagonal.core.logs import log_to_stderr
        from offdiagonal.server.app import mcp  # slow to import, so only when serving

        log_to_stderr()
        mcp.run()
        return 0
    if arguments.command == "demo":
        return _demo()
    parser.print_help()
    return 0


def _demo() -> int:
    from offdiagonal.core.store import Store
    from offdiagonal.demo import queue_demo_run

    store = Store()
    run = queue_demo_run(store)
    if run.status == "ready":
        sys.stdout.write("The demo run already exists.\n")
    else:
        sys.stdout.write("Building the demo run. The first time can take a minute or two.\n")
        sys.stdout.flush()
        from offdiagonal.worker import process_run  # slow to import, so after the message

        run = process_run(store, run.run_id)
    sys.stdout.write(
        f"{run.run_id}: {run.n_rows} tickets, {run.n_errors} classified wrongly\n"
        f"Saved in {store.folder}\n"
    )
    return 0

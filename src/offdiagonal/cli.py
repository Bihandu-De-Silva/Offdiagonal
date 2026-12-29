"""Command line entry point."""

import argparse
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
    arguments = parser.parse_args(argv)

    if arguments.command == "serve":
        from offdiagonal.server.app import mcp  # slow to import, so only when serving

        mcp.run()
        return 0
    parser.print_help()
    return 0

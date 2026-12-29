"""Command line entry point."""

import argparse
from collections.abc import Sequence
from importlib.metadata import version


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="offdiagonal",
        description="Find and verify patterns in a text classifier's mistakes.",
    )
    parser.add_argument(
        "--version", action="version", version=f"offdiagonal {version('offdiagonal')}"
    )
    parser.parse_args(argv)
    parser.print_help()
    return 0

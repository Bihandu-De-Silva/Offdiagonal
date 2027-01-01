"""Measures the waiting times in section 13.1 of the spec, the way a chat app would notice them.

It starts the real server as its own process, loads made-up files of several sizes into an empty
data folder, and times calls over the real connection. Nothing is shortened or replaced.

Two libraries compile themselves the first time they are used, and keep the result. Here they keep
it in an empty folder, so the first file shows how long that takes on a new installation.

Run it with `uv run python bench/speed.py`, on a computer that is doing nothing else, and add
`--save` to replace the numbers in `bench/results/`. What happens inside the browser is measured
separately, by `view/e2e/speed.bench.ts`.
"""

import argparse
import asyncio
import csv
import json
import os
import platform
import random
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable
from importlib.metadata import version
from math import cos, pi, sin
from pathlib import Path
from statistics import median
from typing import Any

from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client

from offdiagonal.core.store import Run, Store
from offdiagonal.demo import BASE_ERROR_RATE, CATEGORIES, SPECIAL_GROUPS, generate

SIZES = (1_000, 10_000, 50_000)
STARTS = 5
CORNERS = 60  # of the lasso
SPECIAL_SHARE = 0.04  # of the rows, for each special kind of ticket
POLL_SECONDS = 0.1
FIRST_FILE = 10_001  # rows
SMALL_FILE = 1_001  # below 4,096 rows, umap needs some parts that larger files don't
RESULTS = Path(__file__).parent / "results"


def write_file(path: Path, n_rows: int) -> None:
    """Tickets like the demo's, in a file with an ID, a confidence and an extra column."""
    rng = random.Random(n_rows)  # noqa: S311 - repeatable, not secret
    ordinary = _ordinary_texts()
    kinds = [*SPECIAL_GROUPS, None]
    weights = [SPECIAL_SHARE] * len(SPECIAL_GROUPS) + [1 - SPECIAL_SHARE * len(SPECIAL_GROUPS)]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "text", "y_true", "y_pred", "confidence", "channel"])
        for row, kind in enumerate(rng.choices(kinds, weights, k=n_rows)):
            y_true, y_wrong = rng.sample(CATEGORIES, 2)
            if kind:
                text, rate = kind.write(rng, y_true, y_wrong), kind.error_rate
            else:
                # The order number keeps most of these unique, as in a real file.
                text = f"{rng.choice(ordinary)} Reference {rng.randint(100_000, 999_999)}."
                rate = BASE_ERROR_RATE
            y_pred = y_wrong if rng.random() < rate else y_true
            channel = rng.choice(("email", "chat", "web form"))
            writer.writerow([row, text, y_true, y_pred, round(rng.random(), 3), channel])


def _ordinary_texts() -> list[str]:
    demo = generate(0)
    special = {row_id for group in demo.truth.groups for row_id in group.row_ids}
    return [row.text for row in demo.rows if row.id not in special]


def server(home: Path, files: Path) -> StdioServerParameters:
    folders = {
        "OFFDIAGONAL_HOME": str(home),
        "OFFDIAGONAL_ROOTS": str(files),
        "NUMBA_CACHE_DIR": str(files.parent / "compiled"),
    }
    return StdioServerParameters(
        command=sys.executable,
        args=["-c", "from offdiagonal.cli import main; main(['serve'])"],
        env={**os.environ, **folders},
    )


async def time_start(home: Path, files: Path) -> float:
    """From starting the process to knowing its tools, in milliseconds."""
    begin = time.perf_counter()
    async with Client(stdio_client(server(home, files))) as client:
        await client.list_tools()
        return _since(begin)


async def measure_run(home: Path, files: Path, n_rows: int, repeats: int) -> dict[str, Any]:
    """Load one file and use every tool on it."""
    file = files / f"{n_rows}.csv"
    write_file(file, n_rows)
    async with Client(stdio_client(server(home, files))) as client:

        async def call(tool: str, **arguments: Any) -> dict[str, Any]:
            result = await client.call_tool(tool, arguments)
            if result.is_error or result.structured_content is None:
                raise RuntimeError(f"{tool} failed: {result.content}")
            return result.structured_content

        begin = time.perf_counter()
        loaded = await call("load_predictions", path=str(file))
        load_ms = _since(begin)
        run = await _wait_until_ready(Store(home), loaded["run_id"])
        process_s = _since(begin) / 1000

        run_id = run.run_id
        lasso = {"kind": "polygon", "points": _circle()}
        rule = {"field": "word_count", "op": "lte", "value": 5}
        begin = time.perf_counter()
        await call("test_hypothesis", run_id=run_id, statement="Short tickets", rule=rule)
        first_test = _since(begin)  # it loads a library

        calls: dict[str, Callable[[], Awaitable[Any]]] = {
            "save_selection": lambda: call("save_selection", run_id=run_id, region=lasso),
            "get_map_points": lambda: call("get_map_points", run_id=run_id),
            "get_map_state": lambda: call("get_map_state", run_id=run_id),
            "open_error_map": lambda: call("open_error_map", run_id=run_id),
            "get_run": lambda: call("get_run", run_id=run_id),
            "describe_selection": lambda: call("describe_selection", run_id=run_id),
            "select_rows, by a rule": lambda: call("select_rows", run_id=run_id, rule=rule),
            "test_hypothesis": lambda: call(
                "test_hypothesis", run_id=run_id, statement="Short tickets", rule=rule
            ),
        }
        tools = {name: await _repeat(action, repeats) for name, action in calls.items()}
    return {
        "rows": n_rows,
        "file_mb": round(file.stat().st_size / 1e6, 2),
        "load_predictions_ms": round(load_ms),
        "processing_s": round(process_s, 1),
        "first_test_hypothesis_ms": round(first_test),
        "tools_ms": tools,
    }


async def _repeat(action: Callable[[], Awaitable[Any]], repeats: int) -> dict[str, int]:
    times: list[float] = []
    for _ in range(repeats):
        begin = time.perf_counter()
        await action()
        times.append(_since(begin))
    return {"median": round(median(times)), "slowest": round(max(times))}


async def _wait_until_ready(store: Store, run_id: str) -> Run:
    while (run := store.get_run(run_id)).status in ("queued", "running"):
        await asyncio.sleep(POLL_SECONDS)
    if run.status != "ready":
        raise RuntimeError(f"The run is {run.status}: {run.error_message}")
    return run


def _circle() -> list[list[int]]:
    """A lasso around the middle of the map."""
    angles = [2 * pi * corner / CORNERS for corner in range(CORNERS)]
    return [[round(2048 + 900 * cos(angle)), round(2048 + 900 * sin(angle))] for angle in angles]


def _since(begin: float) -> float:
    return (time.perf_counter() - begin) * 1000


def describe_machine() -> dict[str, Any]:
    packages = ("numpy", "pyarrow", "scikit-learn", "umap-learn", "mcp")
    return {
        "system": f"{platform.system()} {platform.machine()}",
        "processor": _processor(),
        "cores": os.cpu_count(),
        "python": platform.python_version(),
        "versions": {package: version(package) for package in packages},
    }


def _processor() -> str:
    try:
        lines = Path("/proc/cpuinfo").read_text("utf-8").splitlines()
    except OSError:  # there is no such file outside Linux
        return platform.processor()
    names = (line.split(":", 1)[1].strip() for line in lines if line.startswith("model name"))
    return next(names, platform.processor())


async def measure(sizes: list[int], repeats: int) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as folder:
        home, files = Path(folder) / "home", Path(folder) / "files"
        files.mkdir()
        starts = [await time_start(home, files) for _ in range(STARTS)]
        first = await measure_run(home, files, FIRST_FILE, 1)
        await measure_run(home, files, SMALL_FILE, 1)  # so the rest has nothing left to compile
        return {
            "machine": describe_machine(),
            "first_file": {key: first[key] for key in ("rows", "processing_s")},
            "server_start_ms": {"median": round(median(starts)), "slowest": round(max(starts))},
            "repeats": repeats,
            "runs": [await measure_run(home, files, size, repeats) for size in sizes],
        }


def table(results: dict[str, Any]) -> str:
    """The results as Markdown, with one column per file size."""
    runs = results["runs"]
    start, first = results["server_start_ms"], results["first_file"]
    lines = [
        f"Server start: {start['median']:,} ms (slowest {start['slowest']:,})",
        f"First file on a new installation, {first['rows']:,} rows: {first['processing_s']:,} s",
        "",
        "| | " + " | ".join(f"{run['rows']:,} rows" for run in runs) + " |",
        "|---" * (len(runs) + 1) + "|",
    ]

    def add(name: str, values: list[str]) -> None:
        lines.append(f"| {name} | " + " | ".join(values) + " |")

    add("load_predictions returns", [f"{run['load_predictions_ms']:,} ms" for run in runs])
    add("Until the map is ready", [f"{run['processing_s']:,} s" for run in runs])
    add("First test_hypothesis", [f"{run['first_test_hypothesis_ms']:,} ms" for run in runs])
    for tool in runs[0]["tools_ms"]:
        times = [run["tools_ms"][tool] for run in runs]
        add(tool, [f"{each['median']:,} ms (slowest {each['slowest']:,})" for each in times])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Measure how long the server's answers take.")
    parser.add_argument("--rows", type=int, nargs="+", default=list(SIZES))
    parser.add_argument("--repeats", type=int, default=10, help="calls of each tool")
    parser.add_argument("--save", action="store_true", help="replace the file in bench/results")
    options = parser.parse_args()
    results = asyncio.run(measure(options.rows, options.repeats))
    print(table(results))
    if options.save:
        RESULTS.mkdir(exist_ok=True)
        numbers = json.dumps(results, indent=2) + "\n"
        (RESULTS / "speed.json").write_text(numbers, "utf-8", newline="\n")

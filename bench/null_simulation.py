"""Shows why ideas are tested on held-out rows (spec sections 1.3 and 14.3).

Every dataset here has purely random errors, so there is no pattern to find. Each time, the
worst-looking part of the map is picked in the explore half and tested twice: on those same rows,
and on the held-out rows of the same part. Any "significant" result is a false alarm.

Run it with `uv run python bench/null_simulation.py`, and add `--save` to replace the numbers and
the chart in `bench/results/`. The same seed always gives the same numbers.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from offdiagonal.core.split import split_rows
from offdiagonal.core.stats import ALPHA, MIN_ROWS, excess_error_p, wilson

ROWS = 2_000
ERROR_RATE = 0.13
SQUARES_PER_SIDE = 5  # 25 parts of the map, with about 40 explore rows each
RESULTS = Path(__file__).parent / "results"


def p_values(seed: int, dataset: int) -> tuple[float, float]:
    """Make one dataset and return the worst part's p-value on the same and on held-out rows."""
    rng = np.random.default_rng([seed, dataset])
    is_error = rng.random(ROWS) < ERROR_RATE
    column, row = rng.integers(SQUARES_PER_SIDE, size=(2, ROWS))
    part = column * SQUARES_PER_SIDE + row
    confirm = split_rows([f"ticket {number}" for number in range(ROWS)], is_error, seed=dataset)

    parts = SQUARES_PER_SIDE**2
    seen = np.bincount(part[~confirm], minlength=parts)
    wrong = np.bincount(part[~confirm & is_error], minlength=parts)
    rates = np.where(seen >= MIN_ROWS, wrong / np.maximum(seen, 1), -1)
    picked = part == rates.argmax()

    def test(half: np.ndarray[Any, np.dtype[np.bool_]]) -> float:
        inside, outside = half & picked, half & ~picked
        return excess_error_p(
            int(is_error[inside].sum()),
            int(inside.sum()),
            int(is_error[outside].sum()),
            int(outside.sum()),
        )

    return test(~confirm), test(confirm)


def simulate(datasets: int, seed: int) -> dict[str, Any]:
    """Count false alarms over many datasets. Each dataset has its own seed, so order is free."""
    with ProcessPoolExecutor(mp_context=get_context("spawn")) as pool:
        pairs = list(pool.map(partial(p_values, seed), range(datasets), chunksize=50))
    results: dict[str, Any] = {
        "datasets": datasets,
        "seed": seed,
        "rows_per_dataset": ROWS,
        "error_rate": ERROR_RATE,
        "parts_of_the_map": SQUARES_PER_SIDE**2,
        "significant_below": ALPHA,
    }
    for name, values in zip(("same_rows", "held_out_rows"), zip(*pairs, strict=True), strict=True):
        alarms = sum(p < ALPHA for p in values)
        low, high = wilson(alarms, datasets)
        results[name] = {
            "false_alarms": alarms,
            "share": round(alarms / datasets, 4),
            "interval_95": [round(low, 4), round(high, 4)],
        }
    return results


def chart(results: dict[str, Any]) -> str:
    """Draw both shares as an SVG image. Two bars don't justify adding a plotting library."""
    left, width, full = 170, 400, 0.8  # the axis runs from 0 to 80%
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 230" role="img"'
        ' font-family="system-ui, sans-serif" font-size="14" fill="#666666">',
        "<title>False alarms when there is no pattern to find</title>",
        '<rect width="640" height="230" fill="#ffffff"/>',
        '<text x="20" y="32" font-size="16" font-weight="600" fill="#191919">'
        "False alarms when there is no pattern to find</text>",
        f'<text x="20" y="54">Share of {results["datasets"]:,} random datasets where the '
        "worst-looking part tests as significant</text>",
    ]
    for tick in (0, 0.2, 0.4, 0.6, 0.8):
        x = left + width * tick / full
        lines.append(f'<path d="M{x:g} 82V182" stroke="#e5e5e5"/>')
        lines.append(f'<text x="{x:g}" y="202" text-anchor="middle">{tick:.0%}</text>')
    for y, label, key in ((96, "Same rows", "same_rows"), (144, "Held-out rows", "held_out_rows")):
        share = results[key]["share"]
        end = left + width * share / full
        lines.append(f'<text x="{left - 12}" y="{y + 17}" text-anchor="end">{label}</text>')
        lines.append(
            f'<path d="M{left} {y}H{end - 4:g}q4 0 4 4v16q0 4 -4 4H{left}z" fill="#257de0"/>'
        )
        # The label of a short bar has to clear the dashed line.
        after = max(end, left + width * ALPHA / full) + 8
        lines.append(f'<text x="{after:g}" y="{y + 17}" fill="#191919">{share:.1%}</text>')
    x = left + width * ALPHA / full
    lines.append(
        f'<path d="M{x:g} 82V182" stroke="#666666" stroke-width="1.5" stroke-dasharray="6 4"/>'
    )
    lines.append(f'<text x="{x:g}" y="76" text-anchor="middle">allowed: {ALPHA:.0%}</text>')
    return "\n".join([*lines, "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Count false alarms when there is no pattern.")
    parser.add_argument("--datasets", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", action="store_true", help="replace the files in bench/results")
    options = parser.parse_args()
    results = simulate(options.datasets, options.seed)
    numbers = json.dumps(results, indent=2) + "\n"
    print(numbers, end="")
    if options.save:
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "null_simulation.json").write_text(numbers, "utf-8", newline="\n")
        (RESULTS / "null_simulation.svg").write_text(chart(results), "utf-8", newline="\n")

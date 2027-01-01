"""Compares embedders on sentences that people wrote, where a pattern is a shared meaning.

The tickets of `recovery.py` are filled-in templates, so texts that mean the same also share their
words there. That can't show what a language model adds. CLINC150 has 150 kinds of requests to an
assistant, each put in 150 different ways by different people.

Each dataset holds 30 kinds with 100 requests each. One kind is wrong 45% of the time and the rest
10%. Three things are measured:

- Together: how many kinds have a cluster that is mostly them (sharing at least half of the rows
  that either has).
- Reached: whether such a cluster of the planted kind is among the three that look worst on the
  explore half. That is where a user would draw a lasso.
- Found: whether the automatic search of `recovery.py` ends with a supported rule for it.

Get the dataset from https://archive.ics.uci.edu/dataset/570/clinc150 (CC BY 3.0) and run
`uv run python -m bench.real_texts path/to/data_full.json`, with `--save` to replace the numbers
in `bench/results/`. The language models come from `offdiagonal get-model`.
"""

import argparse
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from bench.recovery import (
    IDEAS,
    RESULTS,
    SAME,
    keep_models,
    overlap,
    rank_clusters,
    search,
    share,
    supported,
)
from offdiagonal.core.cluster import cluster_rows
from offdiagonal.core.embed import embed
from offdiagonal.core.models import MODELS, TFIDF
from offdiagonal.core.split import split_rows
from offdiagonal.demo import BASE_ERROR_RATE, CATEGORIES

KINDS = 30
ROWS_PER_KIND = 100
PLANTED_ERROR_RATE = 0.45
PLANTS = 10  # how many of the kinds are planted in turn, for each set of texts


def read_requests(path: Path) -> dict[str, list[str]]:
    """The requests of each kind. Requests that fit no kind are left out."""
    data = json.loads(path.read_text("utf-8"))
    kinds: dict[str, list[str]] = {}
    for part in ("train", "val", "test"):
        for text, kind in data[part]:
            kinds.setdefault(kind, []).append(text)
    return kinds


def try_texts(
    requests: dict[str, list[str]], embedder: str, number: int
) -> tuple[list[bool], list[bool], list[bool]]:
    rng = random.Random(f"{number}/real texts")  # noqa: S311 - repeatable, not secret
    chosen = rng.sample(sorted(requests), KINDS)
    rows = [(text, kind) for kind in chosen for text in rng.sample(requests[kind], ROWS_PER_KIND)]
    rng.shuffle(rows)
    texts = [text for text, _ in rows]
    kinds = np.array([kind for _, kind in rows])
    clusters = cluster_rows(embed(texts, number, embedder))
    numbers = range(int(clusters.max()) + 1)

    def has_cluster(kind: str) -> bool:
        return any(overlap(clusters == n, kinds == kind) >= SAME for n in numbers)

    together = [has_cluster(kind) for kind in chosen]
    reached: list[bool] = []
    found: list[bool] = []
    for planted in chosen[:PLANTS]:
        noise = np.random.default_rng([number, chosen.index(planted)])
        target = kinds == planted
        is_error = noise.random(len(rows)) < np.where(target, PLANTED_ERROR_RATE, BASE_ERROR_RATE)
        y_true = [rng.choice(CATEGORIES) for _ in rows]
        y_pred = [
            rng.choice([other for other in CATEGORIES if other != label]) if wrong else label
            for label, wrong in zip(y_true, is_error, strict=True)
        ]
        table = {"text": texts, "y_true": y_true, "y_pred": y_pred}
        confirm = split_rows(texts, is_error, number)
        worst = rank_clusters(clusters, confirm, is_error)[:IDEAS]
        reached.append(any(overlap(clusters == n, target) >= SAME for n in worst))
        ideas = search(table, clusters, confirm, is_error)
        held_up = zip(ideas, supported(ideas, confirm, table), strict=True)
        found.append(any(yes and overlap(idea, target) >= SAME for idea, yes in held_up))
    return together, reached, found


def measure(path: Path, embedder: str, texts: int) -> dict[str, Any]:
    os.environ |= {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    with ProcessPoolExecutor(mp_context=get_context("spawn"), initializer=keep_models) as pool:
        found = list(pool.map(partial(try_texts, read_requests(path), embedder), range(texts)))
    names = ("kinds_together", "planted_kind_reached", "planted_kind_found")
    return {
        name: share([answer for batch in found for answer in batch[place]])
        for place, name in enumerate(names)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare embedders on real sentences.")
    parser.add_argument("file", type=Path, help="data_full.json from CLINC150")
    parser.add_argument("--texts", type=int, default=40, help="sets of texts for each embedder")
    parser.add_argument("--save", action="store_true", help="replace the file in bench/results")
    options = parser.parse_args()
    results = {name: measure(options.file, name, options.texts) for name in (TFIDF, *MODELS)}
    print("| Embedder | Kinds together | Planted kind reached | Found by the search |")
    print("|---|---|---|---|")
    for name, numbers in results.items():
        print(f"| {name} | {' | '.join(f'{n["share"]:.0%}' for n in numbers.values())} |")
    if options.save:
        text = json.dumps({"sets_of_texts": options.texts, **results}, indent=2) + "\n"
        (RESULTS / "real_texts.json").write_text(text, "utf-8", newline="\n")

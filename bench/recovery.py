"""Measures how often a real pattern is found, and how often a false one is (spec section 14.3).

Every dataset holds 3,000 made-up support tickets, with five special kinds of tickets among them.
At most one kind has a raised error rate: that is the planted pattern. The other kinds look just
as special but are wrong no more often than ordinary tickets, so they are decoys.

Two questions are asked of each dataset, with the same code that the tools use:

- Test: if someone already has the right idea, do the held-out rows support it? All five kinds
  are tested, so the correction for several ideas counts too.
- Search: can a simple fixed procedure find the pattern without help? It takes the three clusters
  whose explore rows look worst, turns the largest difference of each into a rule, and tests
  those. It stands in for a user and an agent, who may do better or worse.

Run it with `uv run python bench/recovery.py`, and add `--save` to replace the numbers in
`bench/results/`. `--embedder` tries a language model instead of TF-IDF, after
`offdiagonal get-model`. The same seed always gives the same numbers on the same versions of the
libraries.
"""

import argparse
import json
import os
import random
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cache, partial
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from offdiagonal.core import embed as embedding
from offdiagonal.core.cluster import cluster_rows
from offdiagonal.core.contrast import Difference, find_differences
from offdiagonal.core.embed import embed
from offdiagonal.core.features import Rows, field_kinds, find_links, numeric_values
from offdiagonal.core.hypothesis import Counts, count_held_out, judge
from offdiagonal.core.models import MODELS, TFIDF
from offdiagonal.core.rules import Mask, matching_rows, parse_rule, rule_sha256
from offdiagonal.core.split import split_rows
from offdiagonal.core.stats import wilson
from offdiagonal.demo import (
    BASE_ERROR_RATE,
    CATEGORIES,
    CLOSINGS,
    OPENINGS,
    PATTERNS,
    PROBLEMS,
    PRODUCTS,
    SPECIAL_GROUPS,
)

ROWS = 3_000
GROUP_SIZES = (30, 60, 120, 240)  # rows of each special kind, about half of them held out
ERROR_RATES = (0.15, 0.20, 0.30, 0.45)  # of the planted kind. All other tickets: 10%
IDEAS = 3  # how many the search may test, as in the skill
SAME = 0.5  # a rule has found a pattern if they share this much of the rows either one has
ORDINARY = "ordinary"
KINDS = tuple(spec.name for spec in SPECIAL_GROUPS)
RESULTS = Path(__file__).parent / "results"


@dataclass(frozen=True)
class Tickets:
    """The texts, and everything that can be worked out before it is known which are wrong."""

    kinds: NDArray[np.str_]
    texts: list[str]
    y_true: list[str]
    y_wrong: list[str]
    clusters: NDArray[np.int32]
    matches: dict[str, Mask]  # the rows that the right rule for each kind matches


@dataclass(frozen=True)
class Outcome:
    """What one dataset gave. A false alarm is a supported rule that is wrong about the truth."""

    size: int
    rate: float
    planted: str | None
    test_found: bool
    test_false_alarm: bool
    search_found: bool
    search_false_alarm: bool


def write_tickets(size: int, seed: int, embedder: str = TFIDF) -> Tickets:
    rng = random.Random(f"{seed}/{size}/recovery")  # noqa: S311 - repeatable, not secret
    plan = [(spec.name, spec.write, size) for spec in SPECIAL_GROUPS]
    plan.append((ORDINARY, _ordinary, ROWS - size * len(SPECIAL_GROUPS)))
    tickets: list[tuple[str, str, str, str]] = []
    seen: set[str] = set()
    for kind, write, count in plan:
        target = len(tickets) + count
        while len(tickets) < target:
            y_true, y_wrong = rng.sample(CATEGORIES, 2)
            text = write(rng, y_true, y_wrong)
            if text not in seen:
                seen.add(text)
                tickets.append((kind, text, y_true, y_wrong))
    rng.shuffle(tickets)

    kinds, texts, y_true, y_wrong = (list(column) for column in zip(*tickets, strict=True))
    rows = {"text": texts, "y_true": y_true, "y_pred": y_true}
    return Tickets(
        np.array(kinds),
        texts,
        y_true,
        y_wrong,
        cluster_rows(embed(texts, seed, embedder)),
        {
            spec.name: matching_rows(parse_rule(spec.rule, field_kinds(rows)), rows)
            for spec in SPECIAL_GROUPS
        },
    )


def _ordinary(rng: random.Random, category: str, other: str) -> str:
    problem = rng.choice(PROBLEMS[category]).format(
        p=rng.choice(PRODUCTS),
        n=rng.randint(10000, 99999),
        a=rng.randint(15, 400),
        d=rng.randint(2, 20),
    )
    return f"{rng.choice(OPENINGS)} {problem} {rng.choice(CLOSINGS)}"


def try_dataset(
    tickets: Tickets, planted: str | None, rate: float, size: int, seed: int
) -> Outcome:
    """Make mistakes in the tickets at the chosen rates, and see what can be found."""
    rng = np.random.default_rng([seed, size, round(rate * 100), KINDS.index(planted or KINDS[0])])
    chance = np.where(tickets.kinds == planted, rate, BASE_ERROR_RATE)
    is_error = rng.random(ROWS) < chance
    y_pred = [
        wrong if error else true
        for error, true, wrong in zip(is_error, tickets.y_true, tickets.y_wrong, strict=True)
    ]
    rows = {"text": tickets.texts, "y_true": tickets.y_true, "y_pred": y_pred}
    confirm = split_rows(tickets.texts, is_error, seed)

    kinds_supported = supported([tickets.matches[kind] for kind in KINDS], confirm, rows)
    test_supported = {kind for kind, yes in zip(KINDS, kinds_supported, strict=True) if yes}

    ideas = search(rows, tickets.clusters, confirm, is_error)
    held_up = [
        idea for idea, yes in zip(ideas, supported(ideas, confirm, rows), strict=True) if yes
    ]
    target = tickets.kinds == planted
    return Outcome(
        size=size,
        rate=rate,
        planted=planted,
        test_found=planted in test_supported,
        test_false_alarm=bool(test_supported - {planted}),
        search_found=any(overlap(idea, target) >= SAME for idea in held_up),
        # We set each row's chance of being wrong, so we know which rules are really true.
        search_false_alarm=any(chance[idea].mean() <= chance[~idea].mean() for idea in held_up),
    )


def supported(ideas: Sequence[Mask], confirm: Mask, rows: Rows) -> list[bool]:
    """Test ideas on the held-out rows, as test_hypothesis does, and judge them together."""
    counts = [count_held_out(idea, confirm, rows) for idea in ideas]
    tested = [count for count in counts if _can_test(count)]
    p_values = [count.p_value for count in tested]
    verdicts = iter([judge(count, p_values, n).verdict for n, count in enumerate(tested)])
    return [_can_test(count) and next(verdicts) == "supported" for count in counts]


def _can_test(counts: Counts) -> bool:
    return counts.n_in > 0 and counts.n_out > 0


def rank_clusters(clusters: NDArray[np.int32], confirm: Mask, is_error: Mask) -> list[int]:
    """All clusters, those that look worst on the explore half first."""
    explore = ~confirm
    looks: list[tuple[float, int]] = []
    for cluster in range(int(clusters.max()) + 1):
        inside, outside = explore & (clusters == cluster), explore & (clusters != cluster)
        counts = Counts(
            int(inside.sum()),
            int((inside & is_error).sum()),
            int(outside.sum()),
            int((outside & is_error).sum()),
        )
        looks.append((counts.p_value, cluster))
    return [cluster for _, cluster in sorted(looks)]


def search(rows: Rows, clusters: NDArray[np.int32], confirm: Mask, is_error: Mask) -> list[Mask]:
    """Suggest ideas from the explore half only, without knowing what was planted."""
    explore = ~confirm
    places: list[int] = np.flatnonzero(explore).tolist()
    explore_rows = {name: [values[row] for row in places] for name, values in rows.items()}
    kinds, links = field_kinds(rows), find_links(explore_rows)
    ideas: dict[str, Mask] = {}
    for cluster in rank_clusters(clusters, confirm, is_error):
        inside = explore & (clusters == cluster)
        differences = find_differences(rows, inside, explore & ~inside)
        if differences:
            data = write_rule(differences[0], rows, explore)
            rule = parse_rule(data, kinds, links)
            ideas.setdefault(rule_sha256(rule), matching_rows(rule, rows))
        if len(ideas) == IDEAS:
            break
    return list(ideas.values())


def write_rule(difference: Difference, rows: Rows, explore: Mask) -> dict[str, Any]:
    """The plainest rule for a difference. Numbers are cut halfway between the two averages."""
    field = difference.field
    if field == "text":
        return {"field": field, "op": "contains", "value": difference.values[0]}
    if difference.values:
        return {"field": field, "op": "eq", "value": difference.values[0]}
    more = difference.inside > difference.outside
    if difference.measure == "share":
        return {"field": field, "op": "eq", "value": more}
    halfway = (difference.inside + difference.outside) / 2
    values = numeric_values(rows, field)[explore]
    # The nearest value that occurs reads better than the exact middle, and matches the same.
    beyond = values[values >= halfway] if more else values[values <= halfway]
    edge = float(beyond.min() if more else beyond.max())
    return {"field": field, "op": "gte" if more else "lte", "value": edge}


def overlap(first: Mask, second: Mask) -> float:
    return float((first & second).sum() / max((first | second).sum(), 1))


def keep_models() -> None:
    """Load a language model once per process, and not again for each set of texts."""
    embedding.load_model = cache(embedding.load_model)


def try_texts(seed: int, embedder: str, size: int, number: int) -> list[Outcome]:
    """All datasets that share one set of texts, which is what takes the time to prepare."""
    dataset_seed = seed * 1_000_000 + number
    tickets = write_tickets(size, dataset_seed, embedder)
    plans = [(None, BASE_ERROR_RATE), *product((spec.name for spec in PATTERNS), ERROR_RATES)]
    return [try_dataset(tickets, planted, rate, size, dataset_seed) for planted, rate in plans]


def measure(texts: int, seed: int, embedder: str = TFIDF) -> dict[str, Any]:
    """Try every size and strength on `texts` sets of texts for each size."""
    jobs = list(product(GROUP_SIZES, range(texts)))
    # One thread each: the processes already keep every core busy.
    os.environ |= {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    with ProcessPoolExecutor(mp_context=get_context("spawn"), initializer=keep_models) as pool:
        found = pool.map(partial(try_texts, seed, embedder), *zip(*jobs, strict=True), chunksize=1)
        outcomes = [outcome for batch in found for outcome in batch]
    return {
        "seed": seed,
        "embedder": embedder,
        "rows_per_dataset": ROWS,
        "error_rate_elsewhere": BASE_ERROR_RATE,
        "ideas_per_search": IDEAS,
        "nothing_planted": [
            {
                "rows_of_each_kind": size,
                **_false_alarms([o for o in outcomes if o.size == size and o.planted is None]),
            }
            for size in GROUP_SIZES
        ],
        "planted": [
            _summarise(
                size, rate, [o for o in outcomes if o.size == size and o.planted and o.rate == rate]
            )
            for size, rate in product(GROUP_SIZES, ERROR_RATES)
        ],
    }


def _summarise(size: int, rate: float, outcomes: Sequence[Outcome]) -> dict[str, Any]:
    kinds = {spec.name: [o for o in outcomes if o.planted == spec.name] for spec in PATTERNS}
    return {
        "rows_of_the_pattern": size,
        "error_rate": rate,
        "test_supports": share([o.test_found for o in outcomes]),
        "test_supports_by_kind": {
            kind: share([o.test_found for o in some])["share"] for kind, some in kinds.items()
        },
        "search_finds": share([o.search_found for o in outcomes]),
        "search_finds_by_kind": {
            kind: share([o.search_found for o in some])["share"] for kind, some in kinds.items()
        },
        **_false_alarms(outcomes),
    }


def _false_alarms(outcomes: Sequence[Outcome]) -> dict[str, Any]:
    return {
        "datasets": len(outcomes),
        "test_false_alarms": share([o.test_false_alarm for o in outcomes]),
        "search_false_alarms": share([o.search_false_alarm for o in outcomes]),
    }


def share(answers: Sequence[bool]) -> dict[str, Any]:
    low, high = wilson(sum(answers), len(answers))
    return {
        "share": round(sum(answers) / len(answers), 4),
        "interval_95": [round(low, 4), round(high, 4)],
    }


def tables(results: dict[str, Any]) -> str:
    """The results as Markdown: one row per size, one column per error rate."""
    cells = {(cell["rows_of_the_pattern"], cell["error_rate"]): cell for cell in results["planted"]}
    parts: list[str] = []
    for title, key in (
        ("The right idea, tested on held-out rows, is supported", "test_supports"),
        ("The search finds the pattern by itself", "search_finds"),
        ("False alarms when testing", "test_false_alarms"),
        ("False alarms of the search", "search_false_alarms"),
    ):
        head = " | ".join(f"{rate:.0%} wrong" for rate in ERROR_RATES)
        lines = [f"{title}:", "", f"| Rows | {head} |", "|---" * (len(ERROR_RATES) + 1) + "|"]
        for size in GROUP_SIZES:
            shares = " | ".join(f"{cells[size, rate][key]['share']:.0%}" for rate in ERROR_RATES)
            lines.append(f"| {size} | {shares} |")
        parts.append("\n".join(lines))
    strongest = max(ERROR_RATES)
    head = " | ".join(f"{size} rows" for size in GROUP_SIZES)
    lines = [
        f"The search, for each kind of pattern when it is {strongest:.0%} wrong:",
        "",
        f"| Pattern | {head} |",
        "|---" * (len(GROUP_SIZES) + 1) + "|",
    ]
    for spec in PATTERNS:
        shares = [cells[size, strongest]["search_finds_by_kind"][spec.name] for size in GROUP_SIZES]
        lines.append(f"| {spec.description} | {' | '.join(f'{share:.0%}' for share in shares)} |")
    parts.append("\n".join(lines))
    return "\n\n".join(parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Measure how often real patterns are found.")
    parser.add_argument("--texts", type=int, default=100, help="sets of texts for each size")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--embedder", choices=[TFIDF, *MODELS], default=TFIDF)
    parser.add_argument("--save", action="store_true", help="replace the file in bench/results")
    options = parser.parse_args()
    results = measure(options.texts, options.seed, options.embedder)
    print(tables(results))
    if options.save:
        RESULTS.mkdir(exist_ok=True)
        numbers = json.dumps(results, indent=2) + "\n"
        name = "recovery" if options.embedder == TFIDF else f"recovery-{options.embedder}"
        (RESULTS / f"{name}.json").write_text(numbers, "utf-8", newline="\n")

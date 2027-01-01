"""Tests testing: test_hypothesis, its ledger, and the made-up tickets whose truth is known."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from mcp import Client
from mcp_types import CallToolResult

from offdiagonal.core.hypothesis import Counts, count_held_out, judge
from offdiagonal.core.split import split_rows
from offdiagonal.core.store import Split, Store
from offdiagonal.demo import generate
from offdiagonal.server.app import mcp

pytestmark = pytest.mark.anyio

SaveRun = Callable[[list[Any]], str]
EVERYWHERE = [[0, 0], [4095, 0], [4095, 4095], [0, 4095]]


async def call(tool: str, **arguments: object) -> CallToolResult:
    async with Client(mcp) as client:
        return await client.call_tool(tool, arguments)


async def check(run_id: str, rule: object = None, **arguments: object) -> dict[str, Any]:
    if rule is not None:
        arguments["rule"] = rule
    result = await call(
        "test_hypothesis", **{"run_id": run_id, "statement": "An idea", **arguments}
    )
    assert not result.is_error, result.content
    assert result.structured_content is not None
    return result.structured_content


async def refusal(run_id: str, **arguments: object) -> str:
    result = await call("test_hypothesis", run_id=run_id, statement="An idea", **arguments)
    assert result.is_error
    return str(result.content)


def words(n: int) -> dict[str, object]:
    return {"field": "word_count", "op": "eq", "value": n}


def at_least(n: int) -> dict[str, object]:
    return {"field": "word_count", "op": "gte", "value": n}


def text_has(value: str) -> dict[str, object]:
    return {"field": "text", "op": "contains", "value": value}


@pytest.fixture
def tickets(store: Store) -> str:
    """The demo data with its real split. Only the map is left out, which takes long to make."""
    rows = generate().rows
    run_id = store.create_run("Tickets", "demo.csv", "abc", {}).run_id
    texts = [row.text for row in rows]
    wrong = [row.y_true != row.y_pred for row in rows]
    store.save_split(run_id, Split(0, split_rows(texts, wrong, 0)))
    store.save_rows(
        run_id,
        {
            "text": texts,
            "y_true": [row.y_true for row in rows],
            "y_pred": [row.y_pred for row in rows],
            "meta.is_correct": [not value for value in wrong],
        },
    )
    return store.finish_run(run_id, len(rows), sum(wrong)).run_id


@pytest.fixture
def small(store: Store, save_run: SaveRun) -> str:
    """Rows with 1 to 4 words. Half of the 4 explore rows, and of the 100 others, are wrong."""
    rows = [(n, 0, "a", "ab"[n % 2], n >= 4, n // 60, "c") for n in range(104)]
    run_id = save_run(rows)
    # Held out: 60 rows with one word, 30 with two, 9 with three and 1 with four.
    sizes = [1] * 64 + [2] * 30 + [3] * 9 + [4]
    store.save_rows(run_id, {**store.load_rows(run_id), "text": ["word " * n for n in sizes]})
    return run_id


def test_only_held_out_rows_are_counted() -> None:
    rows = {"y_true": list("aaaaaa"), "y_pred": list("abbaba")}
    matched = np.array([1, 1, 1, 1, 0, 0], dtype=bool)
    confirm = np.array([0, 0, 1, 1, 1, 1], dtype=bool)
    assert count_held_out(matched, confirm, rows) == Counts(n_in=2, err_in=1, n_out=2, err_out=1)


def test_a_result_is_judged_among_all_tests() -> None:
    counts = Counts(n_in=50, err_in=15, n_out=450, err_out=45)
    assert counts.p_value < 0.001
    alone = judge(counts, [0.03], 0)
    assert (alone.verdict, alone.p_adjusted) == ("supported", 0.03)
    assert (alone.difference, alone.coverage) == (pytest.approx(0.2), 0.25)
    assert alone.low < 0.2 < alone.high
    among_two = judge(counts, [0.9, 0.03], 1)
    assert (among_two.verdict, among_two.p_value) == ("not_supported", 0.03)
    assert among_two.p_adjusted == pytest.approx(0.06)


async def test_the_strongest_planted_pattern_is_supported_and_the_decoy_is_not(
    tickets: str,
) -> None:
    groups = {group.name: group.rule for group in generate().truth.groups}
    short = await check(tickets, groups["very_short"], statement="Very short tickets")
    assert short["verdict"] == "supported"
    result = short["result"]
    assert result["matching"]["error_rate"] > 0.3 > 0.2 > result["others"]["error_rate"]
    assert result["interval_low"] > 0
    assert (short["rule"], short["n_tests"]) == (groups["very_short"], 1)

    decoy = await check(tickets, groups["spanish"])
    assert (decoy["verdict"], decoy["n_tests"]) == ("not_supported", 2)
    assert decoy["n_matching"] >= 20
    assert "Not supported" in decoy["summary"]


async def test_repeating_a_rule_does_not_grow_the_ledger(store: Store, tickets: str) -> None:
    rule = {"all": [text_has("invoice"), at_least(12)]}
    first = await check(tickets, rule, statement="First words\u202e for it")
    again = await check(
        tickets, {"all": [at_least(12), text_has("INVOICE"), at_least(12)]}, statement="Other words"
    )
    assert again["test_id"] == first["test_id"]
    assert again["statement"] == first["statement"] == "First words for it"
    assert again["result"] == first["result"]
    assert (first["already_tested"], again["already_tested"]) == (False, True)
    assert again["n_tests"] == len(store.list_tests(tickets)) == 1


async def test_more_tests_raise_the_bar_for_earlier_ones(tickets: str) -> None:
    rule = text_has("invoice")
    before = await check(tickets, rule)
    for n in range(18, 24):
        await check(tickets, at_least(n))
    after = await check(tickets, rule)
    assert (after["already_tested"], after["n_tests"]) == (True, 7)
    assert after["result"]["p_value"] == before["result"]["p_value"]
    assert after["result"]["p_adjusted"] > before["result"]["p_adjusted"]


async def test_too_few_rows_are_explained(small: str) -> None:
    nine = await check(small, words(3))
    assert (nine["verdict"], nine["n_matching"], nine["n_others"]) == ("too_few_rows", 9, 91)
    assert "at least 20" in nine["summary"]
    assert nine["result"]["matching"]["n_rows"] == 9


async def test_the_result_of_a_single_held_out_row_is_not_shown(small: str) -> None:
    one = await check(small, words(4))
    assert (one["verdict"], one["n_matching"], one["result"]) == ("too_few_rows", 1, None)
    assert "wrong" not in one["summary"]
    all_but_one = await check(small, {"field": "word_count", "op": "lte", "value": 3})
    assert (all_but_one["n_others"], all_but_one["result"]) == (1, None)


async def test_nothing_to_compare_is_explained_and_not_counted(store: Store, small: str) -> None:
    assert "No held-out row matches" in await refusal(small, rule=words(9))
    message = await refusal(small, rule=at_least(1))
    assert "NOTHING_TO_COMPARE" in message
    assert "Every held-out row matches" in message
    assert store.list_tests(small) == []


async def test_a_selected_shape_is_tested_on_the_held_out_rows(store: Store, small: str) -> None:
    left = {"kind": "polygon", "points": [[0, 0], [33, 0], [33, 10], [0, 10]]}
    await call("save_selection", run_id=small, region=left)
    selection_id = store.get_selection(small).selection_id
    tested = await check(small, selection_id="latest")
    assert (tested["n_matching"], tested["n_others"]) == (30, 70)
    assert (tested["selection_id"], tested["rule"]) == (selection_id, None)

    await call("save_selection", run_id=small, region=left)  # the same shape is the same idea
    assert (await check(small, selection_id="latest"))["already_tested"]
    await call("save_selection", run_id=small, region={"kind": "cluster", "cluster_id": 0})
    cluster = await check(small, selection_id="latest")
    assert (cluster["n_matching"], cluster["n_tests"]) == (56, 2)

    await call("save_selection", run_id=small, region={"kind": "polygon", "points": EVERYWHERE})
    assert "NOTHING_TO_COMPARE" in await refusal(small, selection_id="latest")
    assert "NOT_FOUND" in await refusal(small, selection_id="sel_1")
    assert len(store.list_tests(small)) == 2


async def test_a_selection_made_with_a_rule_is_the_same_idea_as_the_rule(small: str) -> None:
    await call("select_rows", run_id=small, rule={"all": [words(1), words(1)]})
    tested = await check(small, selection_id="latest")
    assert (tested["rule"], tested["n_matching"]) == (words(1), 60)
    again = await check(small, words(1))
    assert (again["already_tested"], again["n_tests"]) == (True, 1)
    assert again["test_id"] == tested["test_id"]


async def test_mistakes_in_the_input_are_explained(store: Store, tickets: str) -> None:
    assert "INVALID_RULE: give either" in await refusal(tickets)
    assert "INVALID_RULE: give either" in await refusal(
        tickets, rule=words(3), selection_id="latest"
    )
    assert "valid fields" in await refusal(
        tickets, rule={"field": "mood", "op": "eq", "value": "sad"}
    )
    message = await refusal(tickets, rule={"field": "meta.is_correct", "op": "eq", "value": False})
    assert "line up exactly" in message
    assert (await call("test_hypothesis", run_id=tickets, statement="", rule=words(3))).is_error
    assert store.list_tests(tickets) == []

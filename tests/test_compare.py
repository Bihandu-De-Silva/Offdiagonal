"""Two models on the same rows: a planted fix and a planted regression have to be found."""

import json
import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from mcp import Client
from mcp_types import CallToolResult

from offdiagonal import worker
from offdiagonal.core.compare import NO_PAIR, Pairs, Version, compare, pair_rows
from offdiagonal.core.features import field_kinds
from offdiagonal.core.hypothesis import count_held_out
from offdiagonal.core.reading import LoadError
from offdiagonal.core.rules import canonical_json, matching_rows, parse_rule, rule_sha256
from offdiagonal.core.split import inherit_split, split_rows
from offdiagonal.core.store import LedgerTest, Store
from offdiagonal.demo import Demo, generate, queue_demo_run
from offdiagonal.server.app import mcp

Rows = dict[str, list[Any]]
SHORT = {"field": "word_count", "op": "lte", "value": 5}
SPANISH = {"field": "text", "op": "contains", "value": "hola"}


def table(rows: list[tuple[str, str, str, str]]) -> Rows:
    names = ("id", "text", "y_true", "y_pred")
    return {name: list(column) for name, column in zip(names, zip(*rows, strict=True), strict=True)}


def as_rows(demo: Demo) -> Rows:
    rows: Rows = table([(row.id, row.text, row.y_true, row.y_pred) for row in demo.rows])
    rows["meta.channel"] = [row.channel for row in demo.rows]
    rows |= {"cluster": [0] * len(demo.rows), "cluster_name": ["all"] * len(demo.rows)}
    return rows


def ledger_for(rules: list[dict[str, Any]], rows: Rows, confirm: Any) -> list[LedgerTest]:
    tests: list[LedgerTest] = []
    for n, data in enumerate(rules):
        rule = parse_rule(data, field_kinds(rows))
        c = count_held_out(matching_rows(rule, rows), confirm, rows)
        counts = (c.n_in, c.err_in, c.n_out, c.err_out)
        key, sha = canonical_json(rule), rule_sha256(rule)
        tests.append(LedgerTest(f"test_{n}", "run", f"idea {n}", key, sha, *counts, c.p_value, ""))
    return tests


def verdicts(old: Rows, new: Rows, rules: list[dict[str, Any]], seed: int) -> list[str]:
    confirm = split_rows(old["text"], np.array(old["y_true"]) != np.array(old["y_pred"]), seed)
    pairs, notes = pair_rows(new, old)
    assert notes == []
    xy = np.zeros((len(confirm), 2), dtype=np.uint16)
    before = Version(old, xy, ledger_for(rules, old, confirm), ())
    result = compare(Version(new, xy, (), ()), before, pairs, confirm)
    by_rule = {idea.rule_json: str(idea.verdict) for idea in result.ideas}
    return [by_rule[canonical_json(parse_rule(rule, field_kinds(old)))] for rule in rules]


# Finding the same row in both runs


def test_rows_are_paired_by_id_whatever_their_order() -> None:
    old = table([("a", "one", "x", "y"), ("b", "two", "x", "x"), ("c", "three", "x", "y")])
    new = table([("c", "three", "x", "x"), ("a", "one", "x", "y"), ("b", "Two ", "x", "y")])
    pairs, notes = pair_rows(new, old)
    assert pairs.old_row.tolist() == [2, 0, 1]
    assert pairs.was_error.tolist() == [1, 1, 0]
    assert notes == []


def test_row_numbers_that_no_longer_fit_are_not_trusted() -> None:
    old = table([(str(n), f"text {n}", "x", "y" if n == 3 else "x") for n in range(5)])
    new = table([(str(n), f"text {4 - n}", "x", "x") for n in range(5)])
    pairs, _ = pair_rows(new, old)
    assert pairs.old_row.tolist() == [4, 3, 2, 1, 0]
    assert pairs.was_error.tolist() == [0, 1, 0, 0, 0]


def test_copies_of_a_text_are_each_used_once() -> None:
    old = table([("1", "same", "x", "y"), ("2", "same", "x", "x"), ("3", "other", "x", "x")])
    new = table([("7", "same", "x", "x"), ("8", "same", "x", "x"), ("9", "same", "x", "x")])
    pairs, notes = pair_rows(new, old)
    assert pairs.old_row.tolist() == [0, 1, NO_PAIR]
    assert "1 row with another true label, or more copies" in notes[0]
    assert "1 row that only the older run has" in notes[0]


def test_a_row_with_another_true_label_or_text_is_left_out() -> None:
    old = table([(str(n), f"text {n}", "x", "y") for n in range(6)])
    new = table(
        [("0", "text 0", "z", "x"), ("1", "new", "x", "x")]
        + [(str(n), f"text {n}", "x", "x") for n in range(2, 6)]
    )
    pairs, notes = pair_rows(new, old)
    assert pairs.old_row.tolist() == [NO_PAIR, NO_PAIR, 2, 3, 4, 5]
    assert pairs.was_error.tolist() == [NO_PAIR, NO_PAIR, 1, 1, 1, 1]
    assert "1 row that the older run doesn't have" in notes[0]


def test_files_about_other_rows_are_refused() -> None:
    old = table([(str(n), f"text {n}", "x", "y") for n in range(10)])
    new = table([(str(n), f"other {n}", "x", "y") for n in range(10)])
    with pytest.raises(LoadError, match="only 0 of 10") as caught:
        pair_rows(new, old)
    assert caught.value.code == "NOT_COMPARABLE"


def test_the_newer_run_holds_back_the_same_rows() -> None:
    old, new = generate(0), generate(0, newer=True)
    texts = [row.text for row in old.rows]
    confirm = split_rows(texts, [row.y_true != row.y_pred for row in old.rows], 0)
    wrong = [row.y_true != row.y_pred for row in new.rows]
    shuffled: list[int] = np.random.default_rng(0).permutation(len(texts)).tolist()
    inherited = inherit_split(
        [texts[n].upper() for n in shuffled], [wrong[n] for n in shuffled], 0, texts, confirm
    )
    assert inherited.tolist() == confirm[shuffled].tolist()
    # A split of its own would have shown some of the rows that were held back.
    assert split_rows(texts, wrong, 0).tolist() != confirm.tolist()


def test_rows_the_older_run_never_had_are_split_as_usual() -> None:
    old_texts = [f"old {n}" for n in range(10)]
    confirm = np.arange(10) < 5
    new_texts = [f"new {n}" for n in range(10)]
    wrong = [n < 4 for n in range(20)]
    halves = inherit_split([*new_texts, *old_texts], wrong, 0, old_texts, confirm)
    assert halves[10:].tolist() == confirm.tolist()
    assert halves[:10].tolist() == split_rows(new_texts, wrong[:10], 0).tolist()


# What changed


def test_a_planted_fix_and_a_planted_regression_are_found() -> None:
    """In almost every made-up dataset, and hardly ever where nothing was planted."""
    unchanged = [
        {"field": "text", "op": "contains", "value": value}
        for value in ("original message", "[error]", "customer:")
    ]
    found = [
        verdicts(
            as_rows(generate(seed)),
            as_rows(generate(seed, newer=True)),
            [SHORT, SPANISH, *unchanged],
            seed,
        )
        for seed in range(20)
    ]
    assert sum(each[0] == "improved" for each in found) >= 18
    assert sum(each[1] == "worse" for each in found) >= 18
    assert sum(verdict != "no_clear_change" for each in found for verdict in each[2:]) <= 2


def test_a_pattern_that_was_only_bad_luck_does_not_count_as_fixed() -> None:
    """20 useless ideas per dataset, and a newer model that is no better, only different.

    The luckless ones look fixed. The correction counts all 20, so few datasets have any verdict.
    """
    rng = np.random.default_rng(0)
    alarms = 0
    n_datasets = 100
    for seed in range(n_datasets):
        n_rows = 800
        topics = rng.integers(20, size=n_rows)
        base: Rows = {
            "id": [str(n) for n in range(n_rows)],
            "text": [f"topic{topic}x number {n}" for n, topic in enumerate(topics.tolist())],
            "y_true": ["a"] * n_rows,
            "cluster": [0] * n_rows,
            "cluster_name": ["all"] * n_rows,
        }
        old, new = (
            {**base, "y_pred": np.where(rng.random(n_rows) < 0.2, "b", "a").tolist()}
            for _ in range(2)
        )
        rules = [{"field": "text", "op": "contains", "value": f"topic{n}x"} for n in range(20)]
        alarms += bool({"improved", "worse"} & set(verdicts(old, new, rules, seed)))
    assert alarms <= 0.05 * n_datasets


@pytest.mark.parametrize(
    ("rule", "reason"),
    [
        ({"field": "y_pred", "op": "eq", "value": "billing"}, "the model's own answer"),
        ({"field": "confidence", "op": "lt", "value": 0.5}, "the model's own answer"),
        ({"field": "meta.answer", "op": "eq", "value": "billing"}, "the model's own answer"),
        ({"field": "meta.score", "op": "lt", "value": 0.5}, "not the same in both files"),
        ({"field": "meta.only", "op": "eq", "value": "x"}, "only one of the files"),
        ({"field": "meta.channel", "op": "eq", "value": "chat"}, ""),
        ({"field": "y_true", "op": "eq", "value": "billing"}, ""),
    ],
)
def test_a_rule_about_the_older_models_answers_is_not_compared(
    rule: dict[str, Any], reason: str
) -> None:
    """Rows picked by a model's own mistakes look better with any other model."""
    old, new = as_rows(generate(0)), as_rows(generate(0, newer=True))
    rng = np.random.default_rng(0)
    for rows in (old, new):
        rows["confidence"] = rng.random(len(rows["text"])).tolist()
        rows["meta.score"] = rng.random(len(rows["text"])).tolist()
        rows["meta.answer"] = list(rows["y_pred"])
    old["meta.only"] = ["x", "y"] * (len(old["text"]) // 2)
    confirm = split_rows(old["text"], np.array(old["y_true"]) != np.array(old["y_pred"]), 0)
    xy = np.zeros((len(confirm), 2), dtype=np.uint16)
    before = Version(old, xy, ledger_for([rule], old, confirm), ())
    (idea,) = compare(Version(new, xy, (), ()), before, pair_rows(new, old)[0], confirm).ideas
    assert reason in idea.reason
    assert (idea.verdict == "not_comparable") == bool(reason)
    assert (idea.inside is None) == bool(reason)


def test_the_counts_add_up_and_leave_out_rows_without_a_pair() -> None:
    rows = table([(str(n), f"t{n}", "a", "a") for n in range(8)])
    rows |= {"cluster": [0, 0, 0, 0, 1, 1, -1, -1], "cluster_name": [*"xxxxyy", None, None]}
    rows["y_pred"] = [*"abbaabaa"]
    was = [1, 1, 0, 0, 1, NO_PAIR, 0, 1]
    pairs = Pairs(np.arange(8), np.array(was, dtype=np.int8))
    version = Version(rows, np.zeros((8, 2)), (), ())
    result = compare(version, version, pairs, np.arange(8) == 7)
    everything = result.everything
    assert (everything.n_rows, everything.fixed, everything.broken) == (7, 3, 1)
    assert (everything.old_errors, everything.new_errors) == (4, 2)
    assert (result.explore.n_rows, result.explore.fixed) == (6, 2)
    assert [(place.cluster_id, place.outcome.fixed) for place in result.places] == [(0, 1), (1, 1)]


# From the chat


async def call(tool: str, **arguments: object) -> CallToolResult:
    async with Client(mcp) as client:
        return await client.call_tool(tool, arguments)


async def answer(tool: str, **arguments: object) -> dict[str, Any]:
    result = await call(tool, **arguments)
    assert not result.is_error, result.content
    return result.structured_content or {}


@pytest.mark.anyio
async def test_the_chat_learns_what_a_newer_model_fixed_and_broke(store: Store) -> None:
    older = queue_demo_run(store).run_id
    worker.process_run(store, older)
    for name, rule in (("Very short", SHORT), ("Quoted", {**SPANISH, "value": "original message"})):
        tested = await answer("test_hypothesis", run_id=older, statement=name, rule=rule)
        mode = {"run_id": older, "name": name, "severity": "high", "test_id": tested["test_id"]}
        await answer("save_failure_mode", **mode)
    await answer("save_failure_mode", run_id=older, name="A hunch", severity="low")
    shape = {"kind": "polygon", "points": [[0, 0], [2048, 0], [2048, 4095], [0, 4095]]}
    drawn = await answer("save_selection", run_id=older, region=shape)
    await answer(
        "test_hypothesis", run_id=older, statement="Left", selection_id=drawn["selection_id"]
    )

    alone = await call("compare_models", run_id=older)
    assert "NOT_COMPARABLE" in str(alone.content)
    loaded = await answer("load_predictions", path="demo v2", compare_with=older)
    newer = loaded["run_id"]
    assert newer != older
    worker.process_run(store, newer)
    assert newer in str((await call("compare_models", run_id=older)).content)
    assert "compare_models" in (await answer("open_error_map", run_id=newer))["summary"]
    np.testing.assert_array_equal(store.load_split(newer).confirm, store.load_split(older).confirm)

    first = await answer("compare_models", run_id=newer)
    found = {idea["statement"]: idea["verdict"] for idea in first["ideas"]}
    # "Left" may hold the Spanish tickets or not, so only that it could be compared is certain.
    assert found.pop("Left") != "not_comparable"
    assert found == {"Very short": "improved", "Quoted": "no_clear_change"}
    assert first["ideas"][0]["failure_modes"] == ["Very short"]
    assert first["untested_failure_modes"] == ["A hunch"]
    assert "Improved on held-out rows: 'Very short', from " in first["summary"]
    # The regression shows up as a group, before anyone has tested it.
    top = next(group for group in first["groups"] if group["broken"] > 2 * group["fixed"])
    assert re.search(r"hola|gracias|pedido|número|cliente", top["name"])

    await answer("test_hypothesis", run_id=newer, statement="Spanish", rule=SPANISH)
    second = await answer("compare_models", run_id=newer)
    spanish = next(idea for idea in second["ideas"] if idea["statement"] == "Spanish")
    assert (spanish["verdict"], spanish["tested_on"]) == ("worse", "newer run")
    counts = spanish["matching"]
    assert counts["new_errors"] - counts["old_errors"] == counts["broken"] - counts["fixed"] > 0
    assert "Got worse on held-out rows: 'Spanish'" in second["summary"]

    # The map: what the older model got wrong comes along, and the fixed ones are all there.
    points = await answer("get_map_points", run_id=newer)
    pairs = list(zip(points["error"], points["was_error"], strict=True))
    assert pairs.count((0, 1)) == second["explore"]["fixed"]
    assert pairs.count((1, 0)) == second["explore"]["broken"]
    assert (await answer("get_map_points", run_id=older))["was_error"] == []

    store.delete_run(older)
    gone = await call("compare_models", run_id=newer)
    assert "the older run was deleted" in str(gone.content)
    assert (await answer("get_map_points", run_id=newer))["was_error"]  # needs only its own files


@pytest.mark.anyio
async def test_few_matching_rows_are_not_counted_out_loud(
    store: Store, save_run: Callable[[list[Any]], str]
) -> None:
    run_id = save_run([(n, 0, "a", "b" if n % 4 else "a", n % 2 == 1, 0, "c") for n in range(80)])
    with store.connect() as connection:
        config = json.dumps({"seed": 0, "compare_with": run_id})
        connection.execute("UPDATE runs SET config_json = ? WHERE run_id = ?", (config, run_id))
    was = np.zeros(80, dtype=np.int8)
    store.save_arrays(run_id, "pairs", {"old_row": np.arange(80), "was_error": was})
    rule = {"field": "text", "op": "contains", "value": "row 7"}  # 7 and 70 to 79
    narrow = {"field": "text", "op": "contains", "value": "row 71"}
    for each in (rule, narrow):
        await answer("test_hypothesis", run_id=run_id, statement="Few", rule=each)
    ideas = (await answer("compare_models", run_id=run_id))["ideas"]
    assert [idea["verdict"] for idea in ideas] == ["too_few_rows"] * 2
    assert ideas[0]["matching"]["n_rows"] == 6
    assert (ideas[1]["matching"], ideas[1]["others"], ideas[1]["p_adjusted"]) == (None,) * 3


@pytest.mark.anyio
async def test_the_older_run_has_to_be_there(store: Store) -> None:
    waiting = queue_demo_run(store).run_id
    refused = await call("load_predictions", path="demo v2", compare_with=waiting)
    assert "RUN_NOT_READY" in str(refused.content)
    refused = await call("load_predictions", path="demo v2", compare_with="run_0")
    assert "NOT_FOUND" in str(refused.content)
    # It can also go while the newer one waits for its turn.
    run = queue_demo_run(store, newer=True, compare_with=waiting)
    store.delete_run(waiting)
    with pytest.raises(LoadError, match="deleted"):
        worker.process_run(store, run.run_id)
    assert store.get_run(run.run_id).error_code == "NOT_COMPARABLE"

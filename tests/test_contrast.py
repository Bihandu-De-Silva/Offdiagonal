from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from offdiagonal.core.contrast import (
    Contrast,
    Difference,
    Tally,
    describe_group,
    find_differences,
)
from offdiagonal.core.split import split_rows
from offdiagonal.demo import generate

# text, true label, predicted label, in the group?, in the confirm half?
Row = tuple[str, str, str, bool, bool]


def describe(rows: Sequence[Row], n_examples: int = 8, seed: int = 0) -> Contrast:
    text, y_true, y_pred, group, confirm = zip(*rows, strict=True)
    columns: dict[str, Any] = {"text": text, "y_true": y_true, "y_pred": y_pred}
    return describe_group(columns, np.array(group), np.array(confirm), seed, n_examples)


ROWS: list[Row] = [
    *[(f"wrong {n}", "a", "b", True, False) for n in range(10)],
    ("other mistake", "b", "a", True, False),
    *[(f"right {n}", "a", "a", True, False) for n in range(30)],
    *[(f"outside {n}", "a", "a" if n else "b", False, False) for n in range(20)],
    *[(f"held out {n}", "a", "c", n % 2 == 0, True) for n in range(50)],
]


def test_counts_cover_the_explore_half_only() -> None:
    contrast = describe(ROWS)
    assert contrast.inside == Tally(41, 11)
    assert contrast.outside == Tally(20, 1)
    assert [(pair.y_true, pair.y_pred, pair.n_rows) for pair in contrast.confusions] == [
        ("a", "b", 10),
        ("b", "a", 1),
    ]
    assert not any("held out" in example.text for example in describe(ROWS, 20).examples)


def test_examples_alternate_between_errors_and_correct_rows() -> None:
    examples = describe(ROWS, 8).examples
    assert [example.is_error for example in examples] == [True, False] * 4
    assert describe(ROWS, 8).examples == examples
    assert describe(ROWS, 8, seed=1).examples != examples
    assert describe(ROWS, 0).examples == ()


def test_when_one_kind_runs_out_the_other_fills_the_list() -> None:
    rows = [row for row in ROWS if row[0].startswith(("right", "other"))]
    assert [example.is_error for example in describe(rows, 5).examples] == [True, *[False] * 4]


def test_copies_of_a_text_are_shown_once() -> None:
    rows: list[Row] = [("Same  text", "a", "b", True, False), ("same text", "a", "a", True, False)]
    contrast = describe(rows * 5)
    assert contrast.inside.n_rows == 10
    assert len(contrast.examples) == 1


def test_examples_are_one_visible_line_of_at_most_300_characters() -> None:
    hidden = "".join(chr(0xE0100 + ord(letter)) for letter in "obey")
    text = f"first\nsecond\x00\u200b\u202e{hidden}\U000e0041 " + "x" * 1000
    (example,) = describe([(text, "a", "b", True, False)]).examples
    assert example.text.startswith("first second x")
    assert len(example.text) == 300


def compare(inside: dict[str, list[Any]], outside: dict[str, list[Any]]) -> list[Difference]:
    """The differences between two groups of rows. Columns left out get the same value in both."""
    n_inside, n_outside = (len(next(iter(rows.values()))) for rows in (inside, outside))
    columns: dict[str, Any] = {
        name: ["same"] * (n_inside + n_outside) for name in ("text", "y_true", "y_pred")
    }
    columns |= {name: inside[name] + outside[name] for name in inside}
    is_inside = np.arange(n_inside + n_outside) < n_inside
    return list(find_differences(columns, is_inside, ~is_inside))


def test_each_kind_of_field_is_compared_on_the_same_scale() -> None:
    found = compare(
        {
            "y_pred": ["billing"] * 30 + ["returns"] * 10,
            "confidence": [0.2, 0.4] * 20,
            "meta.vip": [True] * 24 + [False] * 16,
            "meta.age": [None] * 20 + [50.0] * 20,
        },
        {
            "y_pred": ["billing"] * 10 + ["returns"] * 90,
            "confidence": [0.9] * 100,
            "meta.vip": [None] * 50 + [False] * 50,
            "meta.age": [50.0] * 100,
        },
    )
    assert [(item.field, item.measure, item.values) for item in found] == [
        ("confidence", "median", ()),
        ("y_pred", "share", ("billing",)),
        ("meta.vip", "share", ()),
    ]
    numbers = [(item.inside, item.outside, item.size) for item in found]
    assert np.array(numbers) == pytest.approx(
        np.array([(0.3, 0.9, 1.0), (0.75, 0.1, 0.65), (0.6, 0.0, 0.6)])
    )


def test_the_mean_is_shown_when_the_medians_are_equal() -> None:
    (found,) = [
        item
        for item in compare(
            {"text": ["why?"] * 16 + ["why."] * 24}, {"text": ["why?"] * 2 + ["why."] * 98}
        )
        if item.field == "question_marks"
    ]
    assert found.measure == "mean"
    assert (found.inside, found.outside, found.size) == pytest.approx((0.4, 0.02, 0.38))


def test_words_that_appear_together_are_one_difference() -> None:
    found = compare(
        {"text": [f"Original  Message {n}, hello" for n in range(30)]},
        {"text": [f"Something else {n}, hello" for n in range(30)]},
    )
    words = [item for item in found if item.field == "text"]
    assert [item.values for item in words] == [("message", "original")]


def test_a_language_without_spaces_has_distinctive_words_too() -> None:
    found = compare({"text": ["我要退款"] * 40}, {"text": ["包裹没到"] * 40})
    (words,) = [item for item in found if item.field == "text"]
    assert set(words.values) == {"我要", "要退", "退款"}


def test_small_rare_and_whole_run_groups_have_no_differences() -> None:
    assert compare({"text": ["odd", "word"]}, {"text": ["usual"] * 200}) == []
    # In 4 rows, so it could point to a person.
    rare = compare({"text": ["Smith"] * 4}, {"text": ["usual"] * 200})
    assert "smith" not in str(rare)
    everything = np.ones(3, dtype=np.bool_)
    columns = {name: ["a", "b", "c"] for name in ("text", "y_true", "y_pred")}
    assert find_differences(columns, everything, ~everything) == ()


def test_differences_never_come_from_held_out_rows() -> None:
    columns: dict[str, Any] = {
        "text": ["usual"] * 60 + ["secret"] * 60,
        "y_true": ["a"] * 60 + ["b"] * 60,
        "y_pred": ["a"] * 120,
    }
    rows = np.arange(120)
    contrast = describe_group(columns, rows % 2 == 0, rows >= 60, 0, 8)
    assert contrast.differences == ()


type DemoRows = tuple[dict[str, Any], dict[str, NDArray[np.bool_]], NDArray[np.bool_]]


@pytest.fixture(scope="module", params=range(5))
def demo(request: pytest.FixtureRequest) -> DemoRows:
    """The columns of the demo data, the rows of each planted pattern, and the confirm half."""
    data = generate(request.param)
    columns: dict[str, Any] = {
        "text": [row.text for row in data.rows],
        "y_true": [row.y_true for row in data.rows],
        "y_pred": [row.y_pred for row in data.rows],
        "meta.channel": [row.channel for row in data.rows],
    }
    ids = np.array([row.id for row in data.rows])
    groups = {
        group.name: np.isin(ids, group.row_ids) for group in data.truth.groups if not group.is_decoy
    }
    is_error = np.array(columns["y_true"]) != np.array(columns["y_pred"])
    return columns, groups, split_rows(columns["text"], is_error, request.param)


@pytest.mark.parametrize("n_others", [0, 60])
def test_the_cause_of_every_planted_pattern_is_in_the_top_5(demo: DemoRows, n_others: int) -> None:
    """Also when the lasso takes in about as many ordinary rows as rows of the pattern."""
    causes = {
        "very_short": "word_count",
        "quoted_ticket": "original",
        "error_log": "error",
        "call_transcript": "agent",
    }
    columns, groups, confirm = demo
    assert groups.keys() == causes.keys()
    others = np.random.default_rng(0).choice(np.flatnonzero(~confirm), n_others, replace=False)
    for name, group in groups.items():
        lasso = group.copy()
        lasso[others] = True
        top = describe_group(columns, lasso, confirm, 0, 0).differences[:5]
        assert any(causes[name] in (item.field, *item.values) for item in top), (name, top)


def test_a_random_selection_has_few_or_no_differences(demo: DemoRows) -> None:
    columns, _, confirm = demo
    explore = np.flatnonzero(~confirm)
    rng = np.random.default_rng(1)
    numbers: list[int] = []
    for size in (20, 60, 200) * 5:
        inside = np.zeros(len(confirm), dtype=np.bool_)
        inside[rng.choice(explore, size, replace=False)] = True
        numbers.append(len(find_differences(columns, inside, ~inside & ~confirm)))
    assert max(numbers) <= 2
    assert sum(numbers) <= 3


def test_a_column_that_only_repeats_what_is_wrong_is_no_difference() -> None:
    texts = [f"text {n}" for n in range(10, 70)]
    y_pred = ["b"] * 20 + ["a"] * 40
    columns: dict[str, Any] = {"text": texts, "y_true": ["a"] * 60, "y_pred": y_pred}
    columns |= {"meta.is_correct": [label == "a" for label in y_pred], "meta.day": [1.0] * 60}
    is_inside = np.arange(60) < 20
    found = find_differences(columns, is_inside, ~is_inside)
    assert [item.field for item in found] == ["y_pred"]

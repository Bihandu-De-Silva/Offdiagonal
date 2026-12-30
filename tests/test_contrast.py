from collections.abc import Sequence
from typing import Any

import numpy as np

from offdiagonal.core.contrast import Contrast, Tally, describe_group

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

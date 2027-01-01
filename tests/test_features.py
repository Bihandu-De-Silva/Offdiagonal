from collections.abc import Sequence

import numpy as np
import pytest

from offdiagonal.core.features import DERIVED, field_kinds, find_links, numeric_values


def value(field: str, text: str) -> float:
    return float(numeric_values({"text": [text]}, field)[0])


@pytest.mark.parametrize(
    ("field", "text", "expected"),
    [
        ("char_count", "héllo", 5),
        ("word_count", "  three  small\nwords ", 3),
        ("digit_ratio", "ab12", 0.5),
        ("upper_ratio", "ABcd 1234", 0.5),
        ("upper_ratio", "1234", 0),
        ("non_ascii_ratio", "né", 0.5),
        ("question_marks", "¿what? 什么？", 2),
        ("exclamation_marks", "no!! 不！", 3),
        ("has_url", "see HTTPS://example.com", 1),
        ("has_url", "see www.example.com", 1),
        ("has_url", "see the http page", 0),
        ("has_email", "mail jo.b@some-shop.co.uk now", 1),
        ("has_email", "meet @noon. or a@b", 0),
        ("line_count", "one\r\ntwo\n\nfour\n", 4),
    ],
)
def test_derived_features(field: str, text: str, expected: float) -> None:
    assert value(field, text) == pytest.approx(expected)


@pytest.mark.parametrize("field", DERIVED)
def test_every_feature_handles_an_empty_and_a_very_long_text(field: str) -> None:
    assert np.isfinite(value(field, ""))
    for unit in ("a", "@", "a@", " ", "\n"):
        assert np.isfinite(value(field, unit * 20_000))


def test_fields_get_their_kind_from_the_data() -> None:
    columns: dict[str, Sequence[object]] = {
        "id": ["1", "2"],
        "text": ["a", "b"],
        "y_true": ["a", "b"],
        "y_pred": ["a", "b"],
        "confidence": [None, 0.5],
        "cluster": [0, -1],
        "meta.vip": [None, True],
        "meta.age": [None, 30.0],
        "meta.y_true": ["x", None],
        "meta.empty": [None, None],
    }
    kinds = field_kinds(columns)
    assert kinds.keys() - DERIVED.keys() == columns.keys() - {"id", "cluster"}
    assert [kinds[f"meta.{name}"] for name in ("vip", "age", "y_true", "empty")] == [
        "yes_no",
        "number",
        "category",
        "category",
    ]
    assert numeric_values(columns, "meta.vip").tolist() == pytest.approx([np.nan, 1], nan_ok=True)


LABELS = ["billing", "returns", "shipping"]
Y_TRUE = [LABELS[row % 3] for row in range(120)]
Y_PRED = [LABELS[(row + (row % 8 == 0)) % 3] for row in range(120)]
WRONG = [true != pred for true, pred in zip(Y_TRUE, Y_PRED, strict=True)]


def link(values: Sequence[object], name: str = "meta.x") -> str | None:
    rows: dict[str, Sequence[object]] = {"y_true": Y_TRUE, "y_pred": Y_PRED, name: values}
    return find_links(rows).get(name)


@pytest.mark.parametrize(
    "values",
    [
        [not wrong for wrong in WRONG],
        [float(wrong) for wrong in WRONG],
        ["ok" if not wrong else None for wrong in WRONG],
        [f"{true}>{pred}" if true != pred else "" for true, pred in zip(Y_TRUE, Y_PRED)],  # noqa: B905
        [wrong * 100 + row / 1000 for row, wrong in enumerate(WRONG)],  # a loss
        [wrong * 100 + row / 1000 if row % 9 else None for row, wrong in enumerate(WRONG)],
    ],
)
def test_a_column_that_gives_away_the_errors_is_found(values: list[object]) -> None:
    assert link(values) == "errors"
    if not isinstance(values[1], str | bool):
        assert link(values, "confidence") == "errors"


def test_a_second_copy_of_a_label_is_found() -> None:
    assert link([label.upper() for label in Y_TRUE]) == "y_true"
    assert link([float(LABELS.index(label)) for label in Y_PRED]) == "y_pred"
    # A coarser label too: "money" next to a prediction of "shipping" is always an error.
    assert link(["money" if label != "shipping" else "parcels" for label in Y_TRUE]) == "y_true"


@pytest.mark.parametrize(
    "values",
    [
        ["chat" if row % 5 else "email" for row in range(120)],
        [f"T-{row}" for row in range(120)],
        [float(row) for row in range(120)],
        ["same"] * 120,
        [None] * 120,
        [not wrong if row != 1 else wrong for row, wrong in enumerate(WRONG)],  # not exactly
    ],
)
def test_an_ordinary_column_is_left_alone(values: list[object]) -> None:
    assert link(values) is None


def test_a_few_errors_are_not_enough_to_judge_a_column() -> None:
    y_true, y_pred = ["a"] * 100, ["b"] * 4 + ["a"] * 96
    rows = {"y_true": y_true, "y_pred": y_pred, "meta.x": y_pred}
    assert find_links(rows) == {}

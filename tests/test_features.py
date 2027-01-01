from collections.abc import Sequence

import numpy as np
import pytest

from offdiagonal.core.features import DERIVED, field_kinds, numeric_values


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

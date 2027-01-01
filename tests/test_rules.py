import ast
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import TypeAdapter

import offdiagonal
from offdiagonal.core.features import Kind, Link, field_kinds
from offdiagonal.core.rules import (
    InvalidRuleError,
    RuleInput,
    canonical_json,
    matching_rows,
    parse_rule,
    rule_sha256,
)

COLUMNS: dict[str, list[Any]] = {
    "text": [
        "Refund for invoice 7",
        "Original\n  message: hello there",
        "Where is my parcel? It is late, very late",
        "STRASSE www.example.com",
    ],
    "y_true": ["billing", "billing", "shipping", "1"],
    "y_pred": ["billing", "returns", "shipping", "1"],
    "confidence": [0.9, None, 0.5, 0.2],
    "meta.channel": ["Chat", "email", None, "web  form"],
    "meta.vip": [True, False, None, True],
    "meta.age": [30.0, None, 41.0, 30.0],
}
KINDS = field_kinds(COLUMNS)

SHORT = {"field": "word_count", "op": "lte", "value": 5}
INVOICE = {"field": "text", "op": "contains", "value": "invoice"}
CHAT = {"field": "meta.channel", "op": "eq", "value": "chat"}


def matches(rule: object) -> list[int]:
    return np.flatnonzero(matching_rows(parse_rule(rule, KINDS), COLUMNS)).tolist()


def one(field: str, op: str, value: object) -> list[int]:
    return matches({"field": field, "op": op, "value": value})


def refusal(rule: object) -> str:
    with pytest.raises(InvalidRuleError) as error:
        parse_rule(rule, KINDS)
    return str(error.value)


def sha256(rule: object) -> str:
    return rule_sha256(parse_rule(rule, KINDS))


# What rules match


@pytest.mark.parametrize(
    ("field", "op", "value", "expected"),
    [
        ("meta.age", "eq", 30, [0, 3]),
        ("meta.age", "ne", 30, [2]),
        ("confidence", "lt", 0.5, [3]),
        ("confidence", "lte", 0.5, [2, 3]),
        ("confidence", "gt", 0.5, [0]),
        ("confidence", "gte", 0.5, [0, 2]),
        ("word_count", "lte", 4, [0, 1, 3]),
        ("y_true", "eq", "Billing", [0, 1]),
        ("y_true", "ne", "billing", [2, 3]),
        ("y_pred", "in", ["returns", "1"], [1, 3]),
        ("meta.channel", "eq", "web form", [3]),
        ("meta.channel", "ne", "chat", [1, 3]),
        ("text", "contains", "INVOICE", [0]),
        ("text", "contains", "original message", [1]),  # as the agent sees it, on one line
        ("text", "contains", "straße", [3]),
        ("text", "contains", ".*", []),  # not a pattern
        ("text", "contains", "is ", [2]),  # a space at the end counts
        ("text", "not_contains", "late", [0, 1, 3]),
        ("meta.vip", "eq", True, [0, 3]),
        ("meta.vip", "eq", False, [1]),
        ("has_url", "eq", True, [3]),
    ],
)
def test_each_operator(field: str, op: str, value: object, expected: list[int]) -> None:
    assert one(field, op, value) == expected


def test_groups_combine_conditions() -> None:
    assert matches({"all": [SHORT, {"any": [INVOICE, CHAT]}]}) == [0]
    late = {"field": "text", "op": "contains", "value": "late"}
    assert matches({"any": [late, {"all": [SHORT, INVOICE]}]}) == [0, 2]


@pytest.mark.parametrize("field", ["confidence", "meta.age", "meta.channel", "meta.vip"])
def test_a_missing_value_never_matches(field: str) -> None:
    missing = {row for row, value in enumerate(COLUMNS[field]) if value is None}
    values: dict[str, list[object]] = {
        "number": [0, 0.5, 30, -1e300],
        "category": ["chat", "none", "nan", "null"],
        "yes_no": [True, False],
    }
    operators = {
        "number": ["eq", "ne", "lt", "lte", "gt", "gte"],
        "category": ["eq", "ne"],
        "yes_no": ["eq"],
    }
    kind = KINDS[field]
    assert missing
    for value in values[kind]:
        for op in operators[kind]:
            assert not missing & set(one(field, op, value))
    if kind == "category":
        assert not missing & set(one(field, "in", ["none", "chat"]))


def test_a_column_without_any_values_matches_nothing() -> None:
    columns: dict[str, list[Any]] = {**COLUMNS, "meta.empty": [None] * 4}
    rule = {"field": "meta.empty", "op": "ne", "value": "x"}
    assert not matching_rows(parse_rule(rule, field_kinds(columns)), columns).any()


# One idea, one hash


def test_the_same_rule_written_differently_has_the_same_hash() -> None:
    rule = {"all": [SHORT, {"any": [INVOICE, CHAT]}]}
    same = {
        "all": [
            {"any": [{**CHAT, "value": " CHAT "}, {**INVOICE, "value": "Invoice"}]},
            {"value": 5.0, "op": "lte", "field": "word_count"},
        ]
    }
    assert sha256(rule) == sha256(same)
    assert len(sha256(rule)) == 64


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (SHORT, {"all": [SHORT]}),
        (SHORT, {"any": [SHORT, {"all": [SHORT, SHORT]}]}),
        ({"all": [SHORT, {"all": [INVOICE, CHAT]}]}, {"all": [CHAT, INVOICE, SHORT]}),
        (CHAT, {**CHAT, "op": "in", "value": ["chat", "Chat"]}),
        (
            {"field": "y_true", "op": "in", "value": ["a", "b"]},
            {"field": "y_true", "op": "in", "value": ["B", "a", "A"]},
        ),
    ],
)
def test_needless_wrapping_and_repeats_do_not_make_a_new_test(
    first: object, second: object
) -> None:
    assert sha256(first) == sha256(second)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (SHORT, {**SHORT, "value": 6}),
        (SHORT, {**SHORT, "op": "lt"}),
        ({"all": [SHORT, INVOICE]}, {"any": [SHORT, INVOICE]}),
        ({"all": [SHORT, {"any": [INVOICE, CHAT]}]}, {"any": [SHORT, {"all": [INVOICE, CHAT]}]}),
        (INVOICE, {**INVOICE, "value": "invoice "}),
    ],
)
def test_different_rules_have_different_hashes(first: object, second: object) -> None:
    assert sha256(first) != sha256(second)


conditions = st.one_of(
    st.fixed_dictionaries(
        {
            "field": st.sampled_from(["word_count", "confidence", "meta.age"]),
            "op": st.sampled_from(["eq", "ne", "lt", "lte", "gt", "gte"]),
            "value": st.sampled_from([0, 0.2, 0.5, 3, 4, 5.0, 30, 41]),
        }
    ),
    st.fixed_dictionaries(
        {
            "field": st.sampled_from(["y_true", "meta.channel"]),
            "op": st.sampled_from(["eq", "ne"]),
            "value": st.sampled_from(["billing", "Chat", "WEB FORM", "1"]),
        }
    ),
    st.fixed_dictionaries(
        {
            "field": st.just("text"),
            "op": st.sampled_from(["contains", "not_contains"]),
            "value": st.sampled_from(["a", "Refund", "original message", " is "]),
        }
    ),
)


def groups(members: st.SearchStrategy[Any]) -> st.SearchStrategy[Any]:
    lists = st.lists(members, min_size=1, max_size=3)
    return st.one_of(st.fixed_dictionaries({"all": lists}), st.fixed_dictionaries({"any": lists}))


small_groups = groups(conditions)
rules = st.one_of(conditions, small_groups, groups(st.one_of(conditions, small_groups)))


def reverse(rule: Any) -> Any:
    for name in ("all", "any"):
        if name in rule:
            return {name: [reverse(member) for member in reversed(rule[name])]}
    return dict(reversed(rule.items()))


@given(rules)
def test_order_never_changes_the_hash_and_the_canonical_form_means_the_same(rule: Any) -> None:
    assert sha256(rule) == sha256(reverse(rule))
    canonical = json.loads(canonical_json(parse_rule(rule, KINDS)))
    assert matches(canonical) == matches(rule)
    assert sha256(canonical) == sha256(rule)


# What is refused


def test_a_rule_with_both_labels_is_refused_and_explained() -> None:
    rule = {
        "any": [
            SHORT,
            {
                "all": [
                    {"field": "y_true", "op": "eq", "value": "billing"},
                    {"field": "y_pred", "op": "eq", "value": "returns"},
                ]
            },
        ]
    }
    message = refusal(rule)
    assert "y_true" in message
    assert "y_pred" in message
    assert "errors" in message


def test_an_unknown_field_gets_the_valid_ones() -> None:
    message = refusal({"field": "word_cout", "op": "lte", "value": 5})
    assert "'word_count'" in message
    for field in KINDS:
        assert field in message
    for op in ("lte", "contains", "in", "not_contains"):
        assert op in message
    for hidden in ("id", "cluster", "is_error"):
        assert "Unknown field" in refusal({"field": hidden, "op": "eq", "value": "1"})


def test_the_list_of_fields_stays_short_for_a_wide_file() -> None:
    kinds: dict[str, Kind] = dict(KINDS)
    for n in range(200):
        kinds[f"meta.{'x' * 60}{n}"] = "number"
    with pytest.raises(InvalidRuleError) as error:
        parse_rule({"field": "nope", "op": "eq", "value": 1}, kinds)
    assert len(str(error.value)) < 6_000


@pytest.mark.parametrize(
    ("field", "op", "value"),
    [
        ("word_count", "contains", 5),
        ("word_count", "lte", "5"),
        ("word_count", "lte", True),
        ("word_count", "lte", float("nan")),
        ("word_count", "lte", float("inf")),
        ("word_count", "lte", 10**400),
        ("word_count", "lte", [5]),
        ("text", "eq", "a"),
        ("text", "contains", 5),
        ("text", "contains", ""),
        ("text", "contains", "  "),
        ("text", "contains", "x" * 201),
        ("y_true", "lt", "a"),
        ("y_true", "eq", 1),
        ("y_true", "eq", ["a"]),
        ("y_true", "in", "a"),
        ("y_true", "in", []),
        ("y_true", "in", ["a", 1]),
        ("y_true", "in", ["a"] * 51),
        ("y_true", "in", ["x" * 201]),
        ("meta.vip", "ne", True),
        ("meta.vip", "eq", 1),
        ("meta.vip", "eq", "true"),
        ("has_url", "eq", None),
    ],
)
def test_an_operator_or_value_that_does_not_fit_the_field_is_refused(
    field: str, op: str, value: object
) -> None:
    message = refusal({"field": field, "op": op, "value": value})
    assert len(message) < 3_000


def nested(depth: int) -> Any:
    rule: Any = SHORT
    for _ in range(depth - 1):
        rule = {"all": [rule]}
    return rule


def test_limits() -> None:
    parse_rule(nested(3), KINDS)
    assert "3" in refusal(nested(4))
    assert "3" in refusal(nested(100_000))
    parse_rule({"any": [SHORT] * 12}, KINDS)
    assert "12" in refusal({"any": [SHORT] * 13})
    assert "12" in refusal({"any": [{"all": [SHORT] * 7}] * 2})
    parse_rule({"field": "text", "op": "contains", "value": "x" * 200}, KINDS)
    parse_rule({"field": "y_true", "op": "in", "value": ["x"] * 50}, KINDS)


@pytest.mark.parametrize(
    "rule",
    [
        None,
        "word_count <= 5",
        "__import__('os').system('true')",
        5,
        [],
        [SHORT],
        {},
        {"all": []},
        {"all": SHORT},
        {"all": [SHORT], "any": [SHORT]},
        {"all": [SHORT, None]},
        {"not": [SHORT]},
        {**SHORT, "all": [SHORT]},
        {**SHORT, "extra": 1},
        {"field": "word_count", "op": "lte"},
        {"field": ["word_count"], "op": "lte", "value": 5},
        {"field": "word_count", "op": "__lt__", "value": 5},
        {"field": "word_count", "op": ["lte"], "value": 5},
        {"field": "__class__", "op": "eq", "value": "x"},
        {1: 2},
    ],
)
def test_anything_else_is_refused_with_the_right_shape_in_the_message(rule: object) -> None:
    message = refusal(rule)
    assert "word_count" in message  # the valid fields, or an example
    assert len(message) < 3_000


json_values = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats() | st.text(max_size=20),
    lambda inner: (
        st.lists(inner, max_size=3)
        | st.dictionaries(
            st.sampled_from(["all", "any", "field", "op", "value"]) | st.text(max_size=5),
            inner,
            max_size=3,
        )
    ),
    max_leaves=10,
)


@given(json_values)
def test_no_input_gets_past_the_checks_in_another_way(rule: object) -> None:
    try:
        parsed = parse_rule(rule, KINDS)
    except InvalidRuleError:
        return
    assert matching_rows(parsed, COLUMNS).dtype == np.bool_


def test_a_tool_shows_the_shape_of_a_rule_but_passes_on_what_was_sent() -> None:
    adapter: TypeAdapter[Any] = TypeAdapter(RuleInput)
    schema = adapter.json_schema()
    assert "word_count" not in str(schema)  # it can't know the fields of a run
    assert schema["$defs"]["Condition"]["required"] == ["field", "op", "value"]
    assert adapter.validate_python({"field": 1}) == {"field": 1}


def test_the_module_has_no_way_to_run_code() -> None:
    source = (Path(offdiagonal.__file__).parent / "core" / "rules.py").read_text("utf-8")
    tree = ast.parse(source)
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    names |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert not names & {
        "eval",
        "exec",
        "compile",
        "__import__",
        "getattr",
        "query",
        "import_module",
    }
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert not imported & {"re", "sqlite3", "subprocess", "pickle", "importlib", "os"}


def test_a_field_that_gives_away_the_errors_is_refused() -> None:
    links: dict[str, Link] = {"meta.vip": "errors", "meta.channel": "y_true"}
    vip = {"field": "meta.vip", "op": "eq", "value": False}
    for rule in (vip, {"any": [SHORT, {"all": [INVOICE, vip]}]}):
        with pytest.raises(InvalidRuleError, match="line up exactly"):
            parse_rule(rule, KINDS, links)

    label = {"field": "y_true", "op": "eq", "value": "billing"}
    predicted = {"field": "y_pred", "op": "eq", "value": "billing"}
    with pytest.raises(InvalidRuleError, match="both meta.channel and y_pred"):
        parse_rule({"all": [CHAT, predicted]}, KINDS, links)
    parse_rule({"all": [CHAT, label]}, KINDS, links)
    parse_rule(CHAT, KINDS, links)

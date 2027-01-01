"""The rule language: how the agent states an idea that can be tested (spec section 7).

A rule is a small piece of JSON with a fixed list of operators. It is compared with the rows and
never run, so no rule can do anything except pick rows.

parse_rule() is the only way in. The other functions expect a rule that it has checked.
"""

import difflib
import hashlib
import json
import math
from collections.abc import Callable, Mapping
from functools import cache
from typing import Annotated, Any, Literal, cast

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, PlainValidator, ValidationError

from offdiagonal.core.features import Kind, Link, Rows, numeric_values
from offdiagonal.core.text import clean, fold

MAX_DEPTH = 3  # the condition itself is the last level
MAX_CONDITIONS = 12
MAX_VALUE = 200  # characters
MAX_IN_LIST = 50
FIELDS_IN_MESSAGE = 50
MAX_NAME_IN_MESSAGE = 80
WHOLE_NUMBERS_BELOW = 1e15  # a float holds these exactly

type Op = Literal["eq", "ne", "lt", "lte", "gt", "gte", "in", "contains", "not_contains"]
type Mask = NDArray[np.bool_]
type ShortText = Annotated[str, Field(max_length=MAX_VALUE)]

OPERATORS: dict[Kind, tuple[Op, ...]] = {
    "number": ("eq", "ne", "lt", "lte", "gt", "gte"),
    "category": ("eq", "ne", "in"),
    "text": ("contains", "not_contains"),
    "yes_no": ("eq",),
}
VALUES: dict[Kind, str] = {
    "number": "a number",
    "category": "a text in quotes, or a list of them for the operator in",
    "text": "a text in quotes",
    "yes_no": "true or false",
}
COMPARE: dict[Op, Callable[[NDArray[np.float64], float], Mask]] = {
    "eq": lambda values, value: values == value,
    "ne": lambda values, value: values != value,
    "lt": lambda values, value: values < value,
    "lte": lambda values, value: values <= value,
    "gt": lambda values, value: values > value,
    "gte": lambda values, value: values >= value,
}
SHAPE = (
    'A rule is one condition, such as {"field": "word_count", "op": "lte", "value": 5}, or a '
    'group of rules, {"all": [...]} or {"any": [...]}.'
)


class InvalidRuleError(ValueError):
    """The message is for the agent, and says how to write the rule instead."""


class _Strict(BaseModel):
    # Strict: "5" is not a number and 1 is not yes, so a mistake is reported, not guessed at.
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Condition(_Strict):
    field: str
    op: Op
    value: (
        bool
        | int
        | float
        | ShortText
        | Annotated[list[ShortText], Field(min_length=1, max_length=MAX_IN_LIST)]
    )


# The two levels of groups are written out instead of letting a group hold itself. A deeper rule
# then has no type at all, and the JSON schema for the agent needs no recursion.
class InnerAll(_Strict):
    all: Annotated[list[Condition], Field(min_length=1, max_length=MAX_CONDITIONS)]


class InnerAny(_Strict):
    any: Annotated[list[Condition], Field(min_length=1, max_length=MAX_CONDITIONS)]


type Member = Condition | InnerAll | InnerAny


class All(_Strict):
    all: Annotated[list[Member], Field(min_length=1, max_length=MAX_CONDITIONS)]


class Any_(_Strict):
    any: Annotated[list[Member], Field(min_length=1, max_length=MAX_CONDITIONS)]


type Rule = Condition | All | Any_

# For a tool's parameter: the agent sees the shape of a rule, but the tool gets what was sent, as
# it is. parse_rule() can then explain a mistake better than the SDK would.
RuleInput = Annotated[Any, PlainValidator(lambda value: value, json_schema_input_type=Rule)]


def parse_rule(
    data: object, kinds: Mapping[str, Kind], links: Mapping[str, Link] | None = None
) -> Rule:
    """Check a rule from the agent. `kinds` holds the run's fields, from field_kinds().

    `links` holds the fields that give away the errors, from find_links().
    """
    links = links or {}
    rule = _build(data, kinds, depth=1)
    conditions = _conditions(rule)
    if len(conditions) > MAX_CONDITIONS:
        raise _too_many()
    fields = fields_used(rule)
    if telling := sorted(field for field in fields if links.get(field) == "errors"):
        raise InvalidRuleError(
            f"A rule can't use {telling[0]!r}, because its values line up exactly with right and "
            "wrong predictions. It says which rows are errors, not why. Use another field."
        )
    # A second copy of a label, such as its name or number, counts as that label.
    true_side = sorted(field for field in fields if links.get(field, field) == "y_true")
    pred_side = sorted(field for field in fields if links.get(field, field) == "y_pred")
    if true_side and pred_side:
        copies = [field for field in (true_side[0], pred_side[0]) if field in links]
        reason = f" {' and '.join(map(repr, copies))} follows from a label." if copies else ""
        raise InvalidRuleError(
            f"A rule can't use both {true_side[0]} and {pred_side[0]}.{reason} Together they can "
            "pick out exactly the errors, and such a rule would always seem to be right. Use one "
            "of the two."
        )
    return rule


def _build(data: object, kinds: Mapping[str, Kind], depth: int) -> Rule:
    if not isinstance(data, dict):
        raise InvalidRuleError(f"A rule must be a JSON object. {SHAPE}")
    content = cast(dict[object, object], data)
    if content.keys() not in ({"all"}, {"any"}):
        return _build_condition(content, kinds)

    if depth == MAX_DEPTH:
        raise InvalidRuleError(
            f"The rule is nested too deeply. It can have {MAX_DEPTH} levels, and a condition is "
            "the last one: a group, groups inside it, and conditions inside those."
        )
    ((name, members),) = content.items()
    if not isinstance(members, list) or not members:
        raise InvalidRuleError(f"'{name}' needs a list with at least one rule. {SHAPE}")
    members = cast(list[object], members)
    if len(members) > MAX_CONDITIONS:
        raise _too_many()
    built = [_build(member, kinds, depth + 1) for member in members]
    if depth == 1:
        group = All if name == "all" else Any_
    else:
        group = InnerAll if name == "all" else InnerAny
    return cast(Rule, group.model_validate({name: built}))


def _build_condition(data: dict[object, object], kinds: Mapping[str, Kind]) -> Condition:
    try:
        condition = Condition.model_validate(data)
    except ValidationError as error:
        problem = error.errors(include_url=False, include_input=False)[0]
        place = clean(str(problem["loc"][0]) if problem["loc"] else "rule", MAX_NAME_IN_MESSAGE)
        raise InvalidRuleError(
            f"{place}: {problem['msg']}. {SHAPE} {_describe_fields(kinds)}"
        ) from None

    if condition.field not in kinds:
        close = difflib.get_close_matches(condition.field[:MAX_VALUE], kinds, n=1)
        hint = f" Did you mean {close[0]!r}?" if close else ""
        name = clean(condition.field, MAX_NAME_IN_MESSAGE)
        raise InvalidRuleError(f"Unknown field {name!r}.{hint} {_describe_fields(kinds)}")
    kind = kinds[condition.field]
    if condition.op not in OPERATORS[kind] or not _fits(condition, kind):
        limits = "" if kind in ("number", "yes_no") else f" of 1 to {MAX_VALUE} characters"
        raise InvalidRuleError(
            f"{condition.field!r} is a {kind.replace('_', '/')} field. It takes one of the "
            f"operators {', '.join(OPERATORS[kind])}, and its value must be {VALUES[kind]}{limits}."
        )
    return condition


def _fits(condition: Condition, kind: Kind) -> bool:
    """Whether the value is of the right type for the field and the operator."""
    value = condition.value
    if kind == "yes_no":
        return isinstance(value, bool)
    if kind == "number":
        if isinstance(value, bool) or not isinstance(value, int | float):
            return False
        try:
            return math.isfinite(float(value))
        except OverflowError:
            return False
    if (condition.op == "in") != isinstance(value, list):
        return False
    texts = value if isinstance(value, list) else [value]
    # Evening out can make a text longer, and the canonical form has to stay a valid rule.
    return all(
        isinstance(text, str) and fold(text).strip() and len(fold(text)) <= MAX_VALUE
        for text in texts
    )


def _too_many() -> InvalidRuleError:
    return InvalidRuleError(
        f"The rule has too many conditions. It can have {MAX_CONDITIONS}. To compare a field with "
        "several values, use the operator in."
    )


def _describe_fields(kinds: Mapping[str, Kind]) -> str:
    """The valid fields with their operators, as far as they fit in a message."""
    parts: list[str] = []
    shown = list(kinds)[:FIELDS_IN_MESSAGE]
    for kind, operators in OPERATORS.items():
        if names := [repr(name) for name in shown if kinds[name] == kind]:
            label = kind.replace("_", "/")
            parts.append(f"{label} ({', '.join(operators)}): {', '.join(names)}")
    more = f" There are {len(kinds) - len(shown)} more." if len(kinds) > len(shown) else ""
    return f"The valid fields and their operators are: {'; '.join(parts)}.{more}"


def fields_used(rule: Rule) -> set[str]:
    return {condition.field for condition in _conditions(rule)}


def _conditions(rule: Rule | Member) -> list[Condition]:
    if isinstance(rule, Condition):
        return [rule]
    return [condition for member in _members(rule)[1] for condition in _conditions(member)]


def _members(group: All | Any_ | InnerAll | InnerAny) -> tuple[Literal["all", "any"], list[Any]]:
    if isinstance(group, All | InnerAll):
        return "all", list(group.all)
    return "any", list(group.any)


def matching_rows(rule: Rule, rows: Rows) -> Mask:
    """Return True for each row that the rule matches, in both halves of the run.

    Whoever calls this must keep only one half: the explore half for anything that is shown, the
    confirm half for a test. `rows` holds all columns of the run.
    """

    @cache  # several conditions often use the same field
    def numbers(field: str) -> NDArray[np.float64]:
        return numeric_values(rows, field)

    @cache
    def texts(field: str) -> list[str | None]:
        return [None if value is None else _comparable(field, value) for value in rows[field]]

    def match(rule: Rule | Member) -> Mask:
        if not isinstance(rule, Condition):
            name, members = _members(rule)
            combine = np.logical_and if name == "all" else np.logical_or
            return combine.reduce([match(member) for member in members])

        field, op, value = rule.field, rule.op, rule.value
        if isinstance(value, int | float):  # a yes/no counts as 1 or 0
            values = numbers(field)
            # A missing value is NaN, which is unequal to everything and so would match "ne".
            return COMPARE[op](values, float(value)) & ~np.isnan(values)
        wanted = {
            _comparable(field, text) for text in ([value] if isinstance(value, str) else value)
        }
        (first, *_) = wanted
        test: dict[Op, Callable[[str], bool]] = {
            "eq": lambda text: text == first,
            "ne": lambda text: text != first,
            "in": lambda text: text in wanted,
            "contains": lambda text: first in text,
            "not_contains": lambda text: first not in text,
        }
        matches = test[op]
        return np.array([text is not None and matches(text) for text in texts(field)], np.bool_)

    return match(rule)


def _comparable(field: str, text: str) -> str:
    # In the text itself a space at the end can matter: "is " is not found in "this.".
    return fold(text) if field == "text" else fold(text).strip()


def canonical_json(rule: Rule) -> str:
    """The rule in one fixed spelling. Rules that differ only in how they are written share it.

    Order, capitals, 5 or 5.0, repeated conditions and needless groups make no difference. This is
    a valid rule itself, and matches the same rows.
    """
    return _dump(_simplify(rule))


def rule_sha256(rule: Rule) -> str:
    """Identifies the idea behind a rule, so that asking twice is not a new test."""
    return hashlib.sha256(canonical_json(rule).encode("ascii")).hexdigest()


def _dump(rule: dict[str, Any]) -> str:
    return json.dumps(rule, sort_keys=True, separators=(",", ":"))


def _simplify(rule: Rule | Member) -> dict[str, Any]:
    if isinstance(rule, Condition):
        return _simplify_condition(rule)
    name, members = _members(rule)
    unique: dict[str, dict[str, Any]] = {}
    for member in map(_simplify, members):
        # "a and (b and c)" is the same as "a and b and c".
        for part in member.get(name, [member]):
            unique[_dump(part)] = part
    if len(unique) == 1:
        return next(iter(unique.values()))
    return {name: [unique[key] for key in sorted(unique)]}


def _simplify_condition(rule: Condition) -> dict[str, Any]:
    op, value = rule.op, rule.value
    if isinstance(value, list):
        value = sorted({_comparable(rule.field, text) for text in value})
        if len(value) == 1:
            op, value = "eq", value[0]
    elif isinstance(value, str):
        value = _comparable(rule.field, value)
    elif not isinstance(value, bool):
        value = float(value)
        if value.is_integer() and abs(value) < WHOLE_NUMBERS_BELOW:
            value = int(value)
    return {"field": rule.field, "op": op, "value": value}

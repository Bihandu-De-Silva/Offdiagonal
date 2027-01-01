"""Compares two models on the same rows: did the newer one fix a pattern, or move it?

The newer run takes over the split of the older one (see inherit_split). So the held-out rows of
both runs are the same, and nobody has seen them in either.

Whether an idea improved is judged with all ideas in one correction: everything that was tested on
either run. That also makes up for a trap. A pattern that was found to be bad on these rows was
partly unlucky, and would look better with any other model. Counting only the ones that were saved
would hide how many were tried.
"""

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from offdiagonal.core import stats
from offdiagonal.core.features import Rows, field_kinds, find_links
from offdiagonal.core.reading import LoadError, count
from offdiagonal.core.rules import fields_used, matching_rows, parse_rule
from offdiagonal.core.selection import rows_in_region
from offdiagonal.core.split import item_keys, normalise
from offdiagonal.core.store import FailureMode, LedgerTest, Run, Store
from offdiagonal.core.summary import MAX_CLUSTER_NAME
from offdiagonal.core.text import clean

PAIRS = "pairs"  # the file in the newer run's folder
NO_PAIR = -1
MIN_SHARE = 0.5  # of the rows of either run. With less, the two files are about something else


@dataclass(frozen=True)
class Pairs:
    """One value per row of the newer run."""

    old_row: NDArray[np.int64]  # its place in the older run, or NO_PAIR
    was_error: NDArray[np.int8]  # 1 if the older model was wrong, 0 if right, or NO_PAIR


def load_pairs(store: Store, run: Run) -> Pairs:
    return Pairs(**store.load_arrays(run.run_id, PAIRS))


def pair_rows(new: Rows, old: Rows) -> tuple[Pairs, list[str]]:
    """Find each row of the newer run in the older one, and say what could not be compared.

    Two rows are the same if the text or image is, and the true label. The ID decides between
    copies, and is never enough by itself: without IDs in the file it is only the row's number.
    """
    old_keys, new_keys = _keys(old), _keys(new)
    old_ids: Mapping[Any, int] = {name: row for row, name in enumerate(old.get("id", ()))}
    old_row = np.full(len(new_keys), NO_PAIR, dtype=np.int64)
    used: set[int] = set()
    for row, name in enumerate(new.get("id", ())):
        place = old_ids.get(name)
        if place is not None and old_keys[place] == new_keys[row]:
            old_row[row] = place
            used.add(place)

    free: defaultdict[tuple[str, str], list[int]] = defaultdict(list)
    for place in reversed(range(len(old_keys))):  # so that pop() takes the first
        if place not in used:
            free[old_keys[place]].append(place)
    for row in np.flatnonzero(old_row == NO_PAIR).tolist():
        if places := free.get(new_keys[row]):
            old_row[row] = places.pop()

    n_pairs = int((old_row != NO_PAIR).sum())
    if n_pairs < MIN_SHARE * max(len(new_keys), len(old_keys)):
        raise LoadError(
            "NOT_COMPARABLE",
            f"The two files must hold the same rows, but only {n_pairs:,} of {len(new_keys):,} "
            f"have the same content and true label as one of the {len(old_keys):,} rows of "
            "the older run. Run both models on the same file, or load this one without "
            "compare_with",
        )
    was_error = np.full(len(new_keys), NO_PAIR, dtype=np.int8)
    paired = old_row != NO_PAIR
    was_error[paired] = _is_error(old)[old_row[paired]]
    return Pairs(old_row, was_error), _describe_unpaired(new_keys, old_keys, paired, n_pairs)


def _keys(rows: Rows) -> list[tuple[str, str]]:
    return list(zip(map(normalise, item_keys(rows)), rows["y_true"], strict=True))


def _is_error(rows: Rows) -> NDArray[np.bool_]:
    return np.array(rows["y_true"]) != np.array(rows["y_pred"])


def _describe_unpaired(
    new_keys: Sequence[tuple[str, str]],
    old_keys: Sequence[tuple[str, str]],
    paired: NDArray[np.bool_],
    n_pairs: int,
) -> list[str]:
    old_texts = {text for text, _ in old_keys}
    known = [new_keys[row][0] in old_texts for row in np.flatnonzero(~paired).tolist()]
    notes: list[str] = []
    if n_changed := sum(known):
        notes.append(
            f"{count(n_changed, 'row')} with another true label, or more copies, than there"
        )
    if n_new := len(known) - n_changed:
        notes.append(f"{count(n_new, 'row')} that the older run doesn't have")
    if n_gone := len(old_keys) - n_pairs:
        notes.append(f"{count(n_gone, 'row')} that only the older run has")
    return [f"Not part of the comparison with the older run: {'; '.join(notes)}."] if notes else []


@dataclass(frozen=True)
class Version:
    """What is stored about one of the two runs. `xy` holds the positions on its map."""

    rows: Rows
    xy: Any
    ledger: Sequence[LedgerTest]
    modes: Sequence[FailureMode]


@dataclass(frozen=True)
class Outcome:
    """How both models did on the same rows."""

    n_rows: int
    fixed: int  # wrong before, right now
    broken: int  # right before, wrong now
    still_wrong: int

    @property
    def old_errors(self) -> int:
        return self.fixed + self.still_wrong

    @property
    def new_errors(self) -> int:
        return self.broken + self.still_wrong


@dataclass(frozen=True)
class Place:
    """A cluster of the newer run, with its explore rows."""

    cluster_id: int
    name: str
    outcome: Outcome


@dataclass(frozen=True)
class Idea:
    """An idea that was tested on either run, and what the held-out rows say about the change."""

    statement: str
    names: tuple[str, ...]  # of the failure modes that were saved for it
    from_older: bool  # tested on the older run, and maybe on the newer one too
    rule_json: str
    inside: Outcome | None  # None if the idea can't be compared
    outside: Outcome | None
    p_adjusted: float | None
    verdict: stats.ChangeVerdict | Literal["not_comparable"]
    reason: str  # why it can't be compared, or empty


@dataclass(frozen=True)
class Comparison:
    everything: Outcome  # both halves, which gives away no more than the two accuracies
    explore: Outcome
    places: tuple[Place, ...]  # clusters with the most changes first
    ideas: tuple[Idea, ...]  # failure modes first
    untested: tuple[str, ...]  # failure modes of the older run that have no rule to check


def compare(new: Version, old: Version, pairs: Pairs, confirm: NDArray[np.bool_]) -> Comparison:
    """Compare the two models on the rows that both runs have."""
    is_error, was_error = _is_error(new.rows), pairs.was_error == 1
    paired = pairs.was_error != NO_PAIR

    def tally(group: NDArray[np.bool_]) -> Outcome:
        group = group & paired
        return Outcome(
            n_rows=int(group.sum()),
            fixed=int((group & was_error & ~is_error).sum()),
            broken=int((group & ~was_error & is_error).sum()),
            still_wrong=int((group & was_error & is_error).sum()),
        )

    clusters = np.array(new.rows["cluster"])
    names = {
        number: name
        for number, name in zip(clusters.tolist(), new.rows["cluster_name"], strict=True)
        if number >= 0
    }
    places = [
        Place(number, clean(name, MAX_CLUSTER_NAME), tally((clusters == number) & ~confirm))
        for number, name in names.items()
    ]
    places = [place for place in places if place.outcome.fixed + place.outcome.broken]
    places.sort(key=lambda p: (-(p.outcome.fixed + p.outcome.broken), p.cluster_id))

    found = _collect(new, old, pairs, confirm)
    outcomes = [
        None if item.reason else (tally(item.matched & confirm), tally(~item.matched & confirm))
        for item in found
    ]
    p_values = [stats.change_p(both[0].fixed, both[0].broken) for both in outcomes if both]
    adjusted = iter(stats.holm(p_values))
    ideas: list[Idea] = []
    for item, both in zip(found, outcomes, strict=True):
        inside, outside = both or (None, None)
        p_adjusted = next(adjusted) if inside else None
        ideas.append(
            Idea(
                statement=item.test.statement,
                names=tuple(item.names),
                from_older=item.from_older,
                rule_json=item.test.rule_json,
                inside=inside,
                outside=outside,
                p_adjusted=p_adjusted,
                verdict="not_comparable"
                if inside is None or p_adjusted is None
                else stats.change_verdict(inside.n_rows, inside.fixed, inside.broken, p_adjusted),
                reason=item.reason,
            )
        )
    ideas.sort(key=lambda idea: (not (idea.names and idea.from_older), not idea.names))
    return Comparison(
        everything=tally(np.ones_like(confirm)),
        explore=tally(~confirm),
        places=tuple(places),
        ideas=tuple(ideas),
        untested=tuple(mode.name for mode in old.modes if mode.test_id is None),
    )


@dataclass
class _Found:
    test: LedgerTest
    names: list[str]
    from_older: bool
    matched: NDArray[np.bool_]  # rows of the newer run
    reason: str


def _collect(new: Version, old: Version, pairs: Pairs, confirm: NDArray[np.bool_]) -> list[_Found]:
    """Every different idea in either ledger, with the rows of the newer run that it is about."""
    paired = pairs.old_row != NO_PAIR
    seen = np.flatnonzero(paired & ~confirm)
    changed = _Changed(new.rows, old.rows, seen, pairs.old_row[seen])
    found: dict[tuple[str, bool], _Found] = {}
    for version, is_older in ((old, True), (new, False)):
        names: defaultdict[str, list[str]] = defaultdict(list)
        for mode in version.modes:
            names[mode.test_id or ""].append(mode.name)
        for test in version.ledger:
            idea = json.loads(test.rule_json)
            is_region = "kind" in idea
            # The same shape or cluster number means other rows on the other run's map.
            key = (test.rule_sha256, is_region and is_older)
            if known := found.get(key):
                known.names += [n for n in names[test.test_id] if n not in known.names]
                continue
            reason = ""
            if is_region:
                matched = rows_in_region(idea, version.rows, version.xy)
            else:
                rule = parse_rule(idea, field_kinds(version.rows))
                reason = changed.why_not(fields_used(rule))
                matched = matching_rows(rule, version.rows)
            if is_older:
                there = np.zeros(len(confirm), dtype=np.bool_)
                there[paired] = matched[pairs.old_row[paired]]
                matched = there
            found[key] = _Found(test, list(names[test.test_id]), is_older, matched, reason)
    return list(found.values())


class _Changed:
    """Finds the fields that come from a model, not from the row.

    "Rows that the older model called billing" is a list of that model's mistakes with billing, so
    any other model does better there, also one that is no better. A rule that uses such a field
    can't be compared. Only explore rows are looked at.
    """

    def __init__(
        self, new: Rows, old: Rows, new_rows: NDArray[np.int64], old_rows: NDArray[np.int64]
    ) -> None:
        self._new = {name: [new[name][row] for row in new_rows.tolist()] for name in new}
        self._old = {name: [old[name][row] for row in old_rows.tolist()] for name in old}
        self._links = {**find_links(self._new), **find_links(self._old)}

    def why_not(self, fields: set[str]) -> str:
        """Why a rule with these fields can't be compared, or an empty text if it can."""
        for field in sorted(fields):
            if field in ("y_pred", "confidence") or self._links.get(field) in ("y_pred", "errors"):
                return f"it picks rows by the model's own answer ({field})"
            if not field.startswith("meta."):
                continue
            if field not in self._new or field not in self._old:
                return f"only one of the files has the column {field}"
            if self._new[field] != self._old[field]:
                return f"the column {field} is not the same in both files"
        return ""

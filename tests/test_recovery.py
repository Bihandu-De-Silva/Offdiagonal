import numpy as np
import pytest

from bench.recovery import (
    GROUP_SIZES,
    KINDS,
    Tickets,
    search,
    tables,
    try_dataset,
    write_rule,
    write_tickets,
)
from offdiagonal.core.contrast import Difference
from offdiagonal.core.stats import MIN_ROWS
from offdiagonal.demo import BASE_ERROR_RATE


@pytest.fixture(scope="module")
def tickets() -> Tickets:
    return write_tickets(240, seed=1)


def test_each_kind_has_the_size_asked_for_and_its_rule_finds_exactly_it(tickets: Tickets) -> None:
    assert len(set(tickets.texts)) == len(tickets.texts)
    for kind in KINDS:
        assert (tickets.matches[kind] == (tickets.kinds == kind)).all()
        assert tickets.matches[kind].sum() == 240


def test_a_large_strong_pattern_is_found_and_the_decoys_are_not(tickets: Tickets) -> None:
    outcome = try_dataset(tickets, "error_log", 0.45, 240, seed=1)
    assert outcome.test_found
    assert outcome.search_found
    assert not outcome.test_false_alarm
    assert not outcome.search_false_alarm


def test_a_dataset_can_be_made_again(tickets: Tickets) -> None:
    again = write_tickets(240, seed=1)
    assert again.texts == tickets.texts
    first, second = (try_dataset(t, "very_short", 0.2, 240, seed=3) for t in (tickets, again))
    assert first == second


def test_a_group_with_too_few_held_out_rows_is_never_supported() -> None:
    small = write_tickets(MIN_ROWS - 1, seed=2)
    assert not try_dataset(small, "error_log", 1.0, MIN_ROWS - 1, seed=2).test_found


def test_the_search_does_not_look_at_held_out_rows(tickets: Tickets) -> None:
    """Changing which held-out rows are wrong must not change what is suggested."""
    rng = np.random.default_rng(0)
    confirm = rng.random(len(tickets.texts)) < 0.5
    is_error = rng.random(len(tickets.texts)) < BASE_ERROR_RATE
    ideas: list[list[bytes]] = []
    for wrong in (is_error, is_error ^ confirm):
        y_pred = [
            bad if error else good
            for error, good, bad in zip(wrong, tickets.y_true, tickets.y_wrong, strict=True)
        ]
        rows = {"text": tickets.texts, "y_true": tickets.y_true, "y_pred": y_pred}
        found = search(rows, tickets.clusters, confirm, wrong)
        ideas.append([idea.tobytes() for idea in found])
    assert ideas[0]
    assert ideas[0] == ideas[1]


def test_a_number_is_cut_between_the_two_averages() -> None:
    rows = {"text": ["a", "a b", "a b c d", "a b c d e f"], "y_true": [], "y_pred": []}
    fewer = Difference("word_count", "median", (), inside=1.5, outside=5, size=1)
    everywhere = np.ones(4, dtype=np.bool_)
    assert write_rule(fewer, rows, everywhere) == {"field": "word_count", "op": "lte", "value": 2}


def test_the_tables_have_every_size_and_strength() -> None:
    share = {"share": 0.5}
    cell = {
        key: share
        for key in ("test_supports", "search_finds", "test_false_alarms", "search_false_alarms")
    }
    by_kind = {kind: 0.25 for kind in KINDS}
    planted = [
        {"rows_of_the_pattern": size, "error_rate": rate, "search_finds_by_kind": by_kind, **cell}
        for size in GROUP_SIZES
        for rate in (0.15, 0.20, 0.30, 0.45)
    ]
    text = tables({"planted": planted})
    assert text.count("50%") == 64
    assert text.count("25%") == 16

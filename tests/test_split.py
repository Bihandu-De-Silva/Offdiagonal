from collections.abc import Sequence
from random import Random

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from offdiagonal.core.split import normalise, split_rows
from offdiagonal.demo import generate

# So few letters that duplicates, also ones differing only in case and spacing, are common.
TEXTS = st.text(alphabet="aAbB \n", max_size=4)
ROWS = st.lists(st.tuples(TEXTS, st.booleans()), max_size=60)
SEEDS = st.integers(min_value=0, max_value=2**32)


def split(rows: Sequence[tuple[str, bool]], seed: int) -> list[bool]:
    return split_rows([text for text, _ in rows], [wrong for _, wrong in rows], seed).tolist()


@given(ROWS, SEEDS)
def test_duplicates_never_cross_halves(rows: list[tuple[str, bool]], seed: int) -> None:
    halves: dict[str, set[bool]] = {}
    for (text, _), confirm in zip(rows, split(rows, seed), strict=True):
        halves.setdefault(normalise(text), set()).add(confirm)
    assert all(len(found) == 1 for found in halves.values())


@given(ROWS, SEEDS)
def test_error_and_correct_groups_are_each_halved(rows: list[tuple[str, bool]], seed: int) -> None:
    is_error: dict[str, bool] = {}
    in_confirm: dict[str, bool] = {}
    for (text, wrong), confirm in zip(rows, split(rows, seed), strict=True):
        group = normalise(text)
        is_error[group] = is_error.get(group, False) or wrong  # one wrong row is enough
        in_confirm[group] = confirm
    for kind in (True, False):
        halves = [in_confirm[group] for group, wrong in is_error.items() if wrong is kind]
        assert halves.count(False) - halves.count(True) in (0, 1)


@given(ROWS, SEEDS, st.randoms(use_true_random=False))
def test_the_order_of_the_rows_does_not_matter(
    rows: list[tuple[str, bool]], seed: int, rng: Random
) -> None:
    order = list(range(len(rows)))
    rng.shuffle(order)
    original = split(rows, seed)
    assert split([rows[i] for i in order], seed) == [original[i] for i in order]


def test_a_known_split_never_changes() -> None:
    """Fails if the hashing ever changes, which would reshuffle everyone's halves on a reload."""
    rows = [(f"ticket {number}", number < 4) for number in range(12)]
    assert "".join("C" if confirm else "e" for confirm in split(rows, seed=0)) == "eCCeCeCeeeCC"


def test_broken_characters_are_accepted() -> None:
    assert split([("\ud800", True)], seed=0) == [False]


def test_seeds_give_different_splits() -> None:
    rows = [(f"ticket {number}", False) for number in range(100)]
    assert split(rows, 0) != split(rows, 1)


def test_every_text_needs_a_result() -> None:
    with pytest.raises(ValueError, match="2 texts but 1"):
        split_rows(["a", "b"], [True], seed=0)


@pytest.mark.parametrize("planted", [True, False])
def test_the_halves_of_the_demo_data_have_similar_error_rates(planted: bool) -> None:
    for seed in range(5):
        rows = generate(seed, planted=planted).rows
        is_error = np.array([row.y_true != row.y_pred for row in rows])
        confirm = split_rows([row.text for row in rows], is_error, seed)
        assert abs(is_error[confirm].mean() - is_error[~confirm].mean()) < 0.02

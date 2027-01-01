"""Known answers for the statistics.

The intervals and Holm values come from statsmodels 0.15.0, a separate library. It isn't a
dependency; the calls were proportion_confint(method="wilson"),
confint_proportions_2indep(method="newcomb", compare="diff") and multipletests(method="holm").
"""

import subprocess
import sys
from fractions import Fraction
from math import comb

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from offdiagonal.core.stats import (
    ALPHA,
    MIN_ROWS,
    change_p,
    change_verdict,
    excess_error_p,
    holm,
    rate_difference,
    verdict,
    wilson,
)

FOUR_DECIMALS = 0.00005


@st.composite
def groups(draw: st.DrawFn, smallest: int = 1) -> tuple[int, int]:
    """Wrong rows and all rows of one group."""
    n = draw(st.integers(smallest, 60))
    return draw(st.integers(0, n)), n


@pytest.mark.parametrize(
    ("errors", "n", "low", "high"),
    [
        (81, 263, 0.255289, 0.366210),
        (15, 148, 0.062386, 0.160487),
        (1, 29, 0.006113, 0.171755),
        (0, 20, 0.0, 0.161125),
        (29, 29, 0.883030, 1.0),
    ],
)
def test_wilson_matches_statsmodels(errors: int, n: int, low: float, high: float) -> None:
    assert wilson(errors, n) == pytest.approx((low, high), abs=FOUR_DECIMALS)


@pytest.mark.parametrize(
    ("counts", "low", "high"),
    [
        ((56, 70, 48, 80), 0.052431, 0.333873),
        ((9, 10, 3, 10), 0.170523, 0.809018),
        ((6, 7, 2, 7), 0.058228, 0.806250),
        ((5, 56, 0, 29), -0.038137, 0.192560),
        ((18, 60, 120, 940), 0.068768, 0.298989),
        # No row wrong in either group, then every row wrong in the first.
        ((0, 10, 0, 20), -0.161125, 0.277533),
        ((10, 10, 0, 20), 0.679086, 1.0),
    ],
)
def test_rate_difference_matches_statsmodels(
    counts: tuple[int, int, int, int], low: float, high: float
) -> None:
    e1, n1, e2, n2 = counts
    expected = (e1 / n1 - e2 / n2, low, high)
    assert rate_difference(*counts) == pytest.approx(expected, abs=FOUR_DECIMALS)


@given(groups(), groups())
def test_intervals_hold_the_rate_and_stay_possible(a: tuple[int, int], b: tuple[int, int]) -> None:
    low, high = wilson(*a)
    assert 0 <= low <= a[0] / a[1] <= high <= 1
    difference, low, high = rate_difference(*a, *b)
    assert -1 <= low <= difference <= high <= 1


def test_the_tea_tasting_experiment() -> None:
    """Fisher's own example: 3 of 4 cups right by chance has probability 17 in 70."""
    assert excess_error_p(3, 4, 1, 4) == pytest.approx(17 / 70)


@given(groups(smallest=0), groups(smallest=0))
def test_fisher_matches_counting_every_outcome(a: tuple[int, int], b: tuple[int, int]) -> None:
    """The definition, in exact fractions: deal the same number of errors out at random."""
    (e1, n1), (e2, n2) = a, b
    errors = e1 + e2
    at_least_as_many = sum(comb(n1, k) * comb(n2, errors - k) for k in range(e1, errors + 1))
    exact = Fraction(at_least_as_many, comb(n1 + n2, errors))
    assert excess_error_p(e1, n1, e2, n2) == pytest.approx(float(exact), rel=1e-9)


def test_only_more_errors_count_as_evidence() -> None:
    assert excess_error_p(30, 60, 100, 900) < 0.001
    assert excess_error_p(0, 60, 100, 900) > 0.99  # far better than the rest


@pytest.mark.parametrize("counts", [(0, 0, 5, 50), (5, 50, 0, 0), (0, 20, 0, 80), (20, 20, 80, 80)])
def test_nothing_to_compare_is_no_evidence(counts: tuple[int, int, int, int]) -> None:
    assert excess_error_p(*counts) == 1


@pytest.mark.parametrize("counts", [(0, 0, 5, 50), (5, 50, 0, 0)])
def test_an_empty_group_has_no_error_rate(counts: tuple[int, int, int, int]) -> None:
    with pytest.raises(ValueError, match="no rows"):
        rate_difference(*counts)


@pytest.mark.parametrize(("errors", "n"), [(3, 2), (-1, 5)])
def test_impossible_counts_are_refused(errors: int, n: int) -> None:
    with pytest.raises(ValueError, match="wrong"):
        wilson(errors, n)
    with pytest.raises(ValueError, match="wrong"):
        excess_error_p(1, 5, errors, n)


@pytest.mark.parametrize(
    ("raw", "adjusted"),
    [
        ([], []),
        ([0.03], [0.03]),
        ([0.01, 0.04, 0.03, 0.005], [0.03, 0.06, 0.06, 0.02]),
        ([0.02, 0.02, 0.6, 0.9, 0.001], [0.08, 0.08, 1.0, 1.0, 0.005]),
    ],
)
def test_holm_matches_statsmodels(raw: list[float], adjusted: list[float]) -> None:
    assert holm(raw) == pytest.approx(adjusted)


@given(st.lists(st.floats(0, 1), max_size=30))
def test_holm_never_helps_an_idea(raw: list[float]) -> None:
    adjusted = holm(raw)
    assert len(adjusted) == len(raw)
    assert all(before <= after <= 1 for before, after in zip(raw, adjusted, strict=True))


@given(st.lists(st.floats(0, 1), min_size=2, max_size=30), st.data())
def test_holm_keeps_the_ranking(raw: list[float], data: st.DataObject) -> None:
    first, second = data.draw(st.lists(st.sampled_from(range(len(raw))), min_size=2, max_size=2))
    assume(raw[first] <= raw[second])
    adjusted = holm(raw)
    assert adjusted[first] <= adjusted[second]


def test_verdicts() -> None:
    assert verdict(MIN_ROWS - 1, 0.0) == "too_few_rows"
    assert verdict(MIN_ROWS, 0.049) == "supported"
    assert verdict(MIN_ROWS, ALPHA) == "not_supported"


def test_scipy_is_loaded_only_when_a_test_runs() -> None:
    """It takes most of a second, which the server would otherwise spend at every start."""
    script = "import sys, offdiagonal.core.stats; assert 'scipy' not in sys.modules"
    subprocess.run([sys.executable, "-c", script], check=True, timeout=60)  # noqa: S603


# change_p: which of two models is better on the same rows


@pytest.mark.parametrize(
    ("fixed", "broken", "expected"),
    [
        (0, 0, 1.0),
        (5, 5, 1.0),
        (10, 0, 2 / 2**10),  # by hand: ten heads or ten tails
        (0, 10, 2 / 2**10),
        (8, 2, 2 * (1 + 10 + 45) / 2**10),
    ],
)
def test_change_p_matches_a_count_of_coin_flips(fixed: int, broken: int, expected: float) -> None:
    assert change_p(fixed, broken) == pytest.approx(expected)


def test_change_p_refuses_impossible_counts() -> None:
    with pytest.raises(ValueError, match="negative"):
        change_p(-1, 3)


def test_change_verdict() -> None:
    assert change_verdict(20, 9, 1, 0.049) == "improved"
    assert change_verdict(20, 1, 9, 0.049) == "worse"
    assert change_verdict(20, 9, 1, 0.05) == "no_clear_change"
    assert change_verdict(19, 19, 0, 0.0001) == "too_few_rows"

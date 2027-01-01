"""Decides whether held-out rows back up an idea about where the model fails (spec section 8).

Group 1 is the rows that match the idea and group 2 is the rest. `e1` of the `n1` rows in group 1
are wrong. Everything here works on counts, so it never sees a row.
"""

# scipy ships without type information, so its results are unknown to pyright.
# pyright: reportUnknownVariableType=false

from collections.abc import Sequence
from math import sqrt
from typing import Any, Literal

type Verdict = Literal["supported", "not_supported", "too_few_rows"]
type ChangeVerdict = Literal["improved", "worse", "no_clear_change", "too_few_rows"]

MIN_ROWS = 20
ALPHA = 0.05
Z = 1.959964  # 95% of a normal distribution lies within this many standard deviations


def wilson(errors: int, n: int) -> tuple[float, float]:
    """Return a 95% interval for an error rate.

    Unlike the textbook "rate plus or minus" formula, it stays between 0 and 1 and gives a
    sensible width when no row, or every row, is wrong.
    """
    _check(errors, n)
    if n == 0:
        raise ValueError("A group with no rows has no error rate")
    p, z2 = errors / n, Z * Z
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = Z * sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    # With no or every row wrong, an end equals the rate, and rounding could push it past.
    return max(0.0, min(p, centre - half)), min(1.0, max(p, centre + half))


def rate_difference(e1: int, n1: int, e2: int, n2: int) -> tuple[float, float, float]:
    """Return how much higher group 1's error rate is, with a 95% Newcombe interval.

    Raises ValueError if a group is empty, because then there is nothing to compare.
    """
    l1, u1 = wilson(e1, n1)
    l2, u2 = wilson(e2, n2)
    p1, p2 = e1 / n1, e2 / n2
    d = p1 - p2
    low = d - sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    high = d + sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return d, max(-1.0, low), min(1.0, high)


def excess_error_p(e1: int, n1: int, e2: int, n2: int) -> float:
    """Return the p-value of Fisher's exact test that group 1 is wrong more often than group 2.

    It is the chance of at least `e1` errors landing in group 1 if the errors were dealt out to
    all rows at random. One-sided, because a group that does better is not a failure pattern.
    An empty group gives 1: no evidence.
    """
    from scipy.stats import fisher_exact  # slow to load, and the server doesn't need it to start

    _check(e1, n1)
    _check(e2, n2)
    table = [[e1, n1 - e1], [e2, n2 - e2]]
    result: Any = fisher_exact(table, alternative="greater")
    return float(result.pvalue)


def change_p(fixed: int, broken: int) -> float:
    """Return the p-value of McNemar's exact test that two models do equally well on the same rows.

    Rows that both get right, or both get wrong, say nothing about which one is better. Of the
    others, `fixed` are wrong only in the older model and `broken` only in the newer one. If neither
    model is better, each of these is a coin flip. Two-sided, because a new model can also be worse.
    """
    from scipy.stats import binomtest  # slow to load, see excess_error_p

    if fixed < 0 or broken < 0:
        raise ValueError("A number of rows can't be negative")
    if fixed + broken == 0:
        return 1.0
    result: Any = binomtest(fixed, fixed + broken, 0.5)
    return float(result.pvalue)


def holm(p_values: Sequence[float]) -> list[float]:
    """Correct p-values for the number of ideas tested, in the order given.

    With 20 useless ideas, one is expected to pass 0.05 by luck. The smallest value is multiplied
    by the number of tests, the next by one less, and so on, and no value may end up below a
    smaller one's.
    """
    m = len(p_values)
    adjusted, running = [0.0] * m, 0.0
    for rank, i in enumerate(sorted(range(m), key=p_values.__getitem__)):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def verdict(n_in: int, p_adjusted: float) -> Verdict:
    """Judge an idea by its number of matching held-out rows and its corrected p-value."""
    if n_in < MIN_ROWS:
        return "too_few_rows"
    return "supported" if p_adjusted < ALPHA else "not_supported"


def change_verdict(n_in: int, fixed: int, broken: int, p_adjusted: float) -> ChangeVerdict:
    """Judge whether a newer model does better or worse on the held-out rows of one idea."""
    if n_in < MIN_ROWS:
        return "too_few_rows"
    if p_adjusted >= ALPHA:
        return "no_clear_change"
    return "improved" if fixed > broken else "worse"


def _check(errors: int, n: int) -> None:
    if not 0 <= errors <= n:
        raise ValueError(f"{errors} of {n} rows can't be wrong")

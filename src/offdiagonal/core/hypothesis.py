"""Tests one idea on the held-out rows, as one of several that were tested (spec section 8).

This is the only code that looks at the confirm half. It hands on counts, never rows.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from offdiagonal.core import stats
from offdiagonal.core.features import Rows
from offdiagonal.core.store import LedgerTest


@dataclass(frozen=True)
class Counts:
    """Held-out rows that match the idea, and all other held-out rows."""

    n_in: int
    err_in: int
    n_out: int
    err_out: int

    @property
    def p_value(self) -> float:
        """Before the correction for the number of ideas tested."""
        return stats.excess_error_p(self.err_in, self.n_in, self.err_out, self.n_out)


@dataclass(frozen=True)
class Result:
    verdict: stats.Verdict
    difference: float  # in error rate, matching rows minus the others
    low: float  # its 95% interval
    high: float
    coverage: float  # the share of all held-out errors that the idea matches
    p_value: float
    p_adjusted: float


def count_held_out(matched: NDArray[np.bool_], confirm: NDArray[np.bool_], rows: Rows) -> Counts:
    """Count the held-out rows. `matched` may cover both halves: explore rows are left out here."""
    is_error = np.array(rows["y_true"]) != np.array(rows["y_pred"])
    inside, outside = matched & confirm, ~matched & confirm
    return Counts(
        n_in=int(inside.sum()),
        err_in=int((inside & is_error).sum()),
        n_out=int(outside.sum()),
        err_out=int((outside & is_error).sum()),
    )


def judge(counts: Counts, p_values: Sequence[float], position: int) -> Result:
    """Judge the test at `position` among all tests of the run, whose p-values are given.

    This is worked out each time it is asked for, because every new test raises the bar for the
    earlier ones too. Neither side may be empty.
    """
    p_adjusted = stats.holm(p_values)[position]
    difference, low, high = stats.rate_difference(
        counts.err_in, counts.n_in, counts.err_out, counts.n_out
    )
    return Result(
        verdict=stats.verdict(counts.n_in, p_adjusted),
        difference=difference,
        low=low,
        high=high,
        coverage=counts.err_in / max(counts.err_in + counts.err_out, 1),
        p_value=p_values[position],
        p_adjusted=p_adjusted,
    )


def judge_ledger(ledger: Sequence[LedgerTest]) -> dict[str, Result]:
    """Judge every test of a run, as things stand with all of them counted. Keys are test IDs."""
    p_values = [test.p_value for test in ledger]
    return {
        test.test_id: judge(Counts(test.n_in, test.err_in, test.n_out, test.err_out), p_values, n)
        for n, test in enumerate(ledger)
    }

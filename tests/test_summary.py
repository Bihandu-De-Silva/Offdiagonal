import numpy as np

from offdiagonal.core.summary import Cluster, Confusion, summarise
from offdiagonal.core.text import clean

ROWS = {
    "y_true": ["a", "a", "b", "b", "a", "c"],
    "y_pred": ["b", "b", "b", "a", "a", "secret"],
    "cluster": [1, 1, 0, 0, -1, 7],
    "cluster_name": ["one", "one", "zero", "zero", None, "hidden"],
}
CONFIRM = np.array([False, False, False, False, False, True])


def test_counts_confusions_and_clusters_with_the_most_errors_first() -> None:
    summary = summarise(ROWS, CONFIRM)
    assert (summary.n_rows, summary.n_errors, summary.n_unclustered) == (5, 3, 1)
    assert summary.confusions == (Confusion("a", "b", 2), Confusion("b", "a", 1))
    assert summary.clusters == (Cluster(1, "one", 2, 2), Cluster(0, "zero", 2, 1))


def test_nothing_from_the_confirm_half_is_mentioned() -> None:
    text = str(summarise(ROWS, CONFIRM))
    assert "secret" not in text
    assert "hidden" not in text


def test_an_empty_explore_half_gives_zeros() -> None:
    summary = summarise(ROWS, np.ones(6, dtype=np.bool_))
    assert (summary.n_rows, summary.n_errors, summary.clusters) == (0, 0, ())


def test_clean_shows_one_short_line_of_visible_text() -> None:
    assert clean("two\n lines", 40) == "two lines"
    assert clean("a\u200bb\u202ec\x00", 40) == "abc"
    assert clean("x" * 50, 10) == "x" * 9 + "…"

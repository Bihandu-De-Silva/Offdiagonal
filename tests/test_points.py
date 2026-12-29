import numpy as np

from offdiagonal.core.points import MAX_LABELS, MAX_POINTS, OTHER_LABEL, Points, choose_points

N_ROWS = 20_000


def points(start: int = 0, *, error_rate: float = 0.1, n_labels: int = 3) -> Points:
    """Points of a made-up run where x is the row number, so each point can be traced back."""
    rng = np.random.default_rng(1)
    y_true = rng.integers(n_labels, size=N_ROWS)
    wrong = rng.random(N_ROWS) < error_rate
    rows = {
        "y_true": [f"label {number}" for number in y_true],
        "y_pred": [f"label {number}" for number in (y_true + wrong) % n_labels],
        "cluster": [0] * N_ROWS,
    }
    xy = np.stack([np.arange(N_ROWS), np.zeros(N_ROWS)], axis=1).astype(np.uint16)
    return choose_points(rows, xy, CONFIRM, seed=0, start=start)


CONFIRM = np.arange(N_ROWS) % 2 == 1


def test_every_error_is_included_and_comes_first() -> None:
    page = points()
    assert len(page.x) == MAX_POINTS
    assert sum(page.error) == page.n_errors
    assert page.error == sorted(page.error, reverse=True)
    assert page.n_rows == N_ROWS // 2


def test_errors_that_need_several_pages_all_arrive() -> None:
    first = points(error_rate=0.7)
    assert first.next_cursor == MAX_POINTS
    assert all(first.error)
    second = points(MAX_POINTS, error_rate=0.7)
    assert sum(first.error) + sum(second.error) == first.n_errors


def test_pages_cover_the_explore_half_once_and_nothing_else() -> None:
    rows: list[int] = []
    start: int | None = 0
    while start is not None:
        page = points(start)
        rows += page.x
        start = page.next_cursor
    assert sorted(rows) == np.flatnonzero(~CONFIRM).tolist()


def test_the_correct_rows_are_a_fair_sample() -> None:
    page = points()
    correct = [row for row, error in zip(page.x, page.error, strict=True) if not error]
    # Rows from everywhere in the file, not only its start.
    assert abs(np.mean(correct) - N_ROWS / 2) < N_ROWS / 40


def test_labels_beyond_the_limit_become_other() -> None:
    page = points(n_labels=50)
    assert len(page.labels) == MAX_LABELS
    assert OTHER_LABEL in page.y_true
    assert max(page.y_true) == MAX_LABELS - 1


def test_a_start_past_the_end_gives_an_empty_page() -> None:
    page = points(N_ROWS)
    assert (page.x, page.next_cursor) == ([], None)

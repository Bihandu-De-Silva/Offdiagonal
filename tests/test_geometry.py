import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from offdiagonal.core.geometry import Corner, in_polygon

MAP_MAX = 4095
corners = st.tuples(st.integers(0, MAP_MAX), st.integers(0, MAP_MAX))
polygons = st.lists(corners, min_size=3, max_size=12)
SQUARE: list[Corner] = [(10, 10), (20, 10), (20, 20), (10, 20)]


def inside(polygon: list[Corner], *positions: Corner) -> list[bool]:
    return in_polygon(np.array(positions, dtype=np.uint16), polygon).tolist()


def test_a_square_holds_its_inside_and_its_outline() -> None:
    assert inside(SQUARE, (15, 15), (10, 10), (20, 20), (20, 15), (15, 20)) == [True] * 5
    assert inside(SQUARE, (9, 15), (21, 15), (15, 9), (15, 21), (0, 0)) == [False] * 5


def test_a_lasso_around_the_whole_map_holds_the_outermost_points() -> None:
    everything = [(0, 0), (MAP_MAX, 0), (MAP_MAX, MAP_MAX), (0, MAP_MAX)]
    assert all(inside(everything, *everything, (MAP_MAX, 2000), (2000, MAP_MAX), (1, 1)))


def test_slanted_sides_are_exact() -> None:
    triangle = [(0, 0), (4000, 0), (0, 3000)]
    # The long side runs through (2000, 1500).
    assert inside(triangle, (2000, 1500), (2000, 1499), (2000, 1501)) == [True, True, False]


def test_a_crossed_shape_follows_the_even_odd_rule() -> None:
    bow_tie = [(0, 0), (100, 100), (100, 0), (0, 100)]
    assert inside(bow_tie, (10, 50), (90, 50)) == [True, True]
    assert inside(bow_tie, (50, 10), (50, 90)) == [False, False]
    # A pentagram drawn in one line: its middle is enclosed twice, so it is outside.
    star = [(50, 0), (79, 90), (2, 35), (98, 35), (21, 90)]
    assert inside(star, (50, 50), (50, 10)) == [False, True]


@given(polygons, st.lists(corners, min_size=1, max_size=30), st.integers(0, 11))
def test_where_the_drawing_starts_and_its_direction_do_not_matter(
    polygon: list[Corner], positions: list[Corner], start: int
) -> None:
    expected = inside(polygon, *positions)
    start %= len(polygon)
    assert inside(polygon[start:] + polygon[:start], *positions) == expected
    assert inside(polygon[::-1], *positions) == expected


@given(polygons)
def test_every_corner_is_inside(polygon: list[Corner]) -> None:
    assert all(inside(polygon, *polygon))

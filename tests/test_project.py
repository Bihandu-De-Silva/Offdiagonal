import sys

import numpy as np
import pytest

from offdiagonal.core.project import MAP_MAX, project, to_map_units


def test_positions_fill_the_map_without_being_stretched() -> None:
    # Twice as wide as it is high, so the height should fill half of the map, in the middle.
    positions = np.array([[-10.0, 0.0], [10.0, 10.0], [0.0, 5.0]])
    xy = to_map_units(positions)
    assert xy.dtype == np.uint16
    assert xy[:, 0].tolist() == [0, MAP_MAX, 2048]
    assert xy[:, 1].tolist() == [1024, 3071, 2048]


def test_rows_in_one_spot_go_in_the_middle() -> None:
    assert to_map_units(np.full((3, 2), 7.0)).tolist() == [[2048, 2048]] * 3


@pytest.mark.parametrize("shape", [(2, 1), (2, 50), (14, 50)])
def test_few_rows_use_pca(shape: tuple[int, int]) -> None:
    vectors = np.random.default_rng(0).random(shape, dtype=np.float32)
    xy, method = project(vectors, seed=0)
    assert (method, xy.shape) == ("pca", (shape[0], 2))
    assert (xy.min(), xy.max()) == (0, MAP_MAX)


def test_pca_is_used_when_umap_cannot_be_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "umap", None)  # makes "import umap" fail
    vectors = np.random.default_rng(0).random((40, 5), dtype=np.float32)
    assert project(vectors, seed=0)[1] == "pca"

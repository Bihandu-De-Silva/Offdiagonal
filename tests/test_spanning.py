# These libraries ship without full type information, so their results are unknown to pyright.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

import sys

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.metrics import adjusted_rand_score

from offdiagonal.core import cluster
from offdiagonal.core.cluster import cluster_rows
from offdiagonal.core.spanning import shortest_links


def make_groups(n_rows: int, copies: int = 0) -> NDArray[np.float32]:
    """Unit vectors in six groups of different density. The last `copies` repeat the first ones."""
    rng = np.random.default_rng(0)
    group = rng.integers(6, size=n_rows)
    vectors = (
        rng.normal(size=(6, 20))[group] + rng.normal(size=(n_rows, 20)) * (group[:, None] + 1) / 9
    )
    if copies:
        vectors[-copies:] = vectors[:copies]
    return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)


def total_by_scipy(vectors: NDArray[np.float32], min_samples: int) -> float:
    """The same tree the plain way: every distance in one table, which needs far more memory."""
    points = vectors.astype(np.float64)
    away = np.sqrt(((points[:, None] - points) ** 2).sum(axis=2))
    reach = np.sort(away, axis=1)[:, min_samples - 1]
    lengths = np.maximum(away, np.maximum(reach, reach[:, None]))
    return float(minimum_spanning_tree(np.maximum(lengths, 1e-12)).sum())


@pytest.mark.parametrize("copies", [0, 100])
def test_no_shorter_tree_exists(copies: int) -> None:
    vectors = make_groups(400, copies)
    links = shortest_links(vectors, 5)
    assert links.nnz == 2 * 399  # each link in both directions
    assert links.indices.dtype == links.indptr.dtype == np.int32  # Windows needs this
    assert float(links.sum()) / 2 == pytest.approx(total_by_scipy(vectors, 5), rel=1e-9)


def test_the_number_of_cores_makes_no_difference(monkeypatch: pytest.MonkeyPatch) -> None:
    vectors = make_groups(300, copies=50)  # copies give many links of equal length
    results: list[NDArray[np.float64]] = []
    for cores in (1, 3, 500):
        monkeypatch.setattr("numba.get_num_threads", lambda cores=cores: cores)
        results.append(shortest_links(vectors, 5).toarray())
    assert (results[0] == results[1]).all()
    assert (results[0] == results[2]).all()


def test_large_files_get_the_same_clusters_as_small_ones(monkeypatch: pytest.MonkeyPatch) -> None:
    vectors = make_groups(1_000)
    plain = cluster_rows(vectors)
    monkeypatch.setattr(cluster, "MANY_ROWS", 1)
    fast = cluster_rows(vectors)
    assert len(set(plain.tolist())) > 3
    assert adjusted_rand_score(plain, fast) == 1


def test_clustering_works_when_numba_cannot_be_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    vectors = make_groups(500)
    plain = cluster_rows(vectors)
    monkeypatch.setattr(cluster, "MANY_ROWS", 1)
    monkeypatch.delitem(sys.modules, "offdiagonal.core.spanning")
    monkeypatch.setitem(sys.modules, "numba", None)  # makes "import numba" fail
    assert (cluster_rows(vectors) == plain).all()

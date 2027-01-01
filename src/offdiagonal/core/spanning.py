"""Finds the shortest set of links that joins all rows, which is what clustering starts from.

HDBSCAN (see cluster.py) needs the minimum spanning tree of all rows. That means comparing every
row with every other, 1.25 billion pairs for 50,000 rows. scikit-learn does it one pair at a time
on one core, which took about half of the whole run. This is the same method, compiled by numba to
handle several numbers per step and to use every core.

Only the worker may load this module, because numba is slow to load.
"""

# numba ships without type information, so its results are unknown to pyright.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUntypedFunctionDecorator=false, reportUnknownArgumentType=false

from typing import Any

import numba
import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_array, csr_array
from sklearn.neighbors import NearestNeighbors

# A sparse matrix drops links of length 0, which identical texts have.
SHORTEST = 1e-12


def shortest_links(vectors: NDArray[np.float32], min_samples: int) -> csr_array:
    """Return the links of the minimum spanning tree, as a symmetric matrix of their lengths.

    The length of a link is HDBSCAN's "mutual reachability": the distance between two rows, or how
    far either is from its own `min_samples`-th neighbour, if that is more. A row counts as its own
    first neighbour.
    """
    points = np.ascontiguousarray(vectors, dtype=np.float64)
    n = len(points)
    neighbours = NearestNeighbors(n_neighbors=min_samples, n_jobs=-1).fit(points)
    reach = np.ascontiguousarray(neighbours.kneighbors(points)[0][:, -1])
    first, second, length = _grow(points.copy(), reach, numba.get_num_threads())
    length = np.maximum(length, SHORTEST)
    # On Windows, scikit-learn refuses row numbers of 64 bits.
    both_ways = (np.r_[first, second].astype(np.int32), np.r_[second, first].astype(np.int32))
    return csr_array(coo_array((np.r_[length, length], both_ways), shape=(n, n)))


# Adding up in any order is what lets the compiler handle several numbers at once.
@numba.njit(parallel=True, cache=True, fastmath={"reassoc", "contract"})
def _grow(points: NDArray[np.float64], reach: NDArray[np.float64], n_parts: int) -> Any:
    """Prim's method: start with one row, and keep adding the row nearest to those added so far.

    Rows still to be added are kept together at the front of the arrays. `points` is overwritten.
    """
    n, n_numbers = points.shape
    row = np.arange(n)
    reach = reach.copy()
    nearest = np.full(n, np.inf)  # to any row added so far
    link = np.zeros(n, dtype=np.int64)  # and which one that is
    first = np.empty(n - 1, dtype=np.int64)
    second = np.empty(n - 1, dtype=np.int64)
    length = np.empty(n - 1)
    best = np.empty(n_parts, dtype=np.int64)

    added = 0  # its place in the arrays
    for left in range(n - 1, 0, -1):
        point, its_row, its_reach = points[added].copy(), row[added], reach[added]
        points[added] = points[left]
        # Not as a loop over the arrays: numba 0.68 compiles that wrongly, without an error.
        row[added], reach[added] = row[left], reach[left]
        nearest[added], link[added] = nearest[left], link[left]

        for part in numba.prange(n_parts):
            begin, end = part * left // n_parts, (part + 1) * left // n_parts
            closest = begin
            for place in range(begin, end):
                total = 0.0
                for number in range(n_numbers):
                    gap = points[place, number] - point[number]
                    total += gap * gap
                away = max(np.sqrt(total), its_reach, reach[place])
                if away < nearest[place]:
                    nearest[place], link[place] = away, its_row
                # The row number settles ties, so the number of cores makes no difference.
                if nearest[place] < nearest[closest] or (
                    nearest[place] == nearest[closest] and row[place] < row[closest]
                ):
                    closest = place
            best[part] = closest

        added = 0
        while best[added] >= left:  # with more parts than rows, some parts are empty
            added += 1
        added = best[added]
        for place in best:
            if place < left and (
                nearest[place] < nearest[added]
                or (nearest[place] == nearest[added] and row[place] < row[added])
            ):
                added = place
        done = n - 1 - left
        first[done], second[done], length[done] = link[added], row[added], nearest[added]
    return first, second, length

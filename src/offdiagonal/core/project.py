"""Squeezes the vectors into two dimensions, to draw them as a map (spec section 3).

Only the worker may call this. The first import of umap on a computer can take 40 seconds, and a
chat host would think the server was dead.
"""

# These libraries ship without full type information, so their results are unknown to pyright.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

import logging
from typing import Literal

import numpy as np
from numpy.typing import NDArray

MAP_MAX = 4095  # positions are whole numbers from 0 to this
MIN_ROWS_FOR_UMAP = 15
NEIGHBOURS = 30

Method = Literal["umap", "pca"]

logger = logging.getLogger(__name__)


def project(vectors: NDArray[np.float32], seed: int) -> tuple[NDArray[np.uint16], Method]:
    """Return a map position per row, and the method that produced them."""
    method: Method = "umap"
    if len(vectors) < MIN_ROWS_FOR_UMAP:
        method = "pca"
    else:
        try:
            import umap  # here and not at the top, because it is so slow
        except ImportError:  # umap compiles code as it loads, which some computers don't allow
            logger.warning("UMAP could not be loaded, so the map uses PCA", exc_info=True)
            method = "pca"
        else:
            reducer = umap.UMAP(  # pyright: ignore[reportPrivateImportUsage]
                n_neighbors=min(NEIGHBOURS, len(vectors) - 1),
                random_state=seed,
                n_jobs=1,  # with several threads, the seed would not fix the result
                compatibility_layout=True,  # the default will change, which would move every map
            )
            return to_map_units(np.asarray(reducer.fit_transform(vectors))), method
    return to_map_units(_pca(vectors)), method


def to_map_units(positions: NDArray[np.floating]) -> NDArray[np.uint16]:
    """Fit positions into the map, centred, with the same scale in both directions."""
    low, high = positions.min(axis=0), positions.max(axis=0)
    size = float((high - low).max())
    scale = MAP_MAX / size if size > 0 else 0.0
    centred = (positions - (low + high) / 2) * scale + MAP_MAX / 2
    return np.clip(np.rint(centred), 0, MAP_MAX).astype(np.uint16)


def _pca(vectors: NDArray[np.float32]) -> NDArray[np.floating]:
    """The two directions in which the rows differ most."""
    left, sizes, _ = np.linalg.svd(vectors - vectors.mean(axis=0), full_matrices=False)
    positions = np.zeros((len(vectors), 2))
    kept = min(2, len(sizes))
    positions[:, :kept] = left[:, :kept] * sizes[:kept]
    return positions

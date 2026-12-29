"""Turns texts into vectors, so that similar texts get similar numbers (spec section 3).

This step sees only the texts, never the labels or which rows are wrong. It can therefore use
both halves of the split without giving away anything about the held-out rows.
"""

# These libraries ship without full type information, so their results are unknown to pyright.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

DIMENSIONS = 50
MAX_FRAGMENTS = 50_000  # keep only the most common ones, so memory stays bounded


def embed(texts: Sequence[str], seed: int) -> NDArray[np.float32]:
    """Return one vector of length 1 per text. At least one text must not be blank.

    TF-IDF counts fragments of each text and gives more weight to rare ones. SVD then squeezes
    those thousands of counts into a few dozen numbers.
    """
    # Fragments of 3 to 5 characters instead of whole words. They also capture punctuation and
    # layout, such as "-----" above a quoted email, and work for languages without spaces.
    counts = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, max_features=MAX_FRAGMENTS
    ).fit_transform(texts)
    dimensions = min(DIMENSIONS, *counts.shape)
    vectors = TruncatedSVD(dimensions, random_state=seed).fit_transform(counts)
    # With every length equal to 1, ordinary distance compares what the texts say and not how
    # long they are.
    return np.asarray(normalize(vectors), dtype=np.float32)

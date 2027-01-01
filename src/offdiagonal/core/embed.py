"""Turns texts into vectors, so that similar texts get similar numbers (spec section 3).

The default compares wording. A language model, if the user chose one, compares meaning. That
groups sentences by people a little better, but finds no more patterns in the benchmark, so it is
not worth a download for everyone: see bench/results/recovery*.json and real_texts.json.

This step sees only the texts, never the labels or which rows are wrong. It can therefore use
both halves of the split without giving away anything about the held-out rows.
"""

# These libraries ship without full type information, so their results are unknown to pyright.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from offdiagonal.core.models import TFIDF, checked_folder

DIMENSIONS = 50
MAX_FRAGMENTS = 50_000  # keep only the most common ones, so memory stays bounded


def embed(texts: Sequence[str], seed: int, embedder: str = TFIDF) -> NDArray[np.float32]:
    """Return one vector of length 1 per text. At least one text must not be blank."""
    vectors = _by_wording(texts, seed) if embedder == TFIDF else _by_meaning(texts, seed, embedder)
    # With every length equal to 1, ordinary distance compares what the texts say and not how
    # long they are.
    return np.asarray(normalize(vectors), dtype=np.float32)


def _by_wording(texts: Sequence[str], seed: int) -> NDArray[np.floating]:
    """TF-IDF counts fragments of each text and gives more weight to rare ones. SVD then squeezes
    those thousands of counts into a few dozen numbers.
    """
    # Fragments of 3 to 5 characters instead of whole words. They also capture punctuation and
    # layout, such as "-----" above a quoted email, and work for languages without spaces.
    counts = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, max_features=MAX_FRAGMENTS
    ).fit_transform(texts)
    dimensions = min(DIMENSIONS, *counts.shape)
    return np.asarray(TruncatedSVD(dimensions, random_state=seed).fit_transform(counts))


def load_model(name: str) -> Any:
    """Read a language model from this computer. Takes up to eight seconds for the large one."""
    from model2vec import StaticModel  # optional, and only the worker needs it

    # Checked first, because the library would look online for a folder that isn't there.
    return StaticModel.from_pretrained(checked_folder(name))


def _by_meaning(texts: Sequence[str], seed: int, model: str) -> NDArray[np.floating]:
    """The average of what a language model knows about each piece of a text.

    All vectors of such a model point roughly the same way, which makes every text look alike: as
    they are, nearly all rows end up in one cluster. PCA takes away what the texts have in common
    and, like SVD above, keeps the few dozen directions in which they differ most.
    """
    # None: read the whole text.
    vectors = np.asarray(load_model(model).encode(list(texts), max_length=None))
    return np.asarray(
        PCA(min(DIMENSIONS, *vectors.shape), random_state=seed).fit_transform(vectors)
    )

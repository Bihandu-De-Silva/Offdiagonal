"""Finds groups of similar rows and names them (spec section 3)."""

# These libraries ship without full type information, so their results are unknown to pyright.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer

UNCLUSTERED = -1
WORDS_IN_NAME = 3
MAX_WORD_LENGTH = 30
WORD = r"\b[^\W\d]\w+\b"  # two or more characters, starting with a letter


def cluster_rows(vectors: NDArray[np.float32]) -> NDArray[np.int32]:
    """Return a cluster number per row, or UNCLUSTERED for rows that fit in no group.

    Use the full vectors here, not the map positions: flattening to two dimensions can tear
    groups apart or push unrelated ones together.
    """
    # About 1% of the rows. Smaller groups are hard to confirm on the held-out half anyway.
    smallest = min(max(len(vectors) // 100, 10), 100)
    if len(vectors) < 2 * smallest:
        return np.full(len(vectors), UNCLUSTERED, dtype=np.int32)
    model = HDBSCAN(min_cluster_size=smallest, min_samples=5, copy=True)
    return np.asarray(model.fit_predict(vectors), dtype=np.int32)


def name_clusters(
    texts: Sequence[str], clusters: NDArray[np.int32], confirm: NDArray[np.bool_]
) -> dict[int, str]:
    """Name each cluster after the words that set it apart, such as "refund, invoice, tax".

    The names are shown to the user and the agent, so they come from explore rows only.
    """
    names = {int(number): f"group {number + 1}" for number in np.unique(clusters[clusters >= 0])}
    explore = np.flatnonzero(~confirm)
    vectorizer = CountVectorizer(binary=True, token_pattern=WORD)
    try:
        has_word: Any = vectorizer.fit_transform([texts[int(row)] for row in explore])
    except ValueError:  # there are no words at all, only symbols
        return names
    words = vectorizer.get_feature_names_out()

    for number in names:
        inside = clusters[explore] == number
        if not inside.any() or inside.all():
            continue
        # How much more common each word is inside the cluster than outside it.
        share_inside = np.asarray(has_word[inside].mean(axis=0)).ravel()
        share_outside = np.asarray(has_word[~inside].mean(axis=0)).ravel()
        lead = share_inside - share_outside
        best = np.argsort(-lead, kind="stable")[:WORDS_IN_NAME]
        chosen = [str(words[word])[:MAX_WORD_LENGTH] for word in best if lead[word] > 0]
        if chosen:
            names[number] = ", ".join(chosen)
    return names

"""Finds groups of similar rows and names them (spec section 3)."""

# These libraries ship without full type information, so their results are unknown to pyright.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

import logging
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer

from offdiagonal.core.summary import MAX_LABEL
from offdiagonal.core.text import clean

logger = logging.getLogger(__name__)

MIN_SAMPLES = 5
MANY_ROWS = 10_000  # from here on, scikit-learn alone is slow
UNCLUSTERED = -1
WORDS_IN_NAME = 3
LABELS_IN_NAME = 2
MIN_SHARE_OF_LABEL = 0.25
MAX_WORD_LENGTH = 30
# A word in fewer rows could point to one person (spec section 12.2). Names are shown to the agent
# even if the user turned off sharing row text.
MIN_ROWS_WITH_WORD = 5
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
    if len(vectors) >= MANY_ROWS:
        try:
            # Here and not at the top, because it is slow to load.
            from offdiagonal.core.spanning import shortest_links
        except ImportError:  # numba compiles code, which some computers don't allow
            logger.warning("numba could not be loaded, so clustering takes longer", exc_info=True)
        else:
            # The lengths already take the neighbours into account, hence min_samples=1.
            links = shortest_links(vectors, MIN_SAMPLES)
            model = HDBSCAN(min_cluster_size=smallest, min_samples=1, metric="precomputed")
            return np.asarray(model.fit_predict(links), dtype=np.int32)
    model = HDBSCAN(min_cluster_size=smallest, min_samples=MIN_SAMPLES, copy=True)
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
    common = np.asarray(has_word.sum(axis=0)).ravel() >= MIN_ROWS_WITH_WORD

    for number in names:
        inside = clusters[explore] == number
        if not inside.any() or inside.all():
            continue
        # How much more common each word is inside the cluster than outside it.
        share_inside = np.asarray(has_word[inside].mean(axis=0)).ravel()
        share_outside = np.asarray(has_word[~inside].mean(axis=0)).ravel()
        lead = np.where(common, share_inside - share_outside, 0)
        best = np.argsort(-lead, kind="stable")[:WORDS_IN_NAME]
        chosen = [str(words[word])[:MAX_WORD_LENGTH] for word in best if lead[word] > 0]
        if chosen:
            names[number] = ", ".join(chosen)
    return names


def name_clusters_by_label(
    labels: Sequence[str], clusters: NDArray[np.int32], confirm: NDArray[np.bool_]
) -> dict[int, str]:
    """Name each cluster of images after its most common true labels, such as "cat, dog (group 2)".

    A picture has no words. The names come from explore rows only, like those of texts.
    """
    names = {int(number): f"group {number + 1}" for number in np.unique(clusters[clusters >= 0])}
    for number, plain_name in names.items():
        inside = np.flatnonzero((clusters == number) & ~confirm).tolist()
        found = Counter(labels[row] for row in inside)
        common = [
            clean(label, MAX_LABEL)
            for label, n in sorted(found.items(), key=lambda item: (-item[1], item[0]))
            if n >= max(MIN_ROWS_WITH_WORD, len(inside) * MIN_SHARE_OF_LABEL)
        ]
        if common:
            names[number] = f"{', '.join(common[:LABELS_IN_NAME])} ({plain_name})"
    return names

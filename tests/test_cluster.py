import numpy as np

from offdiagonal.core.cluster import UNCLUSTERED, cluster_rows, name_clusters
from offdiagonal.core.embed import embed

TOPICS = ("refund for broken lamp", "cannot login to account", "parcel is late again")
TEXTS = [f"{topic} {number}" for number in range(30) for topic in TOPICS]
TOPIC = np.tile([0, 1, 2], 30)


def test_similar_texts_share_a_cluster() -> None:
    clusters = cluster_rows(embed(TEXTS, seed=0))
    found = [set(clusters[TOPIC == topic].tolist()) for topic in range(3)]
    assert sorted(found, key=min) == [{0}, {1}, {2}]


def test_too_few_rows_are_left_unclustered() -> None:
    assert set(cluster_rows(embed(TEXTS[:12], seed=0)).tolist()) == {UNCLUSTERED}


def test_vectors_have_length_one_and_one_row_per_text() -> None:
    vectors = embed(TEXTS, seed=0)
    assert len(vectors) == len(TEXTS)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, rtol=1e-5)


def test_texts_without_spaces_or_letters_can_be_embedded() -> None:
    assert len(embed(["返品したい", "返金してください", "!!!", "👍", ""], seed=0)) == 5


def test_names_use_the_words_that_set_a_cluster_apart() -> None:
    names = name_clusters(TEXTS, TOPIC.astype(np.int32), np.zeros(len(TEXTS), dtype=np.bool_))
    assert names == {
        0: "broken, for, lamp",
        1: "account, cannot, login",
        2: "again, is, late",
    }


def test_names_never_use_words_from_confirm_rows() -> None:
    confirm = np.arange(len(TEXTS)) % 2 == 1
    texts = [
        f"{text} heldoutword" if held_out else text
        for text, held_out in zip(TEXTS, confirm, strict=True)
    ]
    # In cluster 3 every row is held out, so there is nothing it may be named after.
    clusters = np.where(confirm & (TOPIC == 0), 3, TOPIC).astype(np.int32)

    names = name_clusters(texts, clusters, confirm)

    assert "heldoutword" not in " ".join(names.values())
    assert names[3] == "group 4"


def test_texts_without_words_get_numbered_names() -> None:
    clusters = np.array([0, 0, 1, UNCLUSTERED], dtype=np.int32)
    names = name_clusters(["!!", "??", "12", "..."], clusters, np.zeros(4, dtype=np.bool_))
    assert names == {0: "group 1", 1: "group 2"}

import json
from pathlib import Path

from bench.real_texts import KINDS, PLANTS, read_requests, try_texts

# Each kind has words of its own here, so the default embedder is enough to keep them apart.
WORDS = [f"{first}{second}" for first in "bdfgklmnprst" for second in ("andor", "irvet", "ulpom")]


def requests_file(folder: Path) -> Path:
    texts = [[f"{word} {word}s item {n}", word] for word in WORDS for n in range(120)]
    path = folder / "data_full.json"
    parts = {"train": texts[::2], "val": texts[1::4], "test": texts[3::4]}
    path.write_text(json.dumps({**parts, "oos_test": [["x", "oos"]]}), "utf-8")
    return path


def test_a_kind_that_is_planted_is_reached_and_found(tmp_path: Path) -> None:
    requests = read_requests(requests_file(tmp_path))
    assert set(requests) == set(WORDS)
    assert {len(texts) for texts in requests.values()} == {120}
    together, reached, found = try_texts(requests, "tfidf", 0)
    assert (len(together), len(reached), len(found)) == (KINDS, PLANTS, PLANTS)
    assert sum(together) > 0.9 * KINDS
    assert sum(reached) >= 0.8 * PLANTS
    assert sum(found) >= 0.8 * PLANTS
    assert try_texts(requests, "tfidf", 0) == (together, reached, found)

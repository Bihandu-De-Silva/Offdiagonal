"""The slow part of a run: split, embed, draw the map and find groups (spec section 2.1).

The only code that may load umap. Issue 19 starts it as its own process. Until then, the
`offdiagonal demo` command calls it directly.
"""

import numpy as np

from offdiagonal.core.cluster import UNCLUSTERED, cluster_rows, name_clusters
from offdiagonal.core.embed import embed
from offdiagonal.core.project import MAP_MAX, project
from offdiagonal.core.split import normalise, split_rows
from offdiagonal.core.store import Run, Split, Store


def process_run(store: Store, run_id: str) -> Run:
    """Take a queued run whose rows are saved, and make it ready to explore."""
    try:
        return _process(store, run_id)
    except Exception as error:
        # Only the kind of error: its message could quote a held-out row.
        store.fail_run(run_id, "INTERNAL", f"Processing stopped with {type(error).__name__}")
        raise


def _process(store: Store, run_id: str) -> Run:
    seed = int(store.get_run(run_id).config["seed"])

    store.set_stage(run_id, "splitting", 0.0)
    rows = store.load_rows(run_id)
    texts: list[str] = rows["text"]
    is_error = np.array(rows["y_true"]) != np.array(rows["y_pred"])
    confirm = split_rows(texts, is_error, seed)
    store.save_split(run_id, Split(seed, confirm))

    if len({normalise(text) for text in texts}) < 2:
        # Identical texts have no similarities to draw, so they share one spot, in no group.
        positions = np.full((len(texts), 2), (MAP_MAX + 1) // 2, dtype=np.uint16)
        clusters = np.full(len(texts), UNCLUSTERED, dtype=np.int32)
    else:
        store.set_stage(run_id, "embedding", 0.1)
        vectors = embed(texts, seed)
        store.set_stage(run_id, "clustering", 0.2)
        clusters = cluster_rows(vectors)
        store.set_stage(run_id, "drawing the map", 0.3)
        positions, _ = project(vectors, seed)

    names = name_clusters(texts, clusters, confirm)
    store.save_arrays(run_id, "coords", {"xy": positions})
    rows["cluster"] = clusters.tolist()
    rows["cluster_name"] = [names.get(number) for number in rows["cluster"]]
    store.save_rows(run_id, rows)
    return store.finish_run(run_id, n_rows=len(texts), n_errors=int(is_error.sum()))

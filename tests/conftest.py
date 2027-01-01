from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from offdiagonal import runs
from offdiagonal.core.store import Split, Store

# x, y, true label, predicted label, in the confirm half?, cluster, cluster name
Row = tuple[int, int, str, str, bool, int, str | None]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Store:
    """An empty data folder that the server uses too. Waiting runs in it stay waiting."""

    def start_nothing(*_: object) -> None:
        pass

    monkeypatch.setattr(runs, "_start_worker", start_nothing)
    monkeypatch.setenv("OFFDIAGONAL_HOME", str(tmp_path))
    return Store()


@pytest.fixture
def save_run(store: Store) -> Callable[[list[Row]], str]:
    """Saves a finished run without the slow worker, and returns its ID."""

    def save(rows: list[Row]) -> str:
        x, y, y_true, y_pred, confirm, cluster, names = (
            list(column) for column in zip(*rows, strict=True)
        )
        run_id = store.create_run("Test", "test.csv", "abc123", {"seed": 0}).run_id
        store.save_split(run_id, Split(0, np.array(confirm, dtype=np.bool_)))
        store.save_arrays(run_id, "coords", {"xy": np.array([x, y], dtype=np.uint16).T})
        # The word "hidden" lets a test find out whether a confirm row was shown.
        texts = [
            f"{'hidden ' if held_out else ''}text of row {row}"
            for row, held_out in enumerate(confirm)
        ]
        store.save_rows(
            run_id,
            {
                "text": texts,
                "y_true": y_true,
                "y_pred": y_pred,
                "cluster": cluster,
                "cluster_name": names,
            },
        )
        wrong = sum(true != pred for true, pred in zip(y_true, y_pred, strict=True))
        return store.finish_run(run_id, len(rows), wrong).run_id

    return save

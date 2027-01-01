import csv
from pathlib import Path

from bench.speed import table, write_file


def test_the_file_has_the_size_asked_for_and_is_the_same_every_time(tmp_path: Path) -> None:
    first, second = tmp_path / "a.csv", tmp_path / "b.csv"
    write_file(first, 200)
    write_file(second, 200)
    assert first.read_bytes() == second.read_bytes()
    with first.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 200
    assert 0 < sum(row["y_true"] != row["y_pred"] for row in rows) < 100


def test_the_table_has_a_column_for_each_size() -> None:
    times = {"median": 7, "slowest": 1234}
    run = {
        "load_predictions_ms": 5,
        "processing_s": 2.5,
        "first_test_hypothesis_ms": 600,
        "tools_ms": {"save_selection": times},
    }
    text = table(
        {
            "server_start_ms": times,
            "first_file": {"rows": 10_001, "processing_s": 99.0},
            "runs": [{"rows": 1_000, **run}, {"rows": 50_000, **run}],
        }
    )
    assert "| | 1,000 rows | 50,000 rows |" in text
    assert "| save_selection | 7 ms (slowest 1,234) | 7 ms (slowest 1,234) |" in text

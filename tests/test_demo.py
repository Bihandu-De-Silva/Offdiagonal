import csv
import json
from pathlib import Path

import numpy as np
import pytest

import offdiagonal
from offdiagonal.core.features import field_kinds
from offdiagonal.core.rules import matching_rows, parse_rule
from offdiagonal.demo import (
    CATEGORIES,
    DATA_FILE,
    N_ROWS,
    TRUTH_FILE,
    Demo,
    Row,
    generate,
    write_demo,
)

SEEDS = range(20)


@pytest.fixture(scope="module")
def planted() -> list[Demo]:
    return [generate(seed) for seed in SEEDS]


@pytest.fixture(scope="module")
def unplanted() -> list[Demo]:
    return [generate(seed, planted=False) for seed in SEEDS]


def error_rate(rows: list[Row]) -> float:
    return sum(row.y_true != row.y_pred for row in rows) / len(rows)


def group_rows(demo: Demo, name: str) -> list[Row]:
    ids = {row_id for group in demo.truth.groups if group.name == name for row_id in group.row_ids}
    return [row for row in demo.rows if row.id in ids]


def test_the_same_seed_gives_the_same_files(tmp_path: Path) -> None:
    for folder, seed in (("a", 7), ("b", 7), ("c", 8)):
        write_demo(tmp_path / folder, seed)
    for name in (DATA_FILE, TRUTH_FILE):
        first = (tmp_path / "a" / name).read_bytes()
        assert first == (tmp_path / "b" / name).read_bytes()
        assert first != (tmp_path / "c" / name).read_bytes()
        assert b"\r" not in first  # so Windows and Linux agree


def test_the_file_reads_back_as_the_same_rows(tmp_path: Path) -> None:
    path = write_demo(tmp_path, seed=3)
    with path.open(encoding="utf-8", newline="") as file:
        rows = tuple(Row(**record) for record in csv.DictReader(file))
    assert rows == generate(3).rows
    truth = json.loads((tmp_path / TRUTH_FILE).read_text("utf-8"))
    assert [group["name"] for group in truth["groups"] if group["is_decoy"]] == ["spanish"]


def test_shape(planted: list[Demo]) -> None:
    for demo in planted:
        assert len(demo.rows) == N_ROWS
        assert {row.y_true for row in demo.rows} == set(CATEGORIES)
        normalised = {" ".join(row.text.lower().split()) for row in demo.rows}
        assert len(normalised) == N_ROWS
        assert sum(not group.is_decoy for group in demo.truth.groups) == 4


def test_overall_accuracy(planted: list[Demo], unplanted: list[Demo]) -> None:
    for demo in planted + unplanted:
        assert 0.82 <= 1 - error_rate(list(demo.rows)) <= 0.90


def test_group_error_rates_are_near_their_targets(planted: list[Demo]) -> None:
    default = planted[0]
    for group in default.truth.groups:
        # One file has only 120 rows per group, so chance alone moves a rate by several points.
        assert error_rate(group_rows(default, group.name)) == pytest.approx(
            group.error_rate, abs=0.12
        )
        # Over 20 seeds that noise mostly averages out, so the check can be much stricter.
        pooled = [row for demo in planted for row in group_rows(demo, group.name)]
        assert error_rate(pooled) == pytest.approx(group.error_rate, abs=0.04)


def test_the_decoy_is_like_ordinary_rows(planted: list[Demo]) -> None:
    for demo in planted:
        (decoy,) = [group for group in demo.truth.groups if group.is_decoy]
        assert decoy.error_rate == demo.truth.base_error_rate


def test_each_rule_picks_out_exactly_its_group(planted: list[Demo]) -> None:
    for demo in planted:
        columns = {
            "text": [row.text for row in demo.rows],
            "y_true": [row.y_true for row in demo.rows],
            "y_pred": [row.y_pred for row in demo.rows],
        }
        for group in demo.truth.groups:
            matched = matching_rows(parse_rule(group.rule, field_kinds(columns)), columns)
            ids = tuple(demo.rows[row].id for row in np.flatnonzero(matched).tolist())
            assert ids == group.row_ids, group.name


def test_planting_nothing_changes_only_the_mistakes(
    planted: list[Demo], unplanted: list[Demo]
) -> None:
    for with_patterns, without in zip(planted, unplanted, strict=True):
        assert [(r.id, r.text, r.y_true, r.channel) for r in with_patterns.rows] == [
            (r.id, r.text, r.y_true, r.channel) for r in without.rows
        ]
        assert not without.truth.planted
        assert {g.error_rate for g in without.truth.groups} == {without.truth.base_error_rate}
    for group in unplanted[0].truth.groups:
        pooled = [row for demo in unplanted for row in group_rows(demo, group.name)]
        assert error_rate(pooled) == pytest.approx(group.error_rate, abs=0.04)


def test_nothing_else_in_the_package_mentions_the_answer_key() -> None:
    package = Path(offdiagonal.__file__).parent
    offenders = [
        path.name
        for path in package.rglob("*.py")
        if path.name != "demo.py"
        and any(word in path.read_text("utf-8") for word in ("TRUTH_FILE", TRUTH_FILE, ".truth"))
    ]
    assert offenders == []

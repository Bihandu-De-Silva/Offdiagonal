from xml.etree import ElementTree

from bench.null_simulation import chart, p_values, simulate


def test_held_out_rows_prevent_false_alarms() -> None:
    """A small version of the saved run. The limits are loose, but the seed is fixed anyway."""
    results = simulate(datasets=300, seed=1)
    assert results["same_rows"]["share"] > 0.4
    assert results["held_out_rows"]["share"] < 0.08


def test_a_dataset_can_be_made_again() -> None:
    assert p_values(0, 7) == p_values(0, 7)
    assert p_values(0, 7) != p_values(0, 8)


def test_the_chart_shows_both_shares() -> None:
    results = {"datasets": 1000, "same_rows": {"share": 0.5}, "held_out_rows": {"share": 0.02}}
    text = " ".join(ElementTree.fromstring(chart(results)).itertext())  # noqa: S314
    assert "50.0%" in text
    assert "2.0%" in text

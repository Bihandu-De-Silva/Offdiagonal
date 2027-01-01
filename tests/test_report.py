"""Tests the report: what is in it, what is held back, and that data in it stays plain text."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from markdown_it import MarkdownIt
from mcp import Client

from offdiagonal.core.report import describe_rule, plain
from offdiagonal.core.store import Store
from offdiagonal.server.app import mcp

pytestmark = pytest.mark.anyio

SaveRun = Callable[[list[Any]], str]
ATTACK = "<img src=x onerror=alert(1)> [a](http://b.c) ![i](x) `c` **d** www.e.fr # g | h"


async def ask(tool: str, **arguments: object) -> dict[str, Any]:
    async with Client(mcp) as client:
        result = await client.call_tool(tool, arguments)
    assert not result.is_error, result.content
    assert result.structured_content is not None
    return result.structured_content


def text_has(value: str) -> dict[str, object]:
    return {"field": "text", "op": "contains", "value": value}


@pytest.fixture
def run_id(store: Store, save_run: SaveRun) -> str:
    """Two halves of 100 rows. The 30 with "bad" are wrong, and one held-out row has "single"."""
    rows = [(n, 0, "a", "b" if n % 100 < 30 else "a", n >= 100, 0, "c|d") for n in range(200)]
    run_id = save_run(rows)
    texts = [f"bad {ATTACK}" if n % 100 < 30 else "good word" for n in range(200)]
    texts[199] = "good single"
    store.save_rows(run_id, {**store.load_rows(run_id), "text": texts})
    return run_id


async def test_the_report_has_every_idea_with_its_result(store: Store, run_id: str) -> None:
    tests = [
        await ask("test_hypothesis", run_id=run_id, statement=word, rule=text_has(word))
        for word in ("bad", "good", "single")
    ]
    mode: dict[str, Any] = {"run_id": run_id, "severity": "high"}
    await ask("save_failure_mode", **mode, name="Bad words", test_id=tests[0]["test_id"])
    await ask("save_failure_mode", **mode, name="Only a guess")
    report = await ask("export_report", run_id=run_id)
    text = report["markdown"]
    assert Path(report["path"]) == store.run_folder(run_id) / "report.md"
    assert Path(report["path"]).read_text("utf-8") == text

    assert "3 ideas were tested, and 1 held up" in text
    found, rest = text.split("## Tested, but not supported")
    rejected, untested = rest.split("## Named, but never tested")
    assert "### Bad words" in found
    assert "30 of 30 matching rows (100.0%), against 0 of the other 70 (0.0%)" in found
    assert "severity high, a proposal, not confirmed" in found
    assert "after 3 tests" in found
    assert "### good" in rejected
    assert "Only a guess" in untested
    # A single held-out row matches this one, so its result would say whether it is wrong.
    single = rejected.split("### single")[1]
    assert "not shown" in single
    assert "Wrong:" not in single


async def test_text_from_the_data_stays_plain_text(run_id: str) -> None:
    await ask("test_hypothesis", run_id=run_id, statement=ATTACK, rule=text_has("bad"))
    await ask("test_hypothesis", run_id=run_id, statement="Cluster", rule=text_has(ATTACK))
    await ask("save_failure_mode", run_id=run_id, name=ATTACK, severity="low", notes=ATTACK)
    text = (await ask("export_report", run_id=run_id))["markdown"]
    html = MarkdownIt("gfm-like").render(text)
    assert not any(tag in html for tag in ("<img", "<a ", "<code"))
    assert html.count("&lt;img src=x onerror=alert(1)&gt; [a](http://b.c) ![i](x) `c` **d**") >= 4
    assert "<table>" in html  # the escaping is about the data only


async def test_row_text_can_be_kept_out(run_id: str, monkeypatch: pytest.MonkeyPatch) -> None:
    await ask("test_hypothesis", run_id=run_id, statement="An idea", rule=text_has("bad"))
    assert "onerror" in (await ask("export_report", run_id=run_id))["markdown"]
    monkeypatch.setenv("OFFDIAGONAL_SHARE_TEXT", "false")
    text = (await ask("export_report", run_id=run_id))["markdown"]
    assert "onerror" not in text
    assert "Example rows were left out" in text


async def test_a_run_without_tests_says_so(run_id: str) -> None:
    text = (await ask("export_report", run_id=run_id))["markdown"]
    assert "No idea has been tested yet" in text
    assert "Nothing has been tested yet." in text


async def test_a_long_report_is_cut_only_in_the_chat(store: Store, run_id: str) -> None:
    for n in range(150):
        store.record_test(run_id, "x" * 300, f'{{"field":"f{n}"}}', f"{n}", (50, 9, 50, 9), 0.5)
    with store.connect() as connection:
        rule = '{"field":"word_count","op":"lte","value":5}'
        connection.execute("UPDATE tests SET rule_json = ?", (rule,))
    report = await ask("export_report", run_id=run_id)
    assert len(report["markdown"]) == 40_000
    assert "first part" in report["summary"]
    assert "can't tell you" in Path(report["path"]).read_text("utf-8")


def test_a_rule_is_put_into_words() -> None:
    either = [text_has('say "hi"'), {"field": "meta.x", "op": "in", "value": ["a", "b"]}]
    rule = {"all": [{"field": "word_count", "op": "lte", "value": 5}, {"any": either}]}
    assert describe_rule(rule) == (
        'word_count is at most 5 and (text contains "say \\"hi\\"" or meta.x is one of "a", "b")'
    )


def test_ordinary_text_is_left_alone() -> None:
    assert plain("It's 5.5% (or more), see a-b/c: yes?") == "It's 5.5% (or more), see a-b/c: yes?"

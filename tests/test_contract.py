"""Checks that the server still speaks the messages the view is tested with.

The browser tests in view/e2e use a fake server that answers from contract.json. If the real one
changed and that file didn't, they would keep passing while the map is broken.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from mcp import Client
from mcp_types import TextContent

from offdiagonal.core.store import Store
from offdiagonal.server.app import mcp

pytestmark = pytest.mark.anyio

FILE = Path(__file__).parents[1] / "view" / "e2e" / "contract.json"
CONTRACT: dict[str, Any] = json.loads(FILE.read_text("utf-8"))


async def ask(tool: str, **arguments: object) -> dict[str, Any]:
    async with Client(mcp) as client:
        result = await client.call_tool(tool, arguments)
    assert not result.is_error, result.content
    assert result.structured_content is not None
    return result.structured_content


async def test_a_run_in_progress_is_described_as_the_view_expects(store: Store) -> None:
    run_id = store.create_run("Slow", "b.csv", "def", {}).run_id
    store.set_stage(run_id, "embedding", 0.1)
    async with Client(mcp) as client:
        opened = await client.call_tool("open_error_map", {"run_id": run_id})
        points = await client.call_tool("get_map_points", {"run_id": run_id})
    assert not opened.is_error  # or the chat app would not show the view at all
    assert (opened.structured_content or {})["run_id"] == run_id
    assert points.is_error
    (block,) = points.content
    assert isinstance(block, TextContent)
    assert block.text == CONTRACT["run_not_ready"]


async def test_the_server_accepts_and_answers_what_the_view_expects(
    save_run: Callable[[list[Any]], str],
) -> None:
    expected = CONTRACT["get_map_points"]
    names = expected["labels"]
    columns = ("x", "y", "y_true", "y_pred", "cluster")
    rows = [
        (x, y, names[true], names[pred], False, cluster, "words")
        for x, y, true, pred, cluster in zip(*(expected[name] for name in columns), strict=True)
    ]
    run_id = save_run(rows)

    points = await ask("get_map_points", run_id=run_id)
    assert points.keys() == expected.keys()
    for name in (*columns, "error"):  # the server sends errors first, so compare as sets
        assert sorted(points[name]) == sorted(expected[name])
    assert points["labels"] == names

    for region, n_rows in (("polygon", 3), ("cluster", 2)):
        saved = await ask("save_selection", run_id=run_id, region=CONTRACT[region])
        assert saved.keys() == CONTRACT["save_selection"].keys()
        assert saved["n_rows"] == n_rows

    expected = CONTRACT["get_map_state"]["failure_modes"][0]
    await ask(
        "save_failure_mode",
        run_id=run_id,
        **{name: expected[name] for name in ("name", "notes", "severity")},
    )
    (mode,) = (await ask("get_map_state", run_id=run_id))["failure_modes"]
    assert mode == {**expected, "mode_id": mode["mode_id"]}
    confirmed = await ask("confirm_failure_mode", mode_id=mode["mode_id"])
    assert confirmed == {**mode, "status": "confirmed"}

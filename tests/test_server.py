import os
import sys
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client

from offdiagonal.server.app import VIEW_URI, mcp

pytestmark = pytest.mark.anyio

SQUARE = {"kind": "polygon", "points": [[1024, 1024], [3072, 1024], [3072, 3072], [1024, 3072]]}
EVERYTHING = {"kind": "polygon", "points": [[0, 0], [4095, 0], [4095, 4095], [0, 4095]]}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(autouse=True)
def data_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("OFFDIAGONAL_HOME", str(tmp_path))
    return tmp_path


async def test_opening_the_map_points_the_host_at_an_html_view() -> None:
    async with Client(mcp) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        assert (tools["open_error_map"].meta or {})["ui"]["resourceUri"] == VIEW_URI
        assert (tools["save_selection"].meta or {})["ui"]["visibility"] == ["app"]

        view = (await client.read_resource(VIEW_URI)).contents[0]
        assert view.mime_type == "text/html;profile=mcp-app"

        opened = await client.call_tool("open_error_map", {})
        assert (opened.structured_content or {})["run_id"] == "demo"


async def test_a_selection_from_one_session_is_seen_by_another() -> None:
    async with Client(mcp) as view:
        saved = await view.call_tool("save_selection", {"run_id": "demo", "region": SQUARE})
    async with Client(mcp) as agent:
        described = await agent.call_tool("describe_selection", {})
    assert saved.structured_content
    assert 0 < saved.structured_content["n_rows"] < 500
    assert described.structured_content == saved.structured_content


async def test_latest_means_the_newest_selection() -> None:
    async with Client(mcp) as client:
        first = await client.call_tool("save_selection", {"run_id": "demo", "region": SQUARE})
        second = await client.call_tool("save_selection", {"run_id": "demo", "region": EVERYTHING})
        latest = await client.call_tool("describe_selection", {})
        assert latest.structured_content == second.structured_content
        by_id = await client.call_tool("describe_selection", {"selection_id": "sel_1"})
        assert by_id.structured_content == first.structured_content


@pytest.mark.parametrize(
    ("tool", "arguments", "code"),
    [
        ("describe_selection", {}, "NOT_FOUND"),
        ("open_error_map", {"run_id": "nope"}, "NOT_FOUND"),
        (
            "save_selection",
            {"run_id": "demo", "region": {"kind": "polygon", "points": [[0, 0], [1, 0], [0, 1]]}},
            "EMPTY_SELECTION",
        ),
    ],
)
async def test_errors_say_what_went_wrong(
    tool: str, arguments: dict[str, object], code: str
) -> None:
    async with Client(mcp) as client:
        result = await client.call_tool(tool, arguments)
    assert result.is_error
    assert code in str(result.content)


async def test_a_host_that_cannot_ask_gets_a_proposal() -> None:
    async with Client(mcp) as client:
        saved = await client.call_tool("save_failure_mode", {"name": "Short tickets"})
        report = await client.call_tool("report_host", {})
    assert saved.structured_content == {"name": "Short tickets", "status": "proposed"}
    assert (report.structured_content or {})["declares_elicitation"] is False


@pytest.mark.parametrize("mode", ["legacy", "auto"])
async def test_serve_speaks_the_old_and_new_protocol_over_stdio(mode: str, tmp_path: Path) -> None:
    server = StdioServerParameters(
        command=sys.executable,
        args=["-c", "from offdiagonal.cli import main; main(['serve'])"],
        env={**os.environ, "OFFDIAGONAL_HOME": str(tmp_path)},
    )
    async with Client(stdio_client(server), mode=mode) as client:
        report = await client.call_tool("report_host", {})
    expected = "2025-11-25" if mode == "legacy" else "2026-07-28"
    assert (report.structured_content or {})["protocol_version"] == expected

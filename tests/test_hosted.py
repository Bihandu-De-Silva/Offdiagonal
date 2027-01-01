"""The public demo: no files, and nothing of one visitor reaches another."""

import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Generator
from datetime import timedelta
from pathlib import Path
from typing import Any

import anyio
import numpy as np
import pytest
from mcp import Client
from mcp.client import ClientRequestContext
from mcp.server.mcpserver import MCPServer
from mcp.shared.exceptions import MCPError
from mcp_types import ElicitRequestParams, ElicitResult

from offdiagonal import cli, runs
from offdiagonal.core.split import split_rows
from offdiagonal.core.store import Split, Store
from offdiagonal.demo import queue_demo_run
from offdiagonal.server.app import VIEW_URI
from offdiagonal.server.host import PUBLIC_DEMO
from offdiagonal.server.hosted import (
    DemoLimits,
    FrontDoor,
    RateLimit,
    create_server,
    delete_old_demos,
)

pytestmark = pytest.mark.anyio

TOOLS = {
    *("start_demo", "get_run", "open_error_map", "select_rows", "describe_selection"),
    *("test_hypothesis", "save_failure_mode", "export_report"),
    *("get_map_points", "get_map_state", "save_selection", "confirm_failure_mode"),
}
EVERYWHERE = {"kind": "polygon", "points": [[0, 0], [4095, 0], [4095, 4095], [0, 4095]]}
SHORT = {"field": "word_count", "op": "lte", "value": 5}


@pytest.fixture(scope="module")
def template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A data folder with the finished demo, made without the slow worker."""
    folder = tmp_path_factory.mktemp("template")
    store = Store(folder)
    run_id = queue_demo_run(store).run_id
    rows = store.load_rows(run_id)
    wrong = np.array(rows["y_true"]) != np.array(rows["y_pred"])
    n_rows = len(wrong)
    store.save_split(run_id, Split(0, split_rows(rows["text"], wrong, 0)))
    places = np.random.default_rng(0).integers(0, 4096, (n_rows, 2)).astype(np.uint16)
    store.save_arrays(run_id, "coords", {"xy": places})
    names = ["even", "odd"] * (n_rows // 2)
    store.save_rows(run_id, {**rows, "cluster": [0, 1] * (n_rows // 2), "cluster_name": names})
    store.finish_run(run_id, n_rows, int(wrong.sum()))
    return folder


@pytest.fixture
def visitors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Store:
    """Where the demos of the visitors are, with the settings that serve_demo makes."""

    def start_nothing(*_: object) -> None:
        raise AssertionError("the public demo must not start a process")

    monkeypatch.setattr(runs, "_start_worker", start_nothing)
    monkeypatch.setenv("OFFDIAGONAL_HOME", str(tmp_path / "visitors"))
    monkeypatch.setenv(PUBLIC_DEMO, "1")
    return Store()


@pytest.fixture
def server(template: Path, visitors: Store) -> MCPServer[Any]:
    return create_server(template, DemoLimits())


async def ask(client: Client, tool: str, **arguments: object) -> dict[str, Any]:
    result = await client.call_tool(tool, arguments)
    assert not result.is_error, result.content
    return result.structured_content or {}


async def use_everything(client: Client, run_id: str, mark: str) -> dict[str, str]:
    """Go through the whole demo as a visitor, leaving a mark. Returns the IDs that were made."""
    await ask(client, "open_error_map", run_id=run_id)
    await ask(client, "get_map_points", run_id=run_id)
    drawn = await ask(client, "save_selection", run_id=run_id, region=EVERYWHERE)
    await ask(client, "select_rows", run_id=run_id, rule=SHORT)
    await ask(client, "describe_selection", run_id=run_id)
    tested = await ask(client, "test_hypothesis", run_id=run_id, statement=mark, rule=SHORT)
    test_id = tested["test_id"]
    saved = await ask(
        client,
        "save_failure_mode",
        **{"run_id": run_id, "name": mark, "notes": mark, "severity": "low", "test_id": test_id},
    )
    mode_id = saved["failure_mode"]["mode_id"]
    await ask(client, "confirm_failure_mode", mode_id=mode_id)
    assert mark in str(await ask(client, "get_run", run_id=run_id))
    assert mark in str(await ask(client, "get_map_state", run_id=run_id))
    assert mark in str(await ask(client, "export_report", run_id=run_id))
    return {
        "run_id": run_id,
        "selection_id": drawn["selection_id"],
        "test_id": test_id,
        "mode_id": mode_id,
    }


# "No tool on the hosted version can read a file"


async def test_there_is_a_fixed_list_of_tools_and_none_takes_a_file(
    server: MCPServer[Any],
) -> None:
    async with Client(server) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        resources = (await client.list_resources()).resources
        assert not (await client.list_resource_templates()).resource_templates
    assert set(tools) == TOOLS
    assert [str(resource.uri) for resource in resources] == [VIEW_URI]
    parameters = {name for tool in tools.values() for name in tool.input_schema["properties"]}
    assert parameters == {
        *("run_id", "cluster_id", "rule", "region", "cursor", "selection_id", "examples"),
        *("statement", "name", "severity", "test_id", "notes", "mode_id"),
    }


class Watcher:
    """Notes every file that Python opens. Such a hook can't be removed, only told to stop."""

    def __init__(self) -> None:
        self.on = False
        self.opened: set[str] = set()
        sys.addaudithook(self._note)

    def _note(self, event: str, arguments: tuple[Any, ...]) -> None:
        if self.on and event in ("open", "sqlite3.connect", "os.listdir", "os.scandir"):
            self.opened.add(os.fsdecode(arguments[0]) if arguments[0] else "")


async def test_no_input_makes_a_tool_open_another_file(
    server: MCPServer[Any], template: Path, visitors: Store, tmp_path: Path
) -> None:
    secret = tmp_path / "secret.csv"
    secret.write_text("text,y_true,y_pred\nsecret,a,b\n")
    watcher = Watcher()
    async with Client(server) as client:
        run_id = (await ask(client, "start_demo"))["run_id"]
        await use_everything(client, run_id, "first")  # loads what Python loads only once
        watcher.on = True
        await ask(client, "start_demo")
        await use_everything(client, run_id, "second")
        for tool in (await client.list_tools()).tools:
            names = [
                name
                for name, schema in tool.input_schema["properties"].items()
                if "string" in json.dumps(schema)
            ]
            for name in names:
                for value in (str(secret), "../../../secret.csv", f"file://{secret}"):
                    given = {"run_id": run_id, "statement": "x", "name": "x", "severity": "low"}
                    allowed = {
                        k: v for k, v in given.items() if k in tool.input_schema["properties"]
                    }
                    result = await client.call_tool(tool.name, {**allowed, name: value})
                    assert "secret,a,b" not in result.model_dump_json()
        watcher.on = False
    ours = (str(visitors.folder), str(template))
    code = (sys.prefix, sys.base_prefix, str(Path(cli.__file__).parents[1]))
    assert any(path.startswith(ours[0]) for path in watcher.opened)  # so the watcher works
    assert {path for path in watcher.opened if not path.startswith((*ours, *code))} == set()


# "One visitor can't see another's selections"


async def test_visitors_get_a_demo_of_their_own(server: MCPServer[Any], visitors: Store) -> None:
    async with Client(server) as ada, Client(server) as ben:
        first = await use_everything(ada, (await ask(ada, "start_demo"))["run_id"], "Ada's idea")
        second = (await ask(ben, "start_demo"))["run_id"]
        assert second != first["run_id"]
        assert (await ask(ben, "get_map_state", run_id=second)) == {
            "failure_modes": [],
            "selection": None,
        }
        assert "nothing is selected" in str(
            (await ben.call_tool("describe_selection", {"run_id": second})).content
        )
        report = await ask(ben, "export_report", run_id=second)
        assert "Ada's idea" not in str(report)


async def test_no_answer_names_the_demo_of_someone_else(
    server: MCPServer[Any], visitors: Store
) -> None:
    async with Client(server) as ada, Client(server) as ben:
        theirs = await use_everything(ada, (await ask(ada, "start_demo"))["run_id"], "Ada's idea")
        own = (await ask(ben, "start_demo"))["run_id"]
        answers: list[str] = []
        for tool in (await ben.list_tools()).tools:
            fields = tool.input_schema["properties"]
            given: dict[str, Any] = {"run_id": own, "statement": "x", "name": "x"}
            given |= {"severity": "low", "region": EVERYWHERE, "rule": SHORT}
            given = {name: value for name, value in given.items() if name in fields}
            tries = [
                given,
                {},
                {**given, "run_id": "run_0000000000000000"},
                {**given, "run_id": ""},
            ]
            # The IDs of Ada's things, but used with Ben's own demo.
            tries += [{**given, name: value} for name, value in theirs.items() if name != "run_id"]
            for arguments in tries:
                if tool.name == "confirm_failure_mode" and arguments.get("mode_id"):
                    continue  # like a run ID, this one is a key: whoever has it may use it
                result = await ben.call_tool(tool.name, arguments)
                answers.append(result.model_dump_json())
    everything = "\n".join(answers)
    assert own in everything
    assert "Ada" not in everything
    for name, value in theirs.items():
        # An answer may repeat the ID that was asked for, but it must not add another.
        if name in ("run_id", "mode_id"):
            assert value not in everything, name


async def test_a_demo_that_is_gone_gets_an_answer_that_helps(server: MCPServer[Any]) -> None:
    async with Client(server) as client:
        result = await client.call_tool("open_error_map", {"run_id": "run_0000000000000000"})
    assert "Begin again with start_demo" in str(result.content)


async def test_the_answers_fit_a_server_on_the_web(
    server: MCPServer[Any], visitors: Store, template: Path
) -> None:
    async with Client(server) as client:
        run_id = (await ask(client, "start_demo"))["run_id"]
        report = await client.call_tool("export_report", {"run_id": run_id})
        tools = (await client.list_tools()).model_dump_json()
        instructions = client.instructions or ""
    assert set(report.structured_content or {}) == {"summary", "markdown"}
    assert str(visitors.folder) not in report.model_dump_json()
    for text in (tools, instructions):
        assert "load_predictions" not in text
    named = set(re.findall(r"\b(?:[a-z]+_)+[a-z]+\b", instructions))
    assert named - TOOLS == {"run_id"}


# Deleting and limits


async def test_old_demos_are_deleted_with_everything_in_them(
    server: MCPServer[Any], visitors: Store
) -> None:
    async with Client(server) as client:
        old = (await ask(client, "start_demo"))["run_id"]
        await use_everything(client, old, "Ada's idea")
        time.sleep(0.05)
        new = (await ask(client, "start_demo"))["run_id"]
        with visitors.connect() as connection:
            connection.execute(
                "UPDATE runs SET created_at = '2026-01-01T00:00:00+00:00' WHERE run_id = ?", (old,)
            )
        delete_old_demos(visitors, timedelta(hours=2))
        assert [run.run_id for run in visitors.list_runs()] == [new]
        assert not visitors.run_folder(old).exists()
        with visitors.connect() as connection:
            for table in ("selections", "tests", "failure_modes"):
                count = f"SELECT COUNT(*) FROM {table}"  # noqa: S608 - fixed names
                assert connection.execute(count).fetchone()[0] == 0
        assert (await client.call_tool("get_run", {"run_id": old})).is_error


async def test_the_server_deletes_by_itself(template: Path, visitors: Store) -> None:
    limits = DemoLimits(lifetime=timedelta(seconds=0.2), seconds_between_cleanups=0.05)
    async with Client(create_server(template, limits)) as client:
        await ask(client, "start_demo")
        deadline = time.monotonic() + 10
        while visitors.list_runs():
            assert time.monotonic() < deadline
            await anyio.sleep(0.05)


async def test_each_limit_refuses_with_a_reason(template: Path, visitors: Store) -> None:
    async with Client(create_server(template, DemoLimits(demos=1))) as client:
        await ask(client, "start_demo")
        assert "BUSY" in str((await client.call_tool("start_demo", {})).content)
    async with Client(create_server(template, DemoLimits(new_demos_per_minute=1))) as client:
        run_id = (await ask(client, "start_demo"))["run_id"]
        with pytest.raises(MCPError, match="Many people"):
            await client.call_tool("start_demo", {})
    async with Client(create_server(template, DemoLimits(calls_per_minute=2, saves=1))) as client:
        await ask(client, "save_selection", run_id=run_id, region=EVERYWHERE)
        with pytest.raises(MCPError, match="reached its limit"):
            await client.call_tool("save_selection", {"run_id": run_id, "region": EVERYWHERE})
        with pytest.raises(MCPError, match="Too many calls"):
            await client.call_tool("get_run", {"run_id": run_id})
        # Someone else's demo has a limit of its own.
        assert (await client.call_tool("get_run", {"run_id": "run_0000000000000000"})).is_error


def test_a_rate_limit_forgets_old_events_and_old_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 1_000.0
    monkeypatch.setattr("offdiagonal.server.hosted.time.monotonic", lambda: now)
    limit = RateLimit(2, 60)
    assert [limit.allow("a") for _ in range(3)] == [True, True, False]
    assert limit.allow("b")
    now += 61
    assert limit.allow("c")
    assert set(limit._times) == {"c"}  # pyright: ignore[reportPrivateUsage]
    assert limit.allow("a")


# The real thing, over HTTP


@pytest.fixture(scope="module")
def address(template: Path, tmp_path_factory: pytest.TempPathFactory) -> Generator[str]:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    temporary = tmp_path_factory.mktemp("temporary")
    environment = {**os.environ, "OFFDIAGONAL_HOME": str(template), "TMPDIR": str(temporary)}
    environment["OFFDIAGONAL_ROOTS"] = str(template)  # has to be ignored
    command = "from offdiagonal.cli import main; raise SystemExit(main())"
    process = subprocess.Popen(  # noqa: S603 - our own server
        [sys.executable, "-c", command, "serve-demo", "--port", str(port)],
        env=environment,
        stderr=subprocess.PIPE,
        text=True,
    )
    url = f"http://localhost:{port}"
    deadline = time.monotonic() + 30
    while True:
        try:
            with urllib.request.urlopen(f"{url}/health") as answer:  # noqa: S310
                assert answer.read() == b"ok"
            break
        except urllib.error.URLError:
            assert process.poll() is None, process.communicate()
            assert time.monotonic() < deadline
            time.sleep(0.1)
    yield url
    if sys.platform != "win32":
        assert list(temporary.iterdir())
        process.send_signal(signal.SIGTERM)
        _, log = process.communicate(timeout=20)
        assert list(temporary.iterdir()) == []  # what visitors did is gone
        assert "Traceback" not in log
        assert "Ada" not in log
    process.kill()
    process.wait()


async def accept(context: ClientRequestContext, params: ElicitRequestParams) -> ElicitResult:
    return ElicitResult(action="accept", content={"name": "Named in a form", "decision": "confirm"})


@pytest.mark.parametrize("mode", ["legacy", "auto"])
async def test_both_protocols_work_over_http(address: str, mode: Any) -> None:
    async with Client(f"{address}/mcp", mode=mode) as ada, Client(f"{address}/mcp") as ben:
        run_id = (await ask(ada, "start_demo"))["run_id"]
        await use_everything(ada, run_id, "Ada's idea")
        other = (await ask(ben, "start_demo"))["run_id"]
        assert "Ada's idea" not in str(await ask(ben, "get_run", run_id=other))
    # A chat app may come back with another connection, also in the middle of a chat.
    async with Client(f"{address}/mcp", mode=mode, elicitation_callback=accept) as again:
        assert (await ask(again, "get_map_state", run_id=run_id))["selection"]
        saved = await ask(again, "save_failure_mode", run_id=run_id, name="Form", severity="low")
        assert saved["failure_mode"]["name"] == "Named in a form"
        assert saved["status"] == "confirmed"


def fetch(url: str, headers: dict[str, str], body: bytes | None = None) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(  # noqa: S310
            urllib.request.Request(url, body, headers)  # noqa: S310
        ) as answer:
            return answer.status, answer.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()


def test_the_front_door(address: str) -> None:
    status, text = fetch(address, {})
    assert status == 200
    assert "https://localhost/mcp" in text
    json_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    message = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}).encode()
    # DNS rebinding: a page whose name suddenly leads here, and a page that calls from elsewhere.
    foreign = {**json_headers, "Host": "attacker.example"}
    assert fetch(f"{address}/mcp", foreign, message)[0] == 421
    page = {**json_headers, "Origin": "https://attacker.example"}
    assert fetch(f"{address}/mcp", page, message)[0] == 403
    claude = {**json_headers, "Origin": "https://claude.ai"}
    assert fetch(f"{address}/mcp", claude, message)[0] not in (403, 421)
    assert fetch(f"{address}/mcp", json_headers, b"x" * 70_000)[0] == 413


def test_too_many_requests_are_refused_before_the_server_sees_them() -> None:
    reached: list[str] = []
    statuses: list[int] = []

    async def app(scope: Any, receive: Any, send: Any) -> None:
        reached.append(scope["path"])

    async def send(message: Any) -> None:
        if message["type"] == "http.response.start":
            statuses.append(message["status"])

    async def receive() -> Any:
        return {"type": "http.request"}

    async def visit() -> None:
        door = FrontDoor(app, "x", DemoLimits(requests_per_minute=2))
        for path in ("/mcp", "/mcp", "/mcp", "/health"):
            scope: dict[str, Any] = {"type": "http", "path": path, "headers": [], "method": "GET"}
            await door(scope, receive, send)

    anyio.run(visit)
    assert reached == ["/mcp", "/mcp"]
    assert statuses == [429, 200]


def test_without_a_finished_demo_nothing_is_served(
    store: Store, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["serve-demo"]) == 1
    assert "Run `offdiagonal demo` first" in capsys.readouterr().err

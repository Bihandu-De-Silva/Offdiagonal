"""Loading a file from the chat, with the real worker.

A chat app either asks about the run ID again and again, or gets a task of the protocol. The tests
that use `chat` run both ways, because both must lead to the same.
"""

import csv
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest
from mcp import Client
from mcp_types import CallToolResult

from offdiagonal import runs
from offdiagonal.core.store import Store
from offdiagonal.server.app import mcp
from tests.tasks_client import TaskHandle, TasksClient

pytestmark = pytest.mark.anyio


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An allowed folder, beside the data folder."""
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setenv("OFFDIAGONAL_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OFFDIAGONAL_ROOTS", str(allowed))
    return allowed


def no_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    def start_nothing(*_: object) -> None:
        pass

    monkeypatch.setattr(runs, "_start_worker", start_nothing)


def write(path: Path, rows: list[tuple[str, str, str]], header: str = "text,y_true,y_pred") -> Path:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header.split(","))
        writer.writerows(rows)
    return path


def tickets(n_rows: int) -> list[tuple[str, str, str]]:
    # Few different words, so that the map is drawn quickly.
    return [(f"ticket {n % 9} about {n}", "a", "b" if n % 5 == 0 else "a") for n in range(n_rows)]


async def call(tool: str, **arguments: object) -> CallToolResult:
    async with Client(mcp) as client:
        return await client.call_tool(tool, arguments)


async def answer(tool: str, **arguments: object) -> dict[str, Any]:
    result = await call(tool, **arguments)
    assert not result.is_error, result.content
    assert result.structured_content is not None
    return result.structured_content


async def finished(run_id: str) -> dict[str, Any]:
    deadline = time.monotonic() + 120
    while (report := await answer("get_run", run_id=run_id))["runs"][0]["status"] in (
        "queued",
        "running",
    ):
        assert time.monotonic() < deadline
        time.sleep(0.1)
    return report


class Chat:
    """Loads files in one of the two ways."""

    def __init__(self, tasks: bool) -> None:
        self.tasks = tasks

    async def start(self, **arguments: object) -> str:
        """Returns at once with the run ID, which is also the ID of the task."""
        if not self.tasks:
            return (await answer("load_predictions", **arguments))["run_id"]
        async with Client(mcp, extensions=[TasksClient()]) as client:
            result: object = await client.session.call_tool(
                "load_predictions", arguments, allow_claimed=True
            )
        if isinstance(result, TaskHandle):
            return result.task_id
        assert isinstance(result, CallToolResult)
        assert result.structured_content, result.content
        return result.structured_content["run_id"]

    async def load(self, **arguments: object) -> tuple[dict[str, Any], str]:
        """Waits for the end. Returns what the tool said, and why it failed, if it did."""
        if not self.tasks:
            loaded = await answer("load_predictions", **arguments)
            report = await finished(loaded["run_id"])
            failed = report["runs"][0]["status"] != "ready"
            return loaded, report["summary"] if failed else ""
        waiting = TasksClient()
        async with Client(mcp, extensions=[waiting]) as client:
            result = await client.call_tool("load_predictions", arguments)
        if result.is_error:
            return {"run_id": waiting.seen[0]["taskId"]}, str(result.content)
        assert result.structured_content
        return result.structured_content, ""


@pytest.fixture(params=["run ID", "task"])
def chat(request: pytest.FixtureRequest) -> Chat:
    return Chat(tasks=request.param == "task")


async def test_a_file_goes_from_the_chat_to_a_described_selection(folder: Path, chat: Chat) -> None:
    rows = [*tickets(60), ("no label", "", "a")]
    write(folder / "mine.csv", rows, "message,label,y_pred")

    refused = await call("load_predictions", path="mine.csv")
    assert "COLUMNS_MISSING" in str(refused.content)
    assert "Suggested mapping" in str(refused.content)

    mapping = {"text": "message", "y_true": "label"}
    loaded, problem = await chat.load(path="mine.csv", columns=mapping, name="My\nmodel")
    assert problem == ""
    run_id = loaded["run_id"]
    assert loaded["name"] == "My model"
    assert loaded["columns"] == {**mapping, "y_pred": "y_pred"}

    assert loaded["other_columns"] == []

    report = await answer("get_run", run_id=run_id)
    assert report["runs"][0]["status"] == "ready", report
    assert report["accuracy"] == 0.8
    assert any("Left out 1 row" in warning for warning in report["warnings"])
    assert not list((Store().run_folder(run_id)).glob("source.*"))

    square = [[0, 0], [4095, 0], [4095, 4095], [0, 4095]]
    region = {"kind": "polygon", "points": square}
    saved = await answer("save_selection", run_id=run_id, region=region)
    assert (await answer("describe_selection", run_id=run_id))["inside"]["n_rows"] == saved[
        "n_rows"
    ]


async def test_a_problem_found_later_reaches_the_agent(folder: Path, chat: Chat) -> None:
    write(folder / "perfect.csv", [("text", "a", "a")] * 5)
    loaded, problem = await chat.load(path="perfect.csv")
    run_id = loaded["run_id"]
    assert "y_pred isn't a copy of y_true" in problem
    assert "worker.log" in problem
    failed = await call("open_error_map", run_id=run_id)
    assert "RUN_FAILED" in str(failed.content)
    # A run that failed is not used again.
    assert await chat.start(path="perfect.csv") != run_id


async def test_the_other_columns_are_named(folder: Path, chat: Chat) -> None:
    rows = [f"ticket {n % 9} about {n},a,{'ab'[n % 5 == 0]},{n % 3}" for n in range(30)]
    (folder / "more.csv").write_text("\n".join(["text,y_true,y_pred,the topic", *rows]))
    loaded, _ = await chat.load(path="more.csv")
    assert loaded["other_columns"] == ["the topic"]


async def test_warnings_do_not_name_labels_of_held_out_rows(folder: Path) -> None:
    rows = tickets(60)
    rows += [(f"odd {n}", f"token{n}", f"TOKEN{n}") for n in range(4)]
    write(folder / "mine.csv", rows)
    run_id = (await answer("load_predictions", path="mine.csv"))["run_id"]
    warnings = str((await finished(run_id))["warnings"])
    store = Store()
    held_out = store.load_split(run_id).confirm
    labels = store.load_rows(run_id, ("y_true",))["y_true"]
    odd = {label: bool(held_out[n]) for n, label in enumerate(labels) if "token" in label}
    assert set(odd.values()) == {True, False}
    for label, hidden in odd.items():
        assert (label in warnings) is not hidden
        assert (label.upper() in warnings) is not hidden


async def test_the_same_file_and_settings_give_the_same_run(
    folder: Path, chat: Chat, monkeypatch: pytest.MonkeyPatch
) -> None:
    no_worker(monkeypatch)
    write(folder / "mine.csv", tickets(20))
    write(folder / "copy.csv", tickets(20))
    write(folder / "other.csv", tickets(21))
    first = await chat.start(path="mine.csv")
    assert await chat.start(path="copy.csv", columns={"text": "text"}) == first
    again = await answer("load_predictions", path="copy.csv")
    assert "already being loaded" in again["summary"]
    Store().finish_run(first, 20, 4)
    ready = await answer("load_predictions", path="mine.csv")
    assert (ready["run_id"], ready["status"]) == (first, "ready")
    assert await chat.start(path="mine.csv") == first

    assert await chat.start(path="other.csv") != first
    swapped = {"y_true": "y_pred", "y_pred": "y_true"}
    assert await chat.start(path="mine.csv", columns=swapped) != first


@pytest.mark.parametrize("kind", ["csv", "parquet"])
async def test_a_file_of_50_000_rows_is_accepted_within_a_second(
    folder: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    no_worker(monkeypatch)
    rows = [
        (f"{n} {'a longer text ' * 20}", "a", "b" if n % 5 == 0 else "a") for n in range(50_000)
    ]
    path = write(folder / "big.csv", rows)
    if kind == "parquet":
        import pyarrow.csv

        table: Any = pyarrow.csv.read_csv(path)  # pyright: ignore
        path = folder / "big.parquet"
        pq.write_table(table, path)  # pyright: ignore[reportUnknownMemberType]
    async with Client(mcp) as client:
        started = time.monotonic()
        result = await client.call_tool("load_predictions", {"path": str(path)})
        assert time.monotonic() - started < 1
    assert not result.is_error


async def test_only_the_demo_loads_without_an_allowed_folder(
    folder: Path, chat: Chat, monkeypatch: pytest.MonkeyPatch
) -> None:
    no_worker(monkeypatch)
    path = write(folder / "mine.csv", tickets(20))
    monkeypatch.delenv("OFFDIAGONAL_ROOTS")
    refused = await call("load_predictions", path=str(path))
    assert "PATH_NOT_ALLOWED" in str(refused.content)
    assert Store().list_runs() == []
    demo = await chat.start(path="demo")
    assert Store().get_run(demo).name == "Demo tickets"
    assert await chat.start(path="Demo ") == demo


async def test_a_wrong_setting_is_reported_at_once(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OFFDIAGONAL_WORKER_TIMEOUT", "a while")
    write(folder / "mine.csv", tickets(20))
    result = await call("load_predictions", path="mine.csv")
    assert "OFFDIAGONAL_WORKER_TIMEOUT" in str(result.content)
    assert Store().list_runs() == []


# Starts a file loading and asks for a run, in a server that may not load the slow libraries.
LOAD_IN_A_SERVER = """
import sys
import anyio
from mcp import Client
from offdiagonal.core.logs import log_to_stderr
from offdiagonal.server.app import mcp

async def main():
    log_to_stderr()
    async with Client(mcp) as client:
        loaded = await client.call_tool("load_predictions", {"path": sys.argv[1]})
        assert not loaded.is_error, loaded.content
        run_id = loaded.structured_content["run_id"]
        while (await client.call_tool("get_map_points", {"run_id": run_id})).is_error:
            await anyio.sleep(0.1)
        await client.call_tool("load_predictions", {"path": sys.argv[1] + "/../../secret.csv"})
anyio.run(main)
assert not {"umap", "numba", "sklearn"} & set(sys.modules)
"""


def test_the_server_never_loads_the_slow_libraries_or_logs_a_path(folder: Path) -> None:
    path = write(folder / "mine.csv", tickets(30))
    result = subprocess.run(  # noqa: S603 - runs only the script above
        [sys.executable, "-c", LOAD_IN_A_SERVER, str(path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert str(folder.parent) not in result.stderr
    assert "secret" not in result.stderr


async def test_the_library_does_not_change_how_logs_are_written() -> None:
    """Its own setup would log every refusal at INFO, with the folders in it."""
    assert not any("Rich" in type(handler).__name__ for handler in logging.getLogger().handlers)

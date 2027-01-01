"""The tasks of the protocol. test_load_tool.py checks that they lead to the same as run IDs."""

import time
from pathlib import Path
from typing import Any

import pytest
from mcp import Client
from mcp.shared.exceptions import MCPError
from mcp_types import MISSING_REQUIRED_CLIENT_CAPABILITY, CallToolResult

from offdiagonal.core.store import WORKER_LOG, Store
from offdiagonal.server.app import mcp
from offdiagonal.server.tasks import EXTENSION_ID
from offdiagonal.server.tools_model import LoadReport
from tests.tasks_client import TaskHandle, TasksClient, ask

pytestmark = pytest.mark.anyio

METHODS = ["tasks/get", "tasks/update", "tasks/cancel"]


async def load_demo(client: Client) -> object:
    return await client.session.call_tool("load_predictions", {"path": "demo"}, allow_claimed=True)


async def start(client: Client) -> str:
    handle = await load_demo(client)
    assert isinstance(handle, TaskHandle)
    return handle.task_id


async def test_only_a_client_that_declares_tasks_gets_one(store: Store) -> None:
    async with Client(mcp, extensions=[TasksClient()]) as client:
        assert EXTENSION_ID in (client.server_capabilities.extensions or {})
        handle = await load_demo(client)
    assert isinstance(handle, TaskHandle)
    assert store.get_run(handle.task_id).status == "queued"
    async with Client(mcp) as client:
        plain = await client.call_tool("load_predictions", {"path": "demo"})
    assert (plain.structured_content or {})["run_id"] == handle.task_id


@pytest.mark.usefixtures("store")
async def test_the_older_protocol_never_gets_a_task() -> None:
    """It had another kind of tasks, with the same names."""
    async with Client(mcp, extensions=[TasksClient()], mode="legacy") as client:
        assert isinstance(result := await load_demo(client), CallToolResult)
        run_id = LoadReport.model_validate(result.structured_content).run_id
        for method in METHODS:
            with pytest.raises(MCPError, match="Method not found"):
                await ask(client.session, method, run_id)


async def test_a_client_that_does_not_declare_tasks_cannot_ask_about_them(store: Store) -> None:
    run_id = store.create_run("R", "a.csv", "abc", {}).run_id
    async with Client(mcp) as client:
        for method in METHODS:
            with pytest.raises(MCPError) as refused:
                await ask(client.session, method, run_id)
            assert refused.value.error.code == MISSING_REQUIRED_CLIENT_CAPABILITY
    assert store.get_run(run_id).status == "queued"


@pytest.mark.parametrize("task_id", ["run_0000000000000000", "../..", ""])
async def test_an_unknown_task_is_an_error_that_names_no_other_run(
    store: Store, task_id: str
) -> None:
    known = store.create_run("R", "a.csv", "abc", {}).run_id
    async with Client(mcp, extensions=[TasksClient()]) as client:
        for method in METHODS:
            with pytest.raises(MCPError) as refused:
                await ask(client.session, method, task_id)
            assert refused.value.error.code == -32602
            assert known not in str(refused.value.error)


async def test_the_fields_are_those_of_the_specification(store: Store) -> None:
    async with Client(mcp, extensions=[TasksClient()]) as client:
        task_id = await start(client)
        store.set_stage(task_id, "clustering", 0.2)
        task = await ask(client.session, "tasks/get", task_id)
        # In another session, as after a restart of the chat app.
        async with Client(mcp, extensions=[TasksClient()]) as other:
            assert await ask(other.session, "tasks/get", task_id) == task
        assert (await ask(client.session, "tasks/update", task_id))["resultType"] == "complete"
    run = store.get_run(task_id)
    del task["_meta"]
    assert task == {
        "resultType": "complete",
        "taskId": task_id,
        "status": "working",
        "statusMessage": f"The run is 20% done, now clustering. Its ID is {task_id}.",
        "createdAt": run.created_at,
        "lastUpdatedAt": run.heartbeat_at,
        "ttlMs": None,
        "pollIntervalMs": 2_000,
    }


async def test_a_waiting_run_can_be_cancelled(store: Store) -> None:
    async with Client(mcp, extensions=[TasksClient()]) as client:
        task_id = await start(client)
        assert (await ask(client.session, "tasks/cancel", task_id))["resultType"] == "complete"
        task = await ask(client.session, "tasks/get", task_id)
        assert task["status"] == "cancelled"
        assert "result" not in task
        # Nothing is left of the data, and loading it again starts over.
        assert not list(store.run_folder(task_id).glob("rows*"))
        assert await start(client) != task_id
        await ask(client.session, "tasks/cancel", task_id)  # again: changes nothing


async def test_a_finished_run_stays_finished(store: Store) -> None:
    async with Client(mcp, extensions=[TasksClient()]) as client:
        task_id = await start(client)
        store.finish_run(task_id, 3000, 400)
        await ask(client.session, "tasks/cancel", task_id)
        task: dict[str, Any] = await ask(client.session, "tasks/get", task_id)
    assert task["status"] == "completed"
    assert task["result"]["structuredContent"]["status"] == "ready"
    assert task["result"]["structuredContent"]["other_columns"] == ["channel"]


async def test_cancelling_stops_the_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With a real one, which has to notice it and clean up."""
    monkeypatch.setenv("OFFDIAGONAL_HOME", str(tmp_path))
    store = Store()
    deadline = time.monotonic() + 60
    async with Client(mcp, extensions=[TasksClient()]) as client:
        task_id = await start(client)
        while store.get_run(task_id).status != "running":
            assert time.monotonic() < deadline
            time.sleep(0.05)
        await ask(client.session, "tasks/cancel", task_id)
        folder = store.run_folder(task_id)
        # The watcher removes the files only once the process that did the work is gone.
        while (left := [path.name for path in folder.iterdir()]) != [WORKER_LOG]:
            assert time.monotonic() < deadline, left
            time.sleep(0.1)
        assert (await ask(client.session, "tasks/get", task_id))["status"] == "cancelled"

"""A chat app that supports tasks, as far as the tests need one. The SDK has no such client yet."""

from collections.abc import Sequence
from typing import Any, Literal

import anyio
from mcp.client.extension import ClaimContext, ClientExtension, ResultClaim
from mcp_types import CallToolResult, Request, RequestParams, Result
from pydantic import ConfigDict

from offdiagonal.server.tasks import EXTENSION_ID


class TaskHandle(Result):
    result_type: Literal["task"] = "task"
    task_id: str
    status: str
    status_message: str
    created_at: str
    last_updated_at: str
    ttl_ms: int | None
    poll_interval_ms: int


class TaskAnswer(Result):
    model_config = ConfigDict(extra="allow")


class TaskParams(RequestParams):
    task_id: str


class TaskRequest(Request[TaskParams, str]):
    name_param = "taskId"


async def ask(session: Any, method: str, task_id: str) -> dict[str, Any]:
    request = TaskRequest(method=method, params=TaskParams(task_id=task_id))
    answer = await session.send_request(request, TaskAnswer)
    return answer.model_dump(by_alias=True, mode="json")


class TasksClient(ClientExtension):
    """Waits for a task as a chat app would, and hands the tool's result to the agent."""

    identifier = EXTENSION_ID

    def __init__(self) -> None:
        self.seen: list[dict[str, Any]] = []

    def claims(self) -> Sequence[ResultClaim[Any]]:
        return [ResultClaim(result_type="task", model=TaskHandle, resolve=self._wait)]

    async def _wait(self, handle: TaskHandle, ctx: ClaimContext) -> CallToolResult:
        self.seen.append(handle.model_dump(by_alias=True, mode="json"))
        with anyio.fail_after(120):
            while True:
                task = await ask(ctx.session, "tasks/get", handle.task_id)
                self.seen.append(task)
                if task["status"] == "completed":
                    return CallToolResult.model_validate(task["result"])
                assert task["status"] == "working", task
                await anyio.sleep(0.1)  # sooner than pollIntervalMs asks for, to save time

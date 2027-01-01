"""Tests what is kept: failure modes, and whether the user agreed to them."""

from collections.abc import Callable
from typing import Any

import pytest
from mcp import Client
from mcp.client import ClientRequestContext
from mcp.client.session import ElicitationFnT
from mcp_types import CallToolResult, ElicitRequestParams, ElicitResult

from offdiagonal.core.store import FailureMode, NameTakenError, NotFoundError, Store
from offdiagonal.server.app import mcp

pytestmark = pytest.mark.anyio

SaveRun = Callable[[list[Any]], str]


async def call(
    tool: str, form: ElicitationFnT | None = None, **arguments: object
) -> CallToolResult:
    async with Client(mcp, elicitation_callback=form) as client:
        return await client.call_tool(tool, arguments)


async def answer(
    tool: str, form: ElicitationFnT | None = None, **arguments: object
) -> dict[str, Any]:
    result = await call(tool, form, **arguments)
    assert not result.is_error, result.content
    assert result.structured_content is not None
    return result.structured_content


async def refusal(tool: str, form: ElicitationFnT | None = None, **arguments: object) -> str:
    result = await call(tool, form, **arguments)
    assert result.is_error
    return str(result.content)


class User:
    """Someone who answers the form, and remembers what it said."""

    def __init__(self, action: Any, **content: Any) -> None:
        self.action, self.content = action, content
        self.questions: list[Any] = []

    async def __call__(
        self, context: ClientRequestContext, params: ElicitRequestParams
    ) -> ElicitResult:
        self.questions.append(params)
        content = self.content if self.action == "accept" else None
        return ElicitResult(action=self.action, content=content)


@pytest.fixture
def run_id(store: Store, save_run: SaveRun) -> str:
    """100 held-out rows. All 30 with the word "bad" are wrong, and 10 of the others."""
    wrong = [n < 40 for n in range(100)]
    rows = [(n, 0, "a", "b" if wrong[n] else "a", True, 0, "c") for n in range(100)]
    rows += [(n, 9, "a", "ab"[n % 2], False, 0, "c") for n in range(20)]
    run_id = save_run(rows)
    texts = ["bad word" if n < 30 else "good word here" for n in range(100)]
    store.save_rows(run_id, {**store.load_rows(run_id), "text": texts + ["bad word"] * 20})
    return run_id


async def run_test(run_id: str, word: str) -> str:
    rule = {"field": "text", "op": "contains", "value": word}
    return (await answer("test_hypothesis", run_id=run_id, statement=word, rule=rule))["test_id"]


async def test_a_host_that_cannot_ask_gets_a_proposal(store: Store, run_id: str) -> None:
    saved = await answer(
        "save_failure_mode",
        run_id=run_id,
        name="Bad\u202e\nwords",
        severity="high",
        test_id=await run_test(run_id, "bad"),
        notes="line one\nline two",
    )
    mode = saved["failure_mode"]
    assert (saved["status"], mode["status"], mode["evidence"]) == (
        *("proposed", "proposed"),
        "supported",
    )
    assert (mode["name"], mode["notes"]) == ("Bad words", "line one line two")
    assert "Verified" in saved["summary"]
    assert "until the user confirms" in saved["summary"]
    assert [item.mode_id for item in store.list_failure_modes(run_id)] == [mode["mode_id"]]
    assert (await answer("get_run", run_id=run_id))["failure_modes"] == [mode]


@pytest.mark.parametrize("mode", ["legacy", "auto"])
async def test_a_user_who_accepts_the_form_confirms(run_id: str, mode: Any) -> None:
    user = User("accept", name="Bad words", decision="confirm")
    async with Client(mcp, elicitation_callback=user, mode=mode) as client:
        result = await client.call_tool(
            "save_failure_mode", {"run_id": run_id, "name": "Bad words", "severity": "low"}
        )
    assert (result.structured_content or {})["status"] == "confirmed"
    (question,) = user.questions
    assert "Unverified" in question.message
    assert question.requested_schema["properties"]["name"]["default"] == "Bad words"


async def test_a_user_can_edit_the_name_or_keep_a_proposal(run_id: str) -> None:
    arguments: dict[str, Any] = {"run_id": run_id, "name": "First", "severity": "low"}
    edited = User("accept", name=" Better\u200b \n name " + "x" * 200, decision="confirm")
    mode = (await answer("save_failure_mode", edited, **arguments))["failure_mode"]
    assert mode["name"].startswith("Better name xxx")
    assert len(mode["name"]) == 100
    kept = User("accept", name="", decision="keep_as_proposal")
    saved = await answer("save_failure_mode", kept, **arguments)
    assert (saved["status"], saved["failure_mode"]["name"]) == ("proposed", "First")


@pytest.mark.parametrize(("action", "said"), [("decline", "said no"), ("cancel", "closed")])
async def test_nothing_is_saved_without_a_yes(
    store: Store, run_id: str, action: str, said: str
) -> None:
    saved = await answer(
        "save_failure_mode", User(action), run_id=run_id, name="Bad words", severity="low"
    )
    assert (saved["status"], saved["failure_mode"]) == ("not_saved", None)
    assert said in saved["summary"]
    assert store.list_failure_modes(run_id) == []


async def test_an_unverified_mode_is_marked_as_unverified(store: Store, run_id: str) -> None:
    good = await run_test(run_id, "good")
    for test_id, evidence in ((None, "not_tested"), (good, "not_supported")):
        saved = await answer(
            "save_failure_mode",
            User("accept", name=evidence),  # agreeing to it doesn't make it verified
            **{"run_id": run_id, "name": "x", "severity": "low"},
            **({"test_id": test_id} if test_id else {}),
        )
        assert (saved["status"], saved["failure_mode"]["evidence"]) == ("confirmed", evidence)
        assert "Unverified" in saved["summary"]


async def test_a_mode_loses_its_mark_when_more_ideas_are_tested(store: Store, run_id: str) -> None:
    test = store.record_test(run_id, "Borderline", "{}", "sha", (50, 25, 50, 15), 0.03)
    await answer("save_failure_mode", run_id=run_id, name="B", severity="low", test_id=test.test_id)
    before = (await answer("get_map_state", run_id=run_id))["failure_modes"]
    store.record_test(run_id, "Another", "[]", "other", (50, 20, 50, 20), 0.5)
    after = (await answer("get_map_state", run_id=run_id))["failure_modes"]
    assert (before[0]["evidence"], after[0]["evidence"]) == ("supported", "not_supported")


async def test_mistakes_are_explained_before_the_user_is_asked(store: Store, run_id: str) -> None:
    user = User("accept", name="x")
    arguments: dict[str, Any] = {"run_id": run_id, "severity": "low"}
    assert "INVALID_NAME" in await refusal("save_failure_mode", user, **arguments, name="\u200b ")
    message = await refusal(
        "save_failure_mode", user, **arguments, name="A", test_id="test_from_elsewhere"
    )
    assert "NOT_FOUND: this run has no such test" in message
    store.save_failure_mode(run_id, None, "Taken", "", "low", "confirmed")
    assert "NAME_TAKEN" in await refusal("save_failure_mode", user, **arguments, name="Taken")
    assert user.questions == []
    taken = User("accept", name="Taken")
    assert "NAME_TAKEN" in await refusal("save_failure_mode", taken, **arguments, name="Free")


async def test_the_button_on_the_map_confirms_only_what_it_shows(store: Store, run_id: str) -> None:
    arguments: dict[str, Any] = {"run_id": run_id, "name": "Bad words", "severity": "low"}
    first = (await answer("save_failure_mode", **arguments))["failure_mode"]["mode_id"]
    second = (await answer("save_failure_mode", **arguments, notes="new"))["failure_mode"]
    assert "replaced" in await refusal("confirm_failure_mode", mode_id=first)
    confirmed = await answer("confirm_failure_mode", mode_id=second["mode_id"])
    assert confirmed == {**second, "status": "confirmed"}
    assert await answer("confirm_failure_mode", mode_id=second["mode_id"]) == confirmed
    state = await answer("get_map_state", run_id=run_id)
    assert state["failure_modes"] == [confirmed]


def test_the_store_keeps_modes_with_their_run(store: Store) -> None:
    run_id, other = (store.create_run("R", "a.csv", "abc", {}).run_id for _ in range(2))
    test = store.record_test(run_id, "Idea", "{}", "sha", (1, 1, 1, 0), 0.5)

    def save(run: str, name: str, status: Any = "proposed") -> FailureMode:
        return store.save_failure_mode(run, test.test_id, name, "", "low", status)

    with pytest.raises(NotFoundError):
        save(other, "A")  # the test belongs to the first run
    with pytest.raises(NotFoundError):
        save("run_0000000000000000", "A")
    confirmed = save(run_id, "A", "confirmed")
    with pytest.raises(NameTakenError):
        save(run_id, "A")
    assert store.list_failure_modes(run_id) == [confirmed]
    store.delete_run(run_id)  # a mode points to a test, and both have to go
    with pytest.raises(NotFoundError):
        store.confirm_failure_mode(confirmed.mode_id)

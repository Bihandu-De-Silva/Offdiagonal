"""The tools that keep what was found (spec section 6.2). app.py registers them.

A failure mode has two separate marks. `status` says whether the user agreed to it, and `evidence`
says what the held-out rows say. Neither may be mistaken for the other.
"""

from collections.abc import Mapping
from typing import Annotated, Any, Literal

from mcp.server.elicitation import AcceptedElicitation, ElicitationResult
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.resolve import Elicit, Resolve
from pydantic import BaseModel, Field, create_model

from offdiagonal.core.hypothesis import Result, judge_ledger
from offdiagonal.core.store import FailureMode, ModeStatus, NameTakenError, Severity, Store
from offdiagonal.core.text import clean
from offdiagonal.server.errors import find_ready_run, open_store, tool_error

MAX_NAME = 100
MAX_NOTES = 500
MAX_MODES_LISTED = 50
TESTS_TO_LIST = 5

Evidence = Literal["supported", "not_supported", "too_few_rows", "not_tested"]
EVIDENCE: dict[Evidence, str] = {
    "supported": "Verified: the held-out rows support it.",
    "not_supported": "Unverified: it was tested, and the held-out rows don't support it.",
    "too_few_rows": "Unverified: too few held-out rows match to tell.",
    "not_tested": "Unverified: it has not been tested on held-out rows.",
}

AnyContext = Context[Any]


class FailureModeReport(BaseModel):
    mode_id: str
    name: str
    notes: str
    severity: Severity
    status: ModeStatus = Field(description="confirmed: the user agreed. proposed: not yet")
    evidence: Evidence = Field(
        description="What the held-out rows say now. Anything but supported is unverified"
    )
    test_id: str | None


class SavedMode(BaseModel):
    summary: str
    status: Literal["confirmed", "proposed", "not_saved"]
    failure_mode: FailureModeReport | None = Field(description="Null if nothing was saved")


class Confirm(BaseModel):
    """The form a chat app shows, if it can ask the user something on behalf of a server."""

    name: str
    decision: Literal["confirm", "keep_as_proposal"] = "confirm"


def list_modes(store: Store, run_id: str) -> list[FailureModeReport]:
    """The newest failure modes, each with its verdict as things stand now."""
    verdicts = judge_ledger(store.list_tests(run_id))
    return [
        _report_mode(mode, verdicts)
        for mode in store.list_failure_modes(run_id)[-MAX_MODES_LISTED:]
    ]


def report_mode(store: Store, mode: FailureMode) -> FailureModeReport:
    return _report_mode(mode, judge_ledger(store.list_tests(mode.run_id)))


def _report_mode(mode: FailureMode, verdicts: Mapping[str, Result]) -> FailureModeReport:
    # The verdict isn't stored, because every further test raises the bar for the earlier ones.
    return FailureModeReport(
        mode_id=mode.mode_id,
        name=mode.name,
        notes=mode.notes,
        severity=mode.severity,
        status=mode.status,
        evidence=verdicts[mode.test_id].verdict if mode.test_id else "not_tested",
        test_id=mode.test_id,
    )


def can_ask(ctx: AnyContext) -> bool:
    """Whether the chat app can show the user a form. Claude Desktop can't, as of December 2026."""
    capabilities = ctx.client_capabilities
    asking = capabilities.elicitation if capabilities else None
    # An empty declaration means forms. One that names only `url` can open links, not forms.
    return asking is not None and (asking.form is not None or asking.url is None)


def ask_confirmation(
    run_id: str, name: str, test_id: str | None, ctx: AnyContext
) -> Elicit[Confirm] | Confirm:
    """Check the input before the user is bothered with it, then ask them if the app can."""
    store = open_store()
    evidence = _find_evidence(store, run_id, test_id)
    name = _check_name(store, run_id, name)
    if not can_ask(ctx):
        return Confirm(name=name, decision="keep_as_proposal")
    # The name is filled in, so that the user can accept it as it is or change it.
    form = create_model("Confirm", __base__=Confirm, name=(str, Field(default=name)))
    question = f"Save the failure mode '{name}'? {EVIDENCE[evidence]} You can change the name."
    return Elicit[Confirm](question, form)


def save_failure_mode(
    run_id: str,
    name: Annotated[str, Field(description="A short name, such as: Very short tickets")],
    severity: Annotated[Severity, Field(description="How much these mistakes matter")],
    answer: Annotated[ElicitationResult[Confirm], Resolve(ask_confirmation)],
    test_id: Annotated[
        str | None,
        Field(
            description="From test_hypothesis. Without it, the pattern is kept as unverified, so "
            "test it first if you can"
        ),
    ] = None,
    notes: Annotated[
        str, Field(description=f"Up to {MAX_NOTES} characters, such as a likely cause")
    ] = "",
) -> SavedMode:
    """Keep a pattern as a named failure mode, once the user agrees with the name.

    Only the user can confirm it: in a form if the chat app has one, or on the map. Until then it
    is a proposal. Saving again under the name of a proposal replaces it.
    """
    if not isinstance(answer, AcceptedElicitation):
        said = "said no" if answer.action == "decline" else "closed the question without an answer"
        return SavedMode(
            summary=f"Not saved: the user {said}. Don't save it again unless they ask for it.",
            status="not_saved",
            failure_mode=None,
        )
    store = open_store()
    _find_evidence(store, run_id, test_id)
    # An emptied field means that the user had no better name, since they did accept.
    chosen = _check_name(store, run_id, clean(answer.data.name, MAX_NAME) or name)
    status: ModeStatus = "confirmed" if answer.data.decision == "confirm" else "proposed"
    try:
        saved = store.save_failure_mode(
            run_id, test_id, chosen, clean(notes, MAX_NOTES), severity, status
        )
    except NameTakenError:
        raise _name_taken(chosen) from None
    mode = report_mode(store, saved)
    summary = f"Saved as '{mode.name}'. {EVIDENCE[mode.evidence]}"
    if status == "proposed":
        summary += (
            " It is a proposal until the user confirms it. If they see the large map, it is "
            "listed there with a Confirm button."
        )
    return SavedMode(summary=summary, status=status, failure_mode=mode)


def _find_evidence(store: Store, run_id: str, test_id: str | None) -> Evidence:
    find_ready_run(store, run_id)
    if test_id is None:
        return "not_tested"
    ledger = store.list_tests(run_id)
    if result := judge_ledger(ledger).get(test_id):
        return result.verdict
    known = ", ".join(test.test_id for test in ledger[-TESTS_TO_LIST:])
    hint = f"The latest are: {known}." if known else "Nothing was tested yet: use test_hypothesis."
    raise tool_error("NOT_FOUND", f"this run has no such test. {hint}")


def _check_name(store: Store, run_id: str, name: str) -> str:
    name = clean(name, MAX_NAME)
    if not name:
        raise tool_error("INVALID_NAME", "the name has no visible characters. Give another one.")
    taken = {mode.name for mode in store.list_failure_modes(run_id) if mode.status == "confirmed"}
    if name in taken:
        raise _name_taken(name)
    return name


def _name_taken(name: str) -> Exception:
    return tool_error(
        "NAME_TAKEN",
        f"the user already confirmed a failure mode called '{name}', and it can't be replaced. "
        "Use another name.",
    )

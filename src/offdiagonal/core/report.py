"""Writes what was found in a run as Markdown, for someone who wasn't in the chat (section 6.2).

Everything from the user's file and from the agent is escaped, so that it shows up as the plain
text it is: no links, no images, no HTML. Held-out rows appear only as counts.
"""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np

from offdiagonal import __version__
from offdiagonal.core.contrast import MIN_ROWS as MIN_ROWS_SHOWN
from offdiagonal.core.features import Rows, field_kinds, item_names
from offdiagonal.core.hypothesis import Result, judge_ledger
from offdiagonal.core.rules import matching_rows, parse_rule
from offdiagonal.core.selection import rows_in_region
from offdiagonal.core.stats import MIN_ROWS
from offdiagonal.core.store import FailureMode, LedgerTest, Run, Split
from offdiagonal.core.summary import summarise
from offdiagonal.core.text import clean

MAX_LINE = 600  # characters of one statement, note, warning or rule
MAX_EXAMPLE = 200
EXAMPLES = 3
CONFUSIONS = 5

# What Markdown, or a site that shows it, could turn into something else. The last three stop
# addresses from becoming links by themselves.
SPECIAL = re.compile(r"[\\`*_{}\[\]<>#|~$&!@]|:(?=//)|(?<=www)\.", re.IGNORECASE)

OPERATORS = {
    "eq": "is",
    "ne": "is not",
    "lt": "is below",
    "lte": "is at most",
    "gt": "is above",
    "gte": "is at least",
    "in": "is one of",
    "contains": "contains",
    "not_contains": "doesn't contain",
}


@dataclass(frozen=True)
class Findings:
    """What is stored about a run, and `xy`, the positions on the map."""

    run: Run
    rows: Rows
    split: Split
    xy: Any
    ledger: Sequence[LedgerTest]
    modes: Sequence[FailureMode]


def plain(text: str, limit: int = MAX_LINE) -> str:
    """One line of text that Markdown shows exactly as it is."""
    return SPECIAL.sub(r"\\\g<0>", clean(text, limit))


def write_report(findings: Findings, share_text: bool) -> str:
    """The whole report. `share_text` False leaves out the example rows."""
    results = judge_ledger(findings.ledger)
    supported = [t for t in findings.ledger if results[t.test_id].verdict == "supported"]
    others = [t for t in findings.ledger if results[t.test_id].verdict != "supported"]
    names: dict[str, list[FailureMode]] = {}
    for mode in findings.modes:
        names.setdefault(mode.test_id or "", []).append(mode)

    lines = _introduce(findings, len(supported))
    lines += ["", "## Supported by the held-out rows", ""]
    if not supported:
        lines.append("None of the tested ideas." if others else "Nothing has been tested yet.")
    for test in supported:
        modes = names.get(test.test_id, [])
        lines += _describe_test(findings, test, results[test.test_id], modes)
        if share_text:
            lines += _show_examples(findings, test)
        lines.append("")
    if others:
        lines += ["", "## Tested, but not supported", ""]
        lines.append(
            "These are listed because leaving them out would make the findings above look surer "
            "than they are. Not supported doesn't mean proven wrong."
        )
        lines.append("")
        for test in others:
            modes = names.get(test.test_id, [])
            lines += [*_describe_test(findings, test, results[test.test_id], modes), ""]
    if untested := names.get(""):
        lines += ["", "## Named, but never tested", ""]
        lines.append("Treat these as guesses. No held-out row was checked.")
        lines.append("")
        lines += [_describe_mode(mode) for mode in untested]
    lines += ["", *_explain_limits(findings, share_text)]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip() + "\n"


def _introduce(findings: Findings, n_supported: int) -> list[str]:
    run, confirm, n_tests = findings.run, findings.split.confirm, len(findings.ledger)
    n_rows, n_errors = run.n_rows or 0, run.n_errors or 0
    summary = summarise(findings.rows, confirm)
    today = datetime.now(UTC).date().isoformat()
    lines = [
        f"# Error analysis: {plain(run.name)}",
        "",
        f"A classifier got {n_errors:,} of {n_rows:,} {_items(findings.rows)} "
        f"wrong ({_percent(n_errors, n_rows)}). This report looks for patterns in those mistakes. "
        + (
            f"{_count(n_tests, 'idea')} {'was' if n_tests == 1 else 'were'} tested, and "
            f"{n_supported} held up."
            if n_tests
            else "No idea has been tested yet."
        ),
        "",
        "## Data",
        "",
        f"- File: {plain(run.source_name)} (SHA-256 starts with {run.source_sha256[:12]})",
        f"- Loaded on {run.created_at[:10]}. Report written on {today} (UTC) with Offdiagonal "
        f"{__version__}",
    ]
    lines += [f"- Note about the file: {plain(warning)}" for warning in run.warnings]
    if summary.confusions:
        lines += ["", "The most common mistakes, counted in the explore half (see below):", ""]
        lines += ["| True label | Predicted label | Rows |", "|---|---|---|"]
        lines += [
            f"| {plain(pair.y_true)} | {plain(pair.y_pred)} | {pair.n_rows:,} |"
            for pair in summary.confusions[:CONFUSIONS]
        ]
    n_confirm = int(confirm.sum())
    lines += [
        "",
        "## Method",
        "",
        f"The file was split in two. The **explore half** ({len(confirm) - n_confirm:,} rows) was "
        f"used to find patterns. The **confirm half** ({n_confirm:,} rows) was held back, and used "
        "only to test them. A pattern that is tested on the rows it was found in often "
        "looks real, even when it is chance.",
        "",
        "Each test asks whether the matching held-out rows are wrong more often than the other "
        "held-out rows (one-sided Fisher exact test). The p-values are corrected for the number of "
        f"ideas tested on this file, which is **{n_tests}** (Holm correction). An idea is "
        f"supported if at least {MIN_ROWS} held-out rows match and its corrected p-value is below "
        "0.05.",
    ]
    return lines


def _describe_test(
    findings: Findings, test: LedgerTest, result: Result, modes: Sequence[FailureMode]
) -> list[str]:
    title = " / ".join(plain(mode.name) for mode in modes) or plain(test.statement)
    lines = [f"### {title}", ""]
    if modes:
        lines.append(f"- Idea: {plain(test.statement)}")
    lines.append(f"- Which rows: {_describe_idea(findings, json.loads(test.rule_json))}")
    if min(test.n_in, test.n_out) < MIN_ROWS_SHOWN:
        # The counts would give away single held-out rows.
        lines.append(
            f"- Result: can't tell, because fewer than {MIN_ROWS_SHOWN} held-out rows are on one "
            "side. Their error rate is not shown."
        )
    else:
        rate_in, rate_out = _percent(test.err_in, test.n_in), _percent(test.err_out, test.n_out)
        verdict = {
            "supported": "supported",
            "not_supported": "not supported",
            "too_few_rows": f"can't tell, because fewer than {MIN_ROWS} held-out rows match",
        }[result.verdict]
        lines += [
            f"- Result: {verdict}",
            f"- Wrong: {test.err_in:,} of {test.n_in:,} matching rows ({rate_in}), against "
            f"{test.err_out:,} of the other {test.n_out:,} ({rate_out})",
            f"- Difference: {100 * result.difference:+.1f} percentage points (95% interval "
            f"{100 * result.low:+.1f} to {100 * result.high:+.1f}, not corrected)",
            f"- Share of all held-out errors: {result.coverage:.1%}",
            f"- Corrected p-value: {_p_value(result.p_adjusted)}, after "
            f"{_count(len(findings.ledger), 'test')}",
        ]
    lines += [_describe_mode(mode) for mode in modes]
    return lines


def _describe_mode(mode: FailureMode) -> str:
    agreed = "confirmed by the user" if mode.status == "confirmed" else "a proposal, not confirmed"
    notes = f". Notes: {plain(mode.notes)}" if mode.notes else ""
    return f"- Failure mode **{plain(mode.name)}**: severity {mode.severity}, {agreed}{notes}"


def _show_examples(findings: Findings, test: LedgerTest) -> list[str]:
    """A few errors from the explore half, always the same ones."""
    rows, idea = findings.rows, json.loads(test.rule_json)
    names = item_names(rows)
    if "kind" in idea:
        matched = rows_in_region(idea, rows, findings.xy)
    else:
        matched = matching_rows(parse_rule(idea, field_kinds(rows)), rows)
    errors = np.array(rows["y_true"]) != np.array(rows["y_pred"])
    order = np.random.default_rng(findings.split.seed).permutation(
        np.flatnonzero(matched & errors & ~findings.split.confirm)
    )
    if not order.size:
        return []
    return [
        "- Examples of errors, from the explore half:",
        *(
            f"  - “{plain(str(names[row]), MAX_EXAMPLE)}” (true: "
            f"{plain(rows['y_true'][row], 40)}, predicted: {plain(rows['y_pred'][row], 40)})"
            for row in order[:EXAMPLES].tolist()
        ),
    ]


def _explain_limits(findings: Findings, share_text: bool) -> list[str]:
    lines = [
        "## What this can't tell you",
        "",
        "- A supported idea is an association, not a cause.",
        "- An idea that is not supported may still be true. Small groups are hard to confirm.",
        f"- Every row counts as separate evidence. If {_items(findings.rows)} repeat, the results "
        "look surer than they are.",
        "- Each further test raises the bar, so testing more ideas can change the results above.",
        "- The count of ideas covers this loaded file only. Ideas tested on another copy of the "
        "data, or outside Offdiagonal, are not in it.",
    ]
    if not share_text:
        lines.append("- Example rows were left out, because sharing row text is turned off.")
    return lines


def _describe_idea(findings: Findings, idea: Mapping[str, Any]) -> str:
    match idea.get("kind"):
        case "polygon":
            return "a shape drawn on the map, so there is no rule that describes them"
        case "cluster":
            number = idea["cluster_id"]
            pairs = zip(findings.rows["cluster"], findings.rows["cluster_name"], strict=True)
            name = next((name for cluster, name in pairs if cluster == number), None)
            return f"cluster {number} of the map ({plain(name or 'unnamed')})"
        case _:
            return plain(describe_rule(idea))


def describe_rule(rule: Mapping[str, Any]) -> str:
    """A rule in words. `rule` is the canonical form that the ledger holds."""
    for name, joint in (("all", " and "), ("any", " or ")):
        if name in rule:
            parts = [
                describe_rule(part) if "field" in part else f"({describe_rule(part)})"
                for part in rule[name]
            ]
            return joint.join(parts)
    value: Any = rule["value"]
    values: list[Any] = value if rule["op"] == "in" else [value]
    shown = ", ".join(json.dumps(item, ensure_ascii=False) for item in values)
    return f"{rule['field']} {OPERATORS[rule['op']]} {shown}"


def _items(rows: Rows) -> str:
    return "texts" if "text" in rows else "images"


def _count(number: int, noun: str) -> str:
    return f"{number:,} {noun}{'' if number == 1 else 's'}"


def _percent(part: int, whole: int) -> str:
    return f"{part / max(whole, 1):.1%}"


def _p_value(value: float) -> str:
    return "below 0.001" if value < 0.001 else f"{value:.3f}"

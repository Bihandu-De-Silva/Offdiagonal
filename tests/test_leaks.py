"""Proves the promise the whole project rests on: no held-out row is ever shown (section 14.1).

Every row carries a mark of its own, in every column. A real worker prepares the run, then every
tool the server offers is called in many ways, and everything that comes out is searched for marks
of held-out rows. Marks of explore rows should turn up: that shows that the search works.

A new tool is covered without changing this file, as long as make_inputs has values for its
parameters. If it doesn't, or if no call to the tool succeeds, the test fails and says so.
"""

import csv
import io
import itertools
import json
import logging
import re
import sys
import time
import warnings
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from mcp import Client
from mcp.server.mcpserver.exceptions import ToolError
from numpy.typing import NDArray

from offdiagonal import runs
from offdiagonal.core.contrast import Contrast, describe_group
from offdiagonal.core.features import Rows
from offdiagonal.core.logs import log_to_stderr
from offdiagonal.core.store import WORKER_LOG, Store
from offdiagonal.server import tools_model
from offdiagonal.server.app import mcp

pytestmark = pytest.mark.anyio

N_ROWS = 240
MARK = re.compile(r"zq(\d{4})", re.IGNORECASE)
MAX_CALLS_PER_TOOL = 150


def mark(row: int) -> str:
    return f"zq{row:04}"


def write_file(path: Path) -> None:
    """Predictions in which every value of every column leads back to one row.

    The labels in every fourth row differ only in capitals. The loader warns about those, and
    quotes them.
    """
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "text", "y_true", "y_pred", "note", "topic"])
        for row in range(N_ROWS):
            own = mark(row)
            topic = ("parcel late again", "refund the invoice", "password reset link")[row % 3]
            wrong = {0: own.upper(), 1: f"{own} other"}.get(row % 4, own)
            text = f"{own} {topic} {own} number {row * 7919}"
            writer.writerow([own, text, own, wrong, f"{own} note", topic])


@dataclass
class Setting:
    store: Store
    run_id: str
    second: str
    folder: Path
    held_out: set[int]
    inputs: dict[str, list[Any]] = field(default_factory=dict[str, list[Any]])

    def leaks(self, output: str) -> set[int]:
        return marks(output) & self.held_out


def marks(output: str) -> set[int]:
    return {int(number) for number in MARK.findall(output)}


@pytest.fixture(scope="module")
def setting(tmp_path_factory: pytest.TempPathFactory) -> Generator[Setting]:
    """One run, prepared by a real worker process, so that its log is a real one too."""
    folder = tmp_path_factory.mktemp("leaks")
    files = folder / "files"
    files.mkdir()
    write_file(files / "marked.csv")
    (files / "broken.csv").write_text(f"text,label\n{mark(0)},a\n", encoding="utf-8")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("OFFDIAGONAL_HOME", str(folder / "home"))
        patch.setenv("OFFDIAGONAL_ROOTS", str(files))
        store = Store()
        loaded = tools_model.load_predictions(str(files / "marked.csv"))
        deadline = time.monotonic() + 120
        while (run := store.get_run(loaded.run_id)).status in ("queued", "running"):
            assert time.monotonic() < deadline, "The worker took too long"
            time.sleep(0.1)
        assert run.status == "ready", run.error_message
        # The same rows again, as another model's: it must hold back the same half.
        second = tools_model.load_predictions(
            str(files / "marked.csv"), compare_with=run.run_id
        ).run_id
        while store.get_run(second).status in ("queued", "running"):
            assert time.monotonic() < deadline, "The worker took too long"
            time.sleep(0.1)
        assert store.get_run(second).status == "ready", store.get_run(second).error_message

        def start_nothing(*_: object) -> None:
            pass

        patch.setattr(runs, "_start_worker", start_nothing)  # for the files loaded from here on
        confirm = store.load_split(run.run_id).confirm
        assert store.load_split(second).confirm.tolist() == confirm.tolist()
        held_out = set(np.flatnonzero(confirm).tolist())
        setting = Setting(store, run.run_id, second, files, held_out)
        setting.inputs = make_inputs(setting)
        yield setting


def make_inputs(setting: Setting) -> dict[str, list[Any]]:
    """Values to try for each parameter that any tool has. The first ones should work."""
    store, run_id = setting.store, setting.run_id
    rows = store.load_rows(run_id)
    xy = store.load_arrays(run_id, "coords")["xy"].tolist()
    # Selections straight from the store, so that also one with only held-out rows exists.
    lonely = min(setting.held_out)
    x, y = xy[lonely]
    everywhere = {"kind": "polygon", "points": [[0, 0], [4095, 0], [4095, 4095], [0, 4095]]}
    half = {"kind": "polygon", "points": [[0, 0], [2048, 0], [2048, 4095], [0, 4095]]}
    spot = {"kind": "polygon", "points": [[x, y], [min(x + 1, 4095), y], [x, min(y + 1, 4095)]]}
    regions = [half, everywhere, spot]
    regions += [{"kind": "cluster", "cluster_id": n} for n in sorted({99, *rows["cluster"]} - {-1})]
    selections = [store.create_selection(run_id, region, "view", 1, 0) for region in regions[:4]]

    failed = store.create_run("Failed", "b.csv", "def", {}).run_id
    store.fail_run(failed, "INTERNAL", "Processing stopped with ValueError")
    broken = store.create_run("Broken", "c.csv", "ghi", {}).run_id
    store.finish_run(broken, 1, 1)  # has no files, so reading them raises an unexpected error

    def rule(name: str, op: str, value: object) -> dict[str, object]:
        return {"field": name, "op": op, "value": value}

    # A test with one held-out row, whose result must not come out with the mode that names it.
    lonely_rule = json.dumps({"field": "text", "op": "contains", "value": f"{lonely * 7919}"})
    test = store.record_test(run_id, "Lonely", lonely_rule, "lonely", (1, 1, 119, 60), 0.5)
    modes = [store.save_failure_mode(run_id, test.test_id, "Lonely", "", "low", "proposed")]

    return {
        "run_id": [run_id, setting.second, broken, failed, "run_0000000000000000", "../.."],
        "selection_id": [None, *(item.selection_id for item in selections), "latest", "sel_1"],
        "region": [*regions, {"kind": "everything"}],
        "rule": [
            rule("text", "contains", "parcel"),
            None,
            rule("word_count", "lte", 6),
            rule("meta.topic", "ne", "parcel late again"),
            rule("text", "contains", f"number {lonely * 7919}"),  # one held-out row
            rule("y_true", "contains", "a"),
            rule("nothing", "eq", 1),
            {"any": []},
        ],
        "cluster_id": [None, *sorted({99, *rows["cluster"]} - {-1})],
        "examples": [20, 0, 21],
        "cursor": [0, 100, 10**9],
        "statement": ["An idea", ""],
        "severity": ["low", "extreme"],
        "test_id": [None, test.test_id, "test_1"],
        "notes": ["Notes", ""],
        "mode_id": [*(mode.mode_id for mode in modes), "mode_1"],
        "name": ["Name", None],
        "path": [
            *(str(setting.folder / name) for name in ("marked.csv", "broken.csv", "absent.csv")),
            str(store.run_folder(run_id) / "rows.parquet"),
        ],
        "compare_with": [None, run_id, broken],
        "columns": [None, {"y_true": "note"}, {"text": "nothing"}],
    }


async def call_everything(
    setting: Setting, only: Sequence[str] = ()
) -> tuple[dict[str, str], list[str]]:
    """What each tool answered, and what is wrong with the test itself."""
    outputs: dict[str, str] = {}
    problems: list[str] = []
    async with Client(mcp) as client:
        for tool in (await client.list_tools()).tools:
            if only and tool.name not in only:
                continue
            names = list(tool.input_schema.get("properties", {}))
            if unknown := [name for name in names if name not in setting.inputs]:
                problems.append(f"{tool.name}: add values for {', '.join(unknown)} to make_inputs")
                continue
            texts: list[str] = []
            n_answers = 0
            choices = itertools.product(*(setting.inputs[name] for name in names))
            for values in pick(list(choices)):
                arguments = dict(zip(names, values, strict=True))
                result = await client.call_tool(
                    tool.name, {name: v for name, v in arguments.items() if v is not None}
                )
                n_answers += not result.is_error
                texts.append(result.model_dump_json())
            if not n_answers:
                problems.append(f"{tool.name}: every call failed, so nothing was checked")
            outputs[tool.name] = "\n".join(texts)
        for resource in (await client.list_resources()).resources:
            outputs[str(resource.uri)] = str(await client.read_resource(resource.uri))
    return outputs, problems


def pick(choices: list[Any]) -> list[Any]:
    """All of them, or a spread that always has the first ones, which should work."""
    if len(choices) <= MAX_CALLS_PER_TOOL:
        return choices
    first = MAX_CALLS_PER_TOOL // 2
    rest = choices[first:]
    return choices[:first] + rest[:: len(rest) // first + 1]


@pytest.fixture
def server_log(monkeypatch: pytest.MonkeyPatch) -> Generator[Callable[[], str]]:
    """What the server writes to stderr, with the logging set up as in `offdiagonal serve`."""
    stream = io.StringIO()
    monkeypatch.setattr(sys, "stderr", stream)
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    show_warning = warnings.showwarning
    log_to_stderr()
    yield stream.getvalue
    root.handlers[:] = handlers
    root.setLevel(level)
    warnings.showwarning = show_warning


async def test_no_held_out_row_ever_comes_out(
    setting: Setting, server_log: Callable[[], str]
) -> None:
    outputs, problems = await call_everything(setting)
    assert problems == []
    outputs["the server's log"] = server_log()
    assert "FileNotFoundError" in server_log()  # from the run without files
    for path in setting.store.folder.rglob(WORKER_LOG):
        outputs[f"{path.parent.name}/{path.name}"] = path.read_text("utf-8")
    assert "Done" in outputs[f"{setting.run_id}/{WORKER_LOG}"]

    assert {name: setting.leaks(output) for name, output in outputs.items()} == dict.fromkeys(
        outputs, set[int]()
    )
    # The search does find marks: those of explore rows, in every place that shows rows.
    for tool in ("get_run", "get_map_points", "describe_selection", "export_report"):
        assert marks(outputs[tool]), tool


# Leaks made on purpose. Each has to be noticed, or the test above proves nothing.


async def test_a_tool_that_forgets_the_split_is_noticed(
    setting: Setting, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forgetful(
        rows: Rows, group: NDArray[np.bool_], confirm: NDArray[np.bool_], seed: int, n: int
    ) -> Contrast:
        return describe_group(rows, group, np.zeros_like(confirm), seed, n)

    monkeypatch.setattr(tools_model, "describe_group", forgetful)
    outputs, _ = await call_everything(setting, only=["describe_selection"])
    assert setting.leaks(outputs["describe_selection"])


async def test_a_new_tool_is_covered_by_itself(setting: Setting) -> None:
    def peek(run_id: str) -> str:
        row = min(setting.held_out)
        raise ToolError(f"NOT_FOUND: {setting.store.load_rows(run_id)['text'][row]}")

    def guess(run_id: str, mood: str) -> str:
        return f"{run_id} is {mood}"

    mcp.tool()(peek)
    mcp.tool()(guess)
    try:
        outputs, problems = await call_everything(setting, only=["peek", "guess"])
    finally:
        mcp.remove_tool("peek")
        mcp.remove_tool("guess")
    assert setting.leaks(outputs["peek"])  # also in an error message
    assert problems == [
        "peek: every call failed, so nothing was checked",
        "guess: add values for mood to make_inputs",
    ]


def test_a_row_in_the_log_is_noticed(setting: Setting, server_log: Callable[[], str]) -> None:
    logging.getLogger("offdiagonal").warning("Strange row: %s", mark(min(setting.held_out)))
    assert setting.leaks(server_log())

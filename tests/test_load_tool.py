"""Loading a file from the chat, with the real worker."""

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


async def test_a_file_goes_from_the_chat_to_a_described_selection(folder: Path) -> None:
    rows = [*tickets(60), ("no label", "", "a")]
    write(folder / "mine.csv", rows, "message,label,y_pred")

    refused = await call("load_predictions", path="mine.csv")
    assert "COLUMNS_MISSING" in str(refused.content)
    assert "Suggested mapping" in str(refused.content)

    mapping = {"text": "message", "y_true": "label"}
    loaded = await answer("load_predictions", path="mine.csv", columns=mapping, name="My\nmodel")
    run_id = loaded["run_id"]
    assert loaded["name"] == "My model"
    assert loaded["columns"] == {**mapping, "y_pred": "y_pred"}

    report = await finished(run_id)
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


async def test_a_problem_found_later_reaches_the_agent(folder: Path) -> None:
    write(folder / "perfect.csv", [("text", "a", "a")] * 5)
    run_id = (await answer("load_predictions", path="perfect.csv"))["run_id"]
    report = await finished(run_id)
    assert "y_pred isn't a copy of y_true" in report["summary"]
    assert "worker.log" in report["summary"]
    failed = await call("open_error_map", run_id=run_id)
    assert "RUN_FAILED" in str(failed.content)
    # A run that failed is not used again.
    assert (await answer("load_predictions", path="perfect.csv"))["run_id"] != run_id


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
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    no_worker(monkeypatch)
    write(folder / "mine.csv", tickets(20))
    write(folder / "copy.csv", tickets(20))
    write(folder / "other.csv", tickets(21))
    first = await answer("load_predictions", path="mine.csv")
    again = await answer("load_predictions", path="copy.csv", columns={"text": "text"})
    assert again["run_id"] == first["run_id"]
    assert "already being loaded" in again["summary"]
    Store().finish_run(first["run_id"], 20, 4)
    ready = await answer("load_predictions", path="mine.csv")
    assert (ready["run_id"], ready["status"]) == (first["run_id"], "ready")

    assert (await answer("load_predictions", path="other.csv"))["run_id"] != first["run_id"]
    swapped = {"y_true": "y_pred", "y_pred": "y_true"}
    different = await answer("load_predictions", path="mine.csv", columns=swapped)
    assert different["run_id"] != first["run_id"]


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
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    no_worker(monkeypatch)
    path = write(folder / "mine.csv", tickets(20))
    monkeypatch.delenv("OFFDIAGONAL_ROOTS")
    refused = await call("load_predictions", path=str(path))
    assert "PATH_NOT_ALLOWED" in str(refused.content)
    assert Store().list_runs() == []
    demo = await answer("load_predictions", path="demo")
    assert demo["name"] == "Demo tickets"
    assert (await answer("load_predictions", path="Demo "))["run_id"] == demo["run_id"]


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

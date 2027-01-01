"""The parts of a release have to agree with each other: a mismatch shows only after publishing."""

import asyncio
import json
import os
import re
import tomllib
import zipfile
from pathlib import Path
from typing import Any

import pytest

from extension import build
from offdiagonal import cli
from offdiagonal.server.app import mcp

REPOSITORY = Path(__file__).parents[1]
MANIFEST: dict[str, Any] = json.loads(
    (REPOSITORY / "extension" / "manifest.json").read_text("utf-8")
)
LISTING: dict[str, Any] = json.loads((REPOSITORY / "server.json").read_text("utf-8"))


def read(name: str) -> str:
    return (REPOSITORY / name).read_text("utf-8")


def test_every_file_names_the_same_version() -> None:
    version = tomllib.loads(read("pyproject.toml"))["project"]["version"]
    assert MANIFEST["version"] == version
    assert [LISTING["version"], LISTING["packages"][0]["version"]] == [version, version]
    assert f'name: "offdiagonal-map", version: "{version}"' in read("view/src/bridge.ts")
    newest = re.search(r"^## (\S+)", read("CHANGELOG.md"), re.MULTILINE)
    assert newest and newest[1] == version


def test_the_registry_can_check_who_owns_the_package() -> None:
    """It looks for this line in the README on PyPI, with the exact name."""
    assert f"<!-- mcp-name: {LISTING['name']} -->" in read("README.md")
    assert len(LISTING["description"]) <= 100  # the registry refuses more


def test_the_extension_lists_the_tools_the_agent_sees() -> None:
    tools = asyncio.run(mcp.list_tools())
    seen = [t.name for t in tools if "visibility" not in (t.meta or {}).get("ui", {})]
    assert sorted(tool["name"] for tool in MANIFEST["tools"]) == sorted(seen)


def test_the_extension_holds_what_it_needs_and_nothing_else(tmp_path: Path) -> None:
    if not (REPOSITORY / "src" / "offdiagonal" / "static" / "map.html").exists():
        pytest.skip("the view has not been built")
    first, second = build.build(tmp_path / "a.mcpb"), build.build(tmp_path / "b.mcpb")
    assert first.read_bytes() == second.read_bytes()
    with zipfile.ZipFile(first) as bundle:
        names = set(bundle.namelist())
        project = tomllib.loads(bundle.read("pyproject.toml").decode())
    assert {MANIFEST["server"]["entry_point"], MANIFEST["icon"], "uv.lock"} <= names
    assert {"src/offdiagonal/static/map.html", "src/offdiagonal/worker.py"} <= names
    assert not [name for name in names if "__pycache__" in name or name.startswith("tests")]
    assert project["tool"]["uv"] == {"default-groups": []}


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[str | None]:
    """What OFFDIAGONAL_ROOTS is each time the server starts."""
    settings: list[str | None] = []
    monkeypatch.setenv("OFFDIAGONAL_ROOTS", "before")
    monkeypatch.setattr(mcp, "run", lambda: settings.append(os.environ.get("OFFDIAGONAL_ROOTS")))
    monkeypatch.setattr("offdiagonal.core.logs.log_to_stderr", lambda: None)
    return settings


def test_folders_from_the_command_line_replace_the_setting(started: list[str | None]) -> None:
    cli.main(["serve", "/data/a", "/data/my files"])
    assert started == [os.pathsep.join(["/data/a", "/data/my files"])]


def test_an_empty_setting_of_the_extension_changes_nothing(started: list[str | None]) -> None:
    for arguments in ([], [""], ["${user_config.folders}"]):
        cli.main(["serve", *arguments])
    assert started == ["before"] * 3


def test_a_folder_that_would_be_read_as_two_is_not_allowed(
    started: list[str | None], capsys: pytest.CaptureFixture[str]
) -> None:
    cli.main(["serve", f"/data{os.pathsep}/private"])
    assert started == ["before"]
    assert "can't be allowed" in capsys.readouterr().err

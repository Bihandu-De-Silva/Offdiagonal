"""Checks the import rules in CLAUDE.md by reading the source, without running it."""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

import offdiagonal

PACKAGE = Path(offdiagonal.__file__).parent


def imported_modules(source: str) -> set[str]:
    """Top-level names of every absolute import, including ones inside functions."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module.split(".")[0])
    return found


@pytest.mark.parametrize(
    "source",
    ["import mcp", "import mcp.server", "from mcp.server import apps", "def f():\n    import mcp"],
)
def test_every_import_style_is_detected(source: str) -> None:
    assert "mcp" in imported_modules(source)


def test_core_never_imports_mcp() -> None:
    files = list((PACKAGE / "core").rglob("*.py"))
    assert files
    offenders = [
        path.relative_to(PACKAGE).as_posix()
        for path in files
        if imported_modules(path.read_text("utf-8")) & {"mcp", "mcp_types"}
    ]
    assert offenders == []


def test_starting_the_server_does_not_load_the_slow_libraries() -> None:
    script = (
        "import sys, offdiagonal.server.app, offdiagonal.demo, offdiagonal.worker;"
        "slow = {'umap', 'numba', 'sklearn', 'PIL', 'model2vec', 'huggingface_hub'};"
        "assert not slow & set(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", script], check=True, timeout=60)  # noqa: S603


def test_only_the_worker_can_reach_umap() -> None:
    sources = {
        path.relative_to(PACKAGE).as_posix(): path.read_text("utf-8")
        for path in PACKAGE.rglob("*.py")
    }
    assert [name for name, text in sources.items() if "umap" in imported_modules(text)] == [
        "core/project.py"
    ]
    users = [name for name, text in sources.items() if "offdiagonal.core.project" in text]
    assert users == ["worker.py"]


def test_only_clustering_can_reach_numba() -> None:
    """It is as slow to load as umap, so the server must not touch it."""
    sources = {
        path.relative_to(PACKAGE).as_posix(): path.read_text("utf-8")
        for path in PACKAGE.rglob("*.py")
    }
    assert [name for name, text in sources.items() if "numba" in imported_modules(text)] == [
        "core/spanning.py"
    ]
    users = [name for name, text in sources.items() if "offdiagonal.core.spanning" in text]
    assert users == ["core/cluster.py"]


def test_only_embedding_reads_a_model_and_only_get_model_can_download_one() -> None:
    sources = {
        path.relative_to(PACKAGE).as_posix(): path.read_text("utf-8")
        for path in PACKAGE.rglob("*.py")
    }
    imports = {name: imported_modules(text) for name, text in sources.items()}
    assert [name for name in sources if "model2vec" in imports[name]] == ["core/embed.py"]
    assert [name for name in sources if "huggingface_hub" in imports[name]] == ["core/models.py"]
    users = [name for name, text in sources.items() if "import MODELS, SETTING, download" in text]
    assert users == ["cli.py"]
    assert [name for name, text in sources.items() if "download(name)" in text] == ["cli.py"]


def test_only_the_worker_can_reach_the_image_decoders() -> None:
    """They read files from outside, so they stay out of the server's own process."""
    sources = {
        path.relative_to(PACKAGE).as_posix(): path.read_text("utf-8")
        for path in PACKAGE.rglob("*.py")
    }
    assert [name for name, text in sources.items() if "PIL" in imported_modules(text)] == [
        "core/images.py"
    ]
    users = [name for name, text in sources.items() if "offdiagonal.core.images" in text]
    assert users == ["worker.py"]

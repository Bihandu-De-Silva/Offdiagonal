"""Packs the desktop extension, a .mcpb file that Claude Desktop installs without a terminal.

    uv run python extension/build.py

It is a zip file with our source code and the exact list of packages we use. Claude Desktop
brings uv, which downloads Python and those packages the first time the extension starts. So one
small file fits every system. Build the view first, because it is not in git.
"""

import json
import tomllib
import zipfile
from pathlib import Path

REPOSITORY = Path(__file__).parents[1]
TARGET = REPOSITORY / "dist" / "offdiagonal.mcpb"
FIXED_DATE = (2020, 1, 1, 0, 0, 0)  # so that the same code always gives the same file

# uv installs the tools for development as well, unless it is told not to.
NO_DEVELOPMENT_TOOLS = "\n[tool.uv]\ndefault-groups = []\n"


def contents() -> dict[str, bytes]:
    """The files of the extension, by their name inside it."""
    project = (REPOSITORY / "pyproject.toml").read_text("utf-8")
    manifest = (REPOSITORY / "extension" / "manifest.json").read_text("utf-8")
    if json.loads(manifest)["version"] != tomllib.loads(project)["project"]["version"]:
        raise SystemExit("extension/manifest.json and pyproject.toml have different versions.")
    if "[tool.uv]" in project:
        raise SystemExit("pyproject.toml has a [tool.uv] section now, so change build.py.")
    package = REPOSITORY / "src" / "offdiagonal"
    if not (package / "static" / "map.html").exists():
        raise SystemExit("The view has not been built. Run `npm run build` in the view folder.")

    files = {
        "manifest.json": manifest.encode(),
        "pyproject.toml": (project + NO_DEVELOPMENT_TOOLS).encode(),
    }
    for name in ("icon.png", "start.py"):
        files[name] = (REPOSITORY / "extension" / name).read_bytes()
    for name in ("uv.lock", ".python-version", "README.md", "CHANGELOG.md", "LICENSE"):
        files[name] = (REPOSITORY / name).read_bytes()
    for path in package.rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts:
            files[path.relative_to(REPOSITORY).as_posix()] = path.read_bytes()
    return files


def build(target: Path = TARGET) -> Path:
    files = contents()
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w") as bundle:
        for name in sorted(files):
            entry = zipfile.ZipInfo(name, FIXED_DATE)
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o644 << 16  # readable, also where Windows built it
            bundle.writestr(entry, files[name])
    return target


if __name__ == "__main__":
    made = build()
    print(f"{made} ({made.stat().st_size / 1000:.0f} kB)")

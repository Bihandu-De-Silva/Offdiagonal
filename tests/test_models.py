"""The optional language models, tried with a tiny one that is made here."""

import hashlib
import json
import subprocess
import sys
import tomllib
from dataclasses import replace
from pathlib import Path
from typing import Any

import huggingface_hub
import numpy as np
import pytest
from safetensors.numpy import save_file  # pyright: ignore[reportUnknownVariableType]
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from offdiagonal.cli import main
from offdiagonal.core import models
from offdiagonal.core.embed import embed
from offdiagonal.core.models import MODELS, SETTING, checked_folder, chosen_embedder, model_folder
from offdiagonal.core.reading import LoadError
from offdiagonal.core.store import Store
from offdiagonal.runs import run_config
from offdiagonal.worker import process_run

NAME = "blink-8M"
# The first two words mean the same here, and the third means something else.
MEANINGS = {"[UNK]": [0, 0], "refund": [1, 0], "reimburse": [1, 0], "login": [0, 1]}


@pytest.fixture
def tiny(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Files of a model that knows three words, which MODELS now expects. Not installed yet."""
    monkeypatch.setenv("OFFDIAGONAL_HOME", str(tmp_path / "home"))
    folder = tmp_path / "online"
    folder.mkdir()
    save_file(
        {"embeddings": np.array(list(MEANINGS.values()), dtype=np.float32)},
        folder / "model.safetensors",
    )
    words = Tokenizer(WordLevel({word: n for n, word in enumerate(MEANINGS)}, unk_token="[UNK]"))  # noqa: S106
    words.pre_tokenizer = Whitespace()  # pyright: ignore[reportAttributeAccessIssue]
    words.save(str(folder / "tokenizer.json"))
    (folder / "config.json").write_text(json.dumps({"normalize": True}), "utf-8")
    files = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in folder.iterdir()}
    monkeypatch.setitem(MODELS, NAME, replace(MODELS[NAME], files=files))
    return folder


@pytest.fixture
def installed(tiny: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = model_folder(NAME)
    folder.parent.mkdir(parents=True)
    tiny.rename(folder)
    monkeypatch.setenv(SETTING, NAME)
    return folder


def test_words_with_the_same_meaning_are_close(installed: Path) -> None:
    vectors = embed(["refund", "reimburse", "login", "xyz", "", "refund xyz"], 0, NAME)
    same, also, other, unknown, blank, _ = vectors
    assert vectors.dtype == np.float32
    assert same @ also > 0.99
    assert same @ other < 0.2
    assert unknown @ blank > 0.99  # nothing is known about either


def test_a_run_uses_the_chosen_model_and_remembers_which_version(installed: Path) -> None:
    config = run_config()
    assert config["embedder"] == NAME
    assert config["versions"][NAME] == MODELS[NAME].revision
    assert "model2vec" in config["versions"]
    texts = [f"{word} {n}" for n in range(30) for word in ("refund", "reimburse", "login")]
    rows = {"id": texts, "text": texts, "y_true": ["a"] * 90, "y_pred": ["a", "b", "a"] * 30}
    store = Store()
    run = store.create_run("Test", "a.csv", "abc", config, rows)
    assert process_run(store, run.run_id).status == "ready"
    clusters = store.load_rows(run.run_id)["cluster"]
    assert clusters[0] == clusters[1] != clusters[2]


def test_the_default_needs_no_model(monkeypatch: pytest.MonkeyPatch) -> None:
    for setting in (None, "", " ", "tfidf"):
        monkeypatch.delenv(SETTING, raising=False)
        if setting is not None:
            monkeypatch.setenv(SETTING, setting)
        assert run_config()["embedder"] == "tfidf"


def test_a_setting_that_cannot_work_says_what_to_do(
    tiny: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(SETTING, "word2vec")
    with pytest.raises(LoadError, match="must be one of: tfidf, blink-8M"):
        chosen_embedder()
    monkeypatch.setenv(SETTING, NAME)
    with pytest.raises(LoadError, match=f"offdiagonal get-model {NAME}"):
        chosen_embedder()
    assert main(["demo"]) == 1
    assert "get-model" in capsys.readouterr().err

    def nothing_installed(name: str) -> None:
        return None

    monkeypatch.setattr(models, "find_spec", nothing_installed)
    with pytest.raises(LoadError, match=r"offdiagonal\[semantic\]"):
        chosen_embedder()


def test_changed_or_missing_files_are_never_used(installed: Path) -> None:
    (installed / "config.json").write_text("{}", "utf-8")
    with pytest.raises(LoadError, match="damaged or were changed"):
        embed(["refund"], 0, NAME)
    (installed / "config.json").unlink()
    with pytest.raises(LoadError, match="not on this computer"):
        checked_folder(NAME)


def test_get_model_downloads_the_pinned_version_once(
    tiny: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asked: list[str] = []

    def fetch(repository: str, file: str, *, local_dir: Path, **options: Any) -> None:
        assert repository == MODELS[NAME].repository
        assert options == {"revision": MODELS[NAME].revision, "token": False}
        local_dir.mkdir(exist_ok=True)
        (local_dir / file).write_bytes((tiny / file).read_bytes())
        asked.append(file)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch)
    assert main(["get-model", NAME]) == 0
    assert SETTING in capsys.readouterr().out
    assert sorted(asked) == sorted(MODELS[NAME].files)
    assert checked_folder(NAME)
    assert main(["get-model", NAME]) == 0
    assert len(asked) == len(MODELS[NAME].files)


def test_a_download_with_other_files_is_thrown_away(
    tiny: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fetch(repository: str, file: str, *, local_dir: Path, **options: Any) -> None:
        local_dir.mkdir(exist_ok=True)
        (local_dir / file).write_bytes(b"something else")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch)
    assert main(["get-model", NAME]) == 1
    assert "not the expected ones" in capsys.readouterr().err
    assert list(model_folder(NAME).parent.iterdir()) == []


def test_an_unknown_model_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["get-model", "../other"]) == 1
    assert "blink-8M, blink-multilingual-64M" in capsys.readouterr().err


def test_each_model_is_pinned() -> None:
    for model in MODELS.values():
        assert len(model.revision) == 40
        assert {len(sha256) for sha256 in model.files.values()} == {64}


def test_the_tests_use_the_version_that_users_get() -> None:
    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text("utf-8"))
    (pinned,) = project["project"]["optional-dependencies"]["semantic"]
    assert pinned in project["dependency-groups"]["dev"]


def test_everything_else_works_without_the_optional_part() -> None:
    script = (
        "import sys; sys.modules['model2vec'] = sys.modules['huggingface_hub'] = None;"
        "from offdiagonal.core.embed import embed; import offdiagonal.server.app;"
        "from offdiagonal.cli import main;"
        "assert len(embed(['a refund', 'a login'], 0)) == 2;"
        f"raise SystemExit(main(['get-model', '{NAME}']))"
    )
    result = subprocess.run(  # noqa: S603 - runs only the script above
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 1
    assert "offdiagonal[semantic]" in result.stderr

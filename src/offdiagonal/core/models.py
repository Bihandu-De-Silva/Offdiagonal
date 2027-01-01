"""The language models that can group texts by meaning, and where they are kept (issue 39).

A model is only ever fetched by `offdiagonal get-model`, which the user runs. Everything else
reads the copy on disk, so loading and exploring data never needs the network.

Each model is pinned to one exact version, and every file is checked before it is used. The same
data then gives the same map on every computer, and a file that was swapped is noticed.
"""

import hashlib
import os
import shutil
import tempfile
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

from offdiagonal.core.reading import unsupported
from offdiagonal.core.store import data_folder

SETTING = "OFFDIAGONAL_EMBEDDER"
TFIDF = "tfidf"  # needs no model


@dataclass(frozen=True)
class Model:
    repository: str  # on huggingface.co
    revision: str  # a commit, which can't change afterwards
    megabytes: int
    languages: str
    files: dict[str, str]  # name and SHA-256


# Both are published under the MIT licence.
MODELS = {
    "blink-8M": Model(
        repository="minishlab/blink-8M",
        revision="ba7762055430a762ddaa820f27ce1595a8832783",
        megabytes=32,
        languages="English",
        files={
            "config.json": "daa72b103b89a3fe0a5620710f518b5723347301a0142eef7b0413600382fa9a",
            "tokenizer.json": "37cd76732f3877bd1863b9dbc209984ebd70f8361e4e322f8d06426848e0ced1",
            "model.safetensors": "9fb42e7cbc2991e70d8b0e617d5cd51a6f8acbef733a1c7ef86b458917ea870c",
        },
    ),
    "blink-multilingual-64M": Model(
        repository="minishlab/blink-multilingual-64M",
        revision="6107aafa513a61d25f7604a2f392f1c0caeca0c9",
        megabytes=268,
        languages="more than 100 languages",
        files={
            "config.json": "38526cfc629dd36c9eec41977ff6dcbf54f6f6da65bae8921c0acdaa4f7af6de",
            "tokenizer.json": "ef35c27d219591f17dede1e0c14f4c5b9ccf5240faad4b1bb24bcbf51470b97d",
            "model.safetensors": "e5709f744dde2ccdff6799e608308765cb55f7ca9287f33f38bfe2d4a965b3d0",
        },
    ),
}


def chosen_embedder() -> str:
    """What OFFDIAGONAL_EMBEDDER asks for. Raises LoadError if that can't be used.

    This runs before a run is made, so the user hears about a mistake at once.
    """
    name = os.environ.get(SETTING, "").strip() or TFIDF
    if name == TFIDF:
        return name
    if name not in MODELS:
        known = ", ".join([TFIDF, *MODELS])
        raise unsupported(f"The setting {SETTING} must be one of: {known}.")
    if find_spec("model2vec") is None:
        raise unsupported(
            f"{SETTING} is {name}, which needs an optional part that is not installed. Install "
            "offdiagonal[semantic], or remove the setting."
        )
    if not all((model_folder(name) / file).is_file() for file in MODELS[name].files):
        raise _missing(name)
    return name


def model_folder(name: str) -> Path:
    return data_folder() / "models" / f"{name}-{MODELS[name].revision[:12]}"


def checked_folder(name: str) -> Path:
    """The folder of a downloaded model, after checking every file in it."""
    folder = model_folder(name)
    try:
        intact = _is_intact(folder, MODELS[name])
    except OSError:
        raise _missing(name) from None
    if not intact:
        raise unsupported(
            f"The files of the model {name} are damaged or were changed. Run "
            f"`offdiagonal get-model {name}` to download it again."
        )
    return folder


def download(name: str) -> Path:
    """Fetch a model, unless an intact copy is there. The only code here that uses the network."""
    # It comes with model2vec, and its types are only partly known.
    from huggingface_hub import (
        hf_hub_download,  # pyright: ignore[reportUnknownVariableType]
    )

    model, folder = MODELS[name], model_folder(name)
    try:
        if _is_intact(folder, model):
            return folder
    except OSError:
        pass  # not downloaded yet
    folder.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # In a folder of its own first, so that a download that is cut off is never taken for a model.
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix="download-") as temporary:
        arrived = Path(temporary) / "model"
        for file in model.files:
            # token=False: the models are public, so nobody's account is needed or shown.
            hf_hub_download(
                model.repository, file, revision=model.revision, local_dir=arrived, token=False
            )
        if not _is_intact(arrived, model):
            raise ValueError("the files are not the expected ones")
        shutil.rmtree(arrived / ".cache", ignore_errors=True)  # notes of the download library
        shutil.rmtree(folder, ignore_errors=True)
        arrived.rename(folder)
    return folder


def _is_intact(folder: Path, model: Model) -> bool:
    for file, sha256 in model.files.items():
        with (folder / file).open("rb") as opened:
            if hashlib.file_digest(opened, "sha256").hexdigest() != sha256:
                return False
    return True


def _missing(name: str) -> Exception:
    return unsupported(
        f"The model {name} is not on this computer yet. Run `offdiagonal get-model {name}` in a "
        f"terminal ({MODELS[name].megabytes} MB), or remove the setting {SETTING}."
    )

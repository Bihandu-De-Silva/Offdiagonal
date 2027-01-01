"""Makes a real file of predictions to try Offdiagonal on (see docs/walkthrough.md).

    uv run python examples/banking77.py predictions

It downloads BANKING77 (0.9 MB): questions to an online bank, each labelled with one of 77
topics. It trains a small classifier on the training part, and saves what that says about the
3,080 questions of the test part as banking77.csv in the folder you name.

The data is by PolyAI, under CC BY 4.0: https://github.com/PolyAI-LDN/task-specific-datasets
Casanueva et al. (2020), Efficient Intent Detection with Dual Sentence Encoders.
"""

# scikit-learn has no full type information, so its results are unknown to pyright.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false

import argparse
import csv
import hashlib
import io
import sys
import urllib.request
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

COMMIT = "57ec275d8078af65b7731c2a98be812d844a6d6b"
SOURCE = (
    f"https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/{COMMIT}/banking_data"
)
# So that everyone gets the same file, and notices if they don't.
SHA256 = {
    "train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test.csv": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
}


def download(name: str) -> tuple[list[str], list[str]]:
    """The texts and their labels."""
    with urllib.request.urlopen(f"{SOURCE}/{name}", timeout=60) as response:  # noqa: S310 - https
        data: bytes = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256[name]:
        raise SystemExit(f"{name} is not the file this example was written for.")
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8"), newline="")))
    return [row["text"] for row in rows], [row["category"] for row in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description="Make banking77.csv, a real predictions file.")
    parser.add_argument("folder", type=Path)
    folder: Path = parser.parse_args().folder

    train_texts, train_labels = download("train.csv")
    texts, y_true = download("test.csv")
    # Words and pairs of words, without any tuning: a first attempt, as many people would make.
    model: Any = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(max_iter=1000)
    )
    model.fit(train_texts, train_labels)
    y_pred: list[str] = model.predict(texts).tolist()
    confidence: list[float] = model.predict_proba(texts).max(axis=1).tolist()

    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "banking77.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["text", "y_true", "y_pred", "confidence"])
        for row in zip(texts, y_true, y_pred, confidence, strict=True):
            writer.writerow([*row[:3], f"{row[3]:.3f}"])
    wrong = sum(true != pred for true, pred in zip(y_true, y_pred, strict=True))
    sys.stdout.write(f"{len(texts):,} predictions, {wrong:,} of them wrong: {path.resolve()}\n")


if __name__ == "__main__":
    main()

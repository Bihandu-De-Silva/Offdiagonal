"""Loads a file of predictions and checks it (spec sections 5.1, 13 and 15).

Real files are messy. What can be repaired without guessing is repaired and reported as a warning.
What can't is refused, with a message that says what to change. Nothing is guessed in silence,
because a wrong guess about a label would look like an error of the classifier.
"""

import hashlib
import json
import math
import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from offdiagonal.core.reading import (
    MAX_TEXT,
    FileKind,
    Limits,
    LoadError,
    RawTable,
    Value,
    count,
    is_missing,
    read_names,
    read_table,
    unsupported,
)
from offdiagonal.core.split import normalise
from offdiagonal.core.text import clean, is_invisible

KINDS: dict[str, FileKind] = {".csv": "csv", ".jsonl": "jsonl", ".parquet": "parquet"}
TEXT = "text"
IMAGE = "image"  # instead of a text: the path of an image file
REQUIRED = ("y_true", "y_pred")
FIELDS = (TEXT, *REQUIRED, "id", "confidence")

A = {TEXT: "a text", IMAGE: "an image"}  # for messages

MIN_ROWS_FOR_UMAP = 15  # as in project.py, which only the worker may import
FEW_ROWS = 200
FEW_ERRORS = 40
MAX_NAME = 60
NAMES_IN_MESSAGE = 30
EXAMPLES_IN_WARNING = 5

# Names other tools use, compared without case, spaces or punctuation. Only for suggestions.
OTHER_NAMES = {
    "text": (
        *("text", "message", "body", "content", "sentence", "utterance", "review", "comment"),
        *("ticket", "document", "description", "input", "question", "query", "tweet", "title"),
    ),
    "y_true": (
        *("ytrue", "truelabel", "label", "true", "gold", "goldlabel", "target", "actual"),
        *("groundtruth", "expected", "correctlabel", "reference", "class", "category", "labels"),
    ),
    "y_pred": (
        *("ypred", "predictedlabel", "prediction", "predicted", "pred", "predlabel"),
        *("modelprediction", "predictions", "predictedclass", "yhat", "modeloutput", "output"),
    ),
}

# Only suggested if nothing looks like a text.
OTHER_IMAGE_NAMES = (
    *("image", "imagepath", "imagefile", "filename", "filepath", "file", "path", "img", "imgpath"),
    *("picture", "photo", "images"),
)

# Chinese and Japanese, Thai, Lao, Myanmar and Khmer. Korean does use spaces.
WITHOUT_SPACES = re.compile(
    "[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff]"
)
WHOLE_NUMBER = re.compile(r"(-?[0-9]+)\.0+")
# No leading zeros ("007" is a code) and at most 15 digits, which a float holds exactly.
NUMBER = re.compile(r"-?(0|[1-9][0-9]{0,14})(\.[0-9]{1,15})?([eE][+-]?[0-9]{1,2})?")


@dataclass(frozen=True)
class Predictions:
    """A checked file, ready to be saved as a run."""

    # id, text (or image), y_true and y_pred, then confidence and meta.<name> if the file has them.
    rows: dict[str, list[Any]]
    source_sha256: str  # of the exact bytes that were read
    n_errors: int
    columns: dict[str, str]  # which column of the file became which field
    warnings: tuple[str, ...]


def load_predictions(
    path: Path, columns: Mapping[str, str] | None = None, limits: Limits | None = None
) -> Predictions:
    """Read a file of predictions. `columns` maps our names to the file's, such as text: message.

    Raises only LoadError. Paths from the agent must go through find_allowed_file first.
    """
    limits = limits or Limits.from_environment()
    kind = kind_of(path)
    data = read_bytes(path, limits)
    table = read_table(data, kind, limits)
    warnings = list(table.warnings)
    _name_columns(table, warnings)
    chosen = _choose_columns(table, columns or {})
    # A CSV file has no types: everything in it is text, also numbers.
    rows = _build_rows(table, chosen, warnings, guess_types=kind == "csv")
    n_errors = _check_rows(rows, warnings)
    return Predictions(
        rows, hashlib.sha256(data).hexdigest(), n_errors, dict(chosen), tuple(warnings)
    )


def kind_of(path: Path) -> FileKind:
    kind = KINDS.get(path.suffix.lower())
    if kind is None:
        raise unsupported("Only .csv, .jsonl and .parquet files can be loaded.")
    return kind


def check_columns(
    data: bytes, kind: FileKind, columns: Mapping[str, str] | None, limits: Limits
) -> tuple[dict[str, str], list[str]]:
    """Find the columns without reading the rows, so the agent hears at once if one is missing.

    Returns the same choice as load_predictions, and the names of the other columns. Only a JSONL
    file whose first lines lack a column is read as a whole, to be sure that it is missing.
    """
    table, complete = read_names(data, kind, limits)
    _name_columns(table, [])
    try:
        chosen = _choose_columns(table, columns or {})
    except LoadError:
        if complete:
            raise
        table = read_table(data, kind, limits)
        _name_columns(table, [])
        chosen = _choose_columns(table, columns or {})
    return chosen, [name for name in table.names if name not in chosen.values()]


def read_bytes(path: Path, limits: Limits) -> bytes:
    """Read the file once. Everything after this uses these bytes, so it can't change halfway."""
    too_large = unsupported(
        f"The file is larger than {limits.max_mb:,} MB, which is the limit. Keep fewer rows or "
        "columns, or raise OFFDIAGONAL_MAX_MB."
    )
    try:
        if not path.is_file():
            raise unsupported("There is no such file. Check the name and the folder.")
        if path.stat().st_size > limits.max_bytes:
            raise too_large
        with path.open("rb") as file:
            data = file.read(limits.max_bytes + 1)  # it may have grown since we looked
    except (OSError, ValueError) as error:
        if isinstance(error, LoadError):
            raise
        raise unsupported(
            f"The file can't be opened ({type(error).__name__}). It may be open in another "
            "program, or you may not have permission to read it."
        ) from error
    if len(data) > limits.max_bytes:
        raise too_large
    if not data.strip():
        raise unsupported("The file is empty.")
    return data


def _name_columns(table: RawTable, warnings: list[str]) -> None:
    """Give every column a different name that isn't blank."""
    seen: set[str] = set()
    for place, original in enumerate(table.names):
        # pandas writes its row numbers into a column without a name.
        name = _repair(original) if original.strip() else f"column {place + 1}"
        if name in seen:
            number = 2
            while f"{name} ({number})" in seen:
                number += 1
            warnings.append(
                f"More than one column is called {quote(name)}. The first one keeps the name and "
                f"another became {quote(f'{name} ({number})')}."
            )
            name = f"{name} ({number})"
        seen.add(name)
        if original in table.nested:
            table.nested.add(name)
        table.names[place] = name


def _choose_columns(table: RawTable, wanted: Mapping[str, str]) -> dict[str, str]:
    """Decide which column is which field. Only exact names count, or the caller's own mapping."""
    if TEXT in wanted and IMAGE in wanted:
        raise LoadError(
            "COLUMNS_MISSING",
            "A run is about texts or about images, so map text or image, and not both.",
        )
    if unknown := [name for name in wanted if name not in (*FIELDS, IMAGE)]:
        raise LoadError(
            "COLUMNS_MISSING",
            f"{quote(unknown[0])} can't be mapped. The names that can are {', '.join(FIELDS)}. "
            "Every other column is kept as extra information.",
        )
    chosen = dict(wanted)
    absent = [name for name in wanted.values() if name not in table.names]
    if absent:
        raise LoadError(
            "COLUMNS_MISSING",
            f"The file has no column {quote(absent[0])}. {_describe_columns(table.names)}",
        )
    if len(set(chosen.values())) < len(chosen):
        raise LoadError("COLUMNS_MISSING", "Two fields can't use the same column.")
    # A file with a text is about texts, unless the caller says otherwise. So a column of images
    # beside them stays what it always was: extra information.
    is_image = IMAGE in wanted or (
        TEXT not in chosen and TEXT not in table.names and IMAGE in table.names
    )
    item = IMAGE if is_image else TEXT
    for name in (item, *FIELDS[1:]):
        if name not in chosen and name in table.names and name not in chosen.values():
            chosen[name] = name

    if missing := [name for name in (item, *REQUIRED) if name not in chosen]:
        free = [name for name in table.names if name not in chosen.values()]
        suggestion = _suggest_columns(missing, free)
        advice = (
            f"Suggested mapping: {json.dumps(suggestion, ensure_ascii=False)}. Check with the user "
            "that it is right, then pass it as columns."
            if suggestion
            else "Pass columns to say which of them to use."
        )
        raise LoadError(
            "COLUMNS_MISSING",
            f"The file has no column called {' or '.join(missing)}. "
            f"{_describe_columns(table.names)} {advice}",
        )
    for name in (item, *REQUIRED):
        if chosen[name] in table.nested:
            raise unsupported(
                f"The column {quote(chosen[name])} holds lists or objects. Each {item} and each "
                "label must be a single value."
            )
    return chosen


def _suggest_columns(missing: Iterable[str], names: Sequence[str]) -> dict[str, str]:
    suggestion: dict[str, str] = {}
    free = {
        "".join(char for char in name.casefold() if char.isalnum()): name
        for name in reversed(names)  # so that the first of several wins
        if name.isprintable() and len(name) <= MAX_NAME
    }
    for field in missing:
        for other in OTHER_NAMES[field]:
            if other in free:
                suggestion[field] = free.pop(other)
                break
    if TEXT in missing and TEXT not in suggestion:
        if found := next((free[name] for name in OTHER_IMAGE_NAMES if name in free), None):
            suggestion = {IMAGE: found, **suggestion}
    return suggestion


def _describe_columns(names: Sequence[str]) -> str:
    listed = ", ".join(quote(name) for name in names[:NAMES_IN_MESSAGE])
    more = f" and {len(names) - NAMES_IN_MESSAGE} more" if len(names) > NAMES_IN_MESSAGE else ""
    return f"Its columns are {listed}{more}."


def _build_rows(
    table: RawTable, chosen: Mapping[str, str], warnings: list[str], *, guess_types: bool
) -> dict[str, list[Any]]:
    source = dict(zip(table.names, table.columns, strict=True))
    item = IMAGE if IMAGE in chosen else TEXT
    required = zip(*(source[chosen[name]] for name in (item, *REQUIRED)), strict=True)
    usable = [
        place
        for place, values in enumerate(required)
        if not any(is_missing(value) for value in values)
    ]
    if left_out := len(table.row_numbers) - len(usable):
        warnings.append(f"Left out {count(left_out, 'row')} without {A[item]} or a label.")
    if not usable:
        raise unsupported(f"Every row lacks {A[item]} or a label. Check which columns were used.")

    def pick(name: str) -> list[Value]:
        column = source[name]
        return [column[place] for place in usable]

    texts = [_as_text(value) for value in pick(chosen[item])]
    if too_long := sum(len(text) > MAX_TEXT for text in texts):
        warnings.append(f"Cut {count(too_long, item)} to {MAX_TEXT:,} characters.")
    y_true, y_pred = _match_labels(pick(chosen["y_true"]), pick(chosen["y_pred"]), warnings)
    row_numbers = [str(table.row_numbers[place]) for place in usable]

    extra = [name for name in table.names if name not in chosen.values()]
    ids = row_numbers
    if "id" in chosen:
        given = pick(chosen["id"])
        as_text = [_as_text(value) for value in given]
        if any(is_missing(value) for value in given) or len(set(as_text)) < len(as_text):
            warnings.append(
                f"Some IDs in {quote(chosen['id'])} are missing or used twice, so rows are "
                "identified by their number in the file."
            )
            extra.append(chosen["id"])
        else:
            ids = as_text

    rows: dict[str, list[Any]] = {
        "id": ids,
        item: [text[:MAX_TEXT] for text in texts],
        "y_true": y_true,
        "y_pred": y_pred,
    }
    if "confidence" in chosen:
        confidence = _as_confidence(pick(chosen["confidence"]))
        if confidence is None:
            warnings.append(
                f"The column {quote(chosen['confidence'])} is not used as confidence, because "
                "not every value is a number from 0 to 1."
            )
            extra.append(chosen["confidence"])
        else:
            rows["confidence"] = confidence

    if nested := [name for name in extra if name in table.nested]:
        listed = ", ".join(quote(name) for name in nested[:EXAMPLES_IN_WARNING])
        warnings.append(f"Left out {count(len(nested), 'column')} of lists or objects: {listed}.")
    for name in extra:
        if name not in table.nested:
            rows[_metadata_name(name, rows)] = _tidy(pick(name), guess_types=guess_types)
    return rows


def _metadata_name(name: str, taken: Mapping[str, object]) -> str:
    """The prefix keeps a column called y_true apart from the real one."""
    base = f"meta.{clean(name, MAX_NAME) or 'column'}"
    result, number = base, 2
    while result in taken:
        result, number = f"{base} ({number})", number + 1
    return result


def _match_labels(
    true: list[Value], pred: list[Value], warnings: list[str]
) -> tuple[list[str], list[str]]:
    """Make both columns text, and spell equal numbers the same."""
    if _are_numbers(true) != _are_numbers(pred):
        warnings.append("One label column holds numbers and the other text. Compared both as text.")
    y_true, y_pred = [_as_text(value) for value in true], [_as_text(value) for value in pred]

    # Whole numbers become 1.0 as soon as a tool such as pandas meets one missing value.
    labels = {*y_true, *y_pred}
    same = {
        label: match[1]
        for label in labels
        if (match := WHOLE_NUMBER.fullmatch(label)) and match[1] in labels
    }
    if same:
        long, short = min(same.items())
        warnings.append(f"Labels such as {quote(short)} and {quote(long)} were taken as equal.")
    return [same.get(label, label) for label in y_true], [same.get(name, name) for name in y_pred]


def _are_numbers(values: Iterable[Value]) -> bool:
    return any(isinstance(value, int | float) and not isinstance(value, bool) for value in values)


def _as_text(value: Value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return _repair(str(value))


def _repair(text: str) -> str:
    """JSON can hold halves of characters, which can't be saved in any file."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return text.encode("utf-8", "replace").decode("utf-8")
    return text


def _as_confidence(values: Iterable[Value]) -> list[float | None] | None:
    result: list[float | None] = []
    for value in values:
        if is_missing(value):
            result.append(None)
            continue
        if value is None or isinstance(value, bool):
            return None
        try:
            number = float(value)
        except (ValueError, OverflowError):
            return None
        if not 0 <= number <= 1:  # also refuses "not a number"
            return None
        result.append(number)
    return result


def _tidy(values: list[Value], *, guess_types: bool) -> list[Any]:
    """Give a column of extra information one type: yes/no, number or text."""
    present = [value for value in values if not is_missing(value)]
    if all(isinstance(value, bool) for value in present):
        return [None if is_missing(value) else value for value in values]
    if all(isinstance(value, int | float) and not isinstance(value, bool) for value in present):
        return [_as_number(value) for value in values]
    if guess_types:
        words = {str(value).strip().lower() for value in present}
        if words <= {"true", "false"}:
            return [
                None if is_missing(value) else str(value).strip().lower() == "true"
                for value in values
            ]
        if all(NUMBER.fullmatch(word) for word in words):
            return [_as_number(value) for value in values]
    return [None if is_missing(value) else _as_text(value)[:MAX_TEXT] for value in values]


def _as_number(value: Value) -> float | None:
    if value is None or is_missing(value):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _check_rows(rows: Mapping[str, list[Any]], warnings: list[str]) -> int:
    """Look for signs that the file isn't what the user thinks. Returns the number of errors."""
    item = TEXT if TEXT in rows else IMAGE
    texts: list[str] = rows[item]
    y_true: list[str] = rows["y_true"]
    y_pred: list[str] = rows["y_pred"]
    n_rows = len(texts)
    n_errors = sum(true != pred for true, pred in zip(y_true, y_pred, strict=True))
    if n_errors == 0:
        raise LoadError(
            "NO_ERRORS_FOUND",
            "Every prediction equals its true label, so there are no errors to look at. Check "
            "that y_pred isn't a copy of y_true.",
        )
    if n_errors == n_rows:
        warnings.append(
            "Every prediction is wrong. The two label columns may use different names for the "
            "same labels."
        )

    spellings: defaultdict[str, set[str]] = defaultdict(set)
    for label in {*y_true, *y_pred}:
        spellings[normalise(label)].add(label)
    if alike := sorted(sorted(group) for group in spellings.values() if len(group) > 1):
        listed = "; ".join(
            " and ".join(quote(label) for label in group[:EXAMPLES_IN_WARNING])
            for group in alike[:EXAMPLES_IN_WARNING]
        )
        warnings.append(
            f"Some labels differ only in capitals or spaces, and count as different: {listed}."
        )

    normal = [normalise(text) for text in texts]
    labels_of: defaultdict[str, set[str]] = defaultdict(set)
    for text, label in zip(normal, y_true, strict=True):
        labels_of[text].add(label)
    if unclear := sum(len(labels) > 1 for labels in labels_of.values()):
        warnings.append(
            f"{count(unclear, item)} {'has' if unclear == 1 else 'have'} more than one true "
            "label in different rows. That is a labelling problem worth looking at."
        )

    if len(labels_of) == 1:
        warnings.append(f"All {item}s are the same, so the map shows a single spot.")
    elif n_rows < MIN_ROWS_FOR_UMAP:
        warnings.append(
            f"With fewer than {MIN_ROWS_FOR_UMAP} rows, the map uses a simpler method (PCA)."
        )
    if n_rows < FEW_ROWS or n_errors < FEW_ERRORS:
        warnings.append(
            f"This is little data: {count(n_rows, 'row')} with {count(n_errors, 'error')}. Half "
            "is kept for testing, so few patterns can be confirmed."
        )
    if item == TEXT and sum(map(_lacks_spaces, normal)) > n_rows / 5:
        warnings.append(
            "Many texts are in a language written without spaces, so word counts are unreliable. "
            "The map is not affected: it compares short runs of characters."
        )
    return n_errors


def _lacks_spaces(text: str) -> bool:
    start = text[:500]
    letters = sum(unicodedata.category(char).startswith("L") for char in start)
    return len(WITHOUT_SPACES.findall(start)) > letters / 2


def quote(text: str) -> str:
    """Python's own way of writing a text shows spaces at the ends and most invisible characters.

    The rest are written out here.
    """
    shown = repr(text if len(text) <= MAX_NAME else text[: MAX_NAME - 1] + "…")
    return "".join(
        char.encode("unicode_escape").decode() if is_invisible(char) else char for char in shown
    )

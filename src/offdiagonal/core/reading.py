"""Turns the bytes of a CSV, JSONL or Parquet file into columns of plain values.

This module knows about file formats and nothing about labels: see loading.py for that. The file
comes from outside, so everything has a limit, and every problem becomes a LoadError.
"""

# pyarrow ships without full type information, so its results are unknown to pyright.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

import csv
import io
import json
import math
import os
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

import pyarrow as pa
import pyarrow.parquet as pq

MAX_TEXT = 20_000  # characters kept of any value
MAX_COLUMNS = 200
MAX_ROW = 10_000_000  # characters in one row of a CSV or JSONL file
LINES_FOR_NAMES = 100
UNPACKED_FACTOR = 5  # a compressed file may unpack to this many times the size limit
DELIMITERS = ",;\t|"

FileKind = Literal["csv", "jsonl", "parquet"]
LoadErrorCode = Literal[
    "PATH_NOT_ALLOWED",
    "UNSUPPORTED_FILE",
    "COLUMNS_MISSING",
    "NO_ERRORS_FOUND",
    "NOT_COMPARABLE",
]

# A text, a number or a yes/no. None is a missing value.
type Value = str | int | float | bool | None


class LoadError(ValueError):
    """The file can't be used. The message says what to do.

    It never quotes a row or the file's path. PATH_NOT_ALLOWED does name the allowed folders.
    """

    def __init__(self, code: LoadErrorCode, message: str) -> None:
        super().__init__(message)
        self.code: LoadErrorCode = code


def unsupported(message: str) -> LoadError:
    return LoadError("UNSUPPORTED_FILE", message)


@dataclass(frozen=True)
class Limits:
    max_mb: int = 200
    max_rows: int = 50_000
    max_images: int = 10_000

    @property
    def max_bytes(self) -> int:
        return self.max_mb * 1_000_000

    @classmethod
    def from_environment(cls) -> "Limits":
        return cls(
            max_mb=whole_number_setting("OFFDIAGONAL_MAX_MB", cls.max_mb),
            max_rows=whole_number_setting("OFFDIAGONAL_MAX_ROWS", cls.max_rows),
            max_images=whole_number_setting("OFFDIAGONAL_MAX_IMAGES", cls.max_images),
        )

    def check_rows(self, n_rows: int) -> None:
        if n_rows > self.max_rows:
            raise unsupported(
                f"The file has more than {self.max_rows:,} rows, which is the limit. Use a random "
                "sample of the rows, or raise OFFDIAGONAL_MAX_ROWS."
            )


def whole_number_setting(name: str, default: int) -> int:
    text = os.environ.get(name, "").strip()
    if not text:
        return default
    if text.isascii() and text.isdigit() and 0 < len(text) < 10 and int(text) > 0:
        return int(text)
    raise unsupported(f"The setting {name} must be a whole number above 0.")


@dataclass
class RawTable:
    names: list[str] = field(default_factory=list[str])
    columns: list[list[Value]] = field(default_factory=list[list[Value]])
    nested: set[str] = field(default_factory=set[str])  # columns of lists or objects, left empty
    row_numbers: list[int] = field(default_factory=list[int])  # place in the file, from 1
    warnings: list[str] = field(default_factory=list[str])


def read_table(data: bytes, kind: FileKind, limits: Limits) -> RawTable:
    """Read a whole file. Raises only LoadError."""
    match kind:
        case "csv":
            table = _read_csv(data, limits)
        case "jsonl":
            table = _read_jsonl(data, limits)
        case "parquet":
            table = _read_parquet(data, limits)
    if not table.row_numbers:
        raise unsupported("The file has no rows of data.")
    return table


def read_names(data: bytes, kind: FileKind, limits: Limits) -> tuple[RawTable, bool]:
    """Read only the names of the columns, which is quick for a file of any size.

    The second value is False if there may be more names further on. Every line of a JSONL file
    can have its own, and we look at the first few.
    """
    if kind == "jsonl":
        start = io.BytesIO(data)
        lines = [line for line in (start.readline() for _ in range(LINES_FOR_NAMES)) if line]
        complete = start.tell() >= len(data)
        try:
            return _read_jsonl(b"".join(lines), limits), complete
        except LoadError:
            if complete:
                raise
            return RawTable(), False  # the rest of the file may be better
    if kind == "csv":
        with _open_text(data) as file:
            delimiter = _find_delimiter(file)
            try:
                rows = csv.reader(_LimitedLines(file), delimiter=delimiter, strict=True)
                names = next((row for row in rows if row), [])
            except csv.Error as error:
                raise _damaged_csv(1, error) from error
        _check_columns(len(names))
        return RawTable(names=names), True
    return _read_parquet(data, limits, names_only=True), True


def _check_columns(n_columns: int) -> None:
    if n_columns > MAX_COLUMNS:
        raise unsupported(
            f"The file has more than {MAX_COLUMNS} columns. Keep the text, the two labels and the "
            "few columns you want to use, and leave out things like embeddings."
        )


@contextmanager
def _open_text(data: bytes) -> Generator[io.TextIOWrapper]:
    """Decode while reading, so a large file is not in memory twice."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        encoding = "utf-16"
    else:
        encoding = "utf-8-sig"  # also removes a byte-order mark, if there is one
    try:
        # newline="" leaves line breaks inside quoted CSV cells as they are.
        yield io.TextIOWrapper(io.BytesIO(data), encoding=encoding, newline="")
    except UnicodeError as error:
        raise unsupported(
            f"The file is not in UTF-8. {_guess_encoding(data)} Save it again as UTF-8. In Excel, "
            'choose "CSV UTF-8" under Save As.'
        ) from error


class _LimitedLines(Iterator[str]):
    """The lines of a file, for reading it row by row without ever holding a giant row.

    A row takes far more memory as separate values than as text: 200 MB of `[],[],[]` on one line
    would take 5 GB. Call row_done() after each row, because one row can span many lines.
    """

    def __init__(self, file: io.TextIOWrapper) -> None:
        self._file = file
        self._used = 0

    def __next__(self) -> str:
        line = self._file.readline(MAX_ROW + 1)
        if not line:
            raise StopIteration
        self._used += len(line)
        if self._used > MAX_ROW:
            raise unsupported(
                f"One row of the file has more than {MAX_ROW:,} characters. Leave out things like "
                "embeddings. In a CSV file, a quote that is never closed can also be the cause."
            )
        return line

    def row_done(self) -> None:
        self._used = 0


def _guess_encoding(data: bytes) -> str:
    start = data[:100_000]
    if start.count(0) > len(start) // 5:
        return "It is probably UTF-16."
    try:
        start.decode("cp1252")
    except UnicodeDecodeError:
        return "Its encoding could not be recognised."
    return "It is probably Windows-1252, which older versions of Excel use."


def _report_broken_rows(table: RawTable, broken: list[int], hint: str) -> None:
    """A few broken rows are left out. A file that is mostly broken is something else entirely."""
    if not broken:
        return
    if len(broken) >= len(table.row_numbers):
        raise unsupported(
            f"{len(broken):,} rows could not be read, the first of them row {broken[0]:,}. {hint}"
        )
    table.warnings.append(
        f"{count(len(broken), 'row')} could not be read and {_were(len(broken))} left out, the "
        f"first of them row {broken[0]:,}. {hint}"
    )


def count(n: int, noun: str) -> str:
    return f"{n:,} {noun}{'' if n == 1 else 's'}"


def _were(n: int) -> str:
    return "was" if n == 1 else "were"


def _read_csv(data: bytes, limits: Limits) -> RawTable:
    table = RawTable()
    broken: list[int] = []
    with _open_text(data) as file:
        delimiter = _find_delimiter(file)
        lines = _LimitedLines(file)
        # strict: a quote that is never closed would otherwise swallow the rest of the file.
        reader = csv.reader(lines, delimiter=delimiter, strict=True)

        def next_rows() -> Iterator[list[str]]:
            for row in reader:
                lines.row_done()
                if row:
                    yield row

        try:
            rows = next_rows()
            table.names = next(rows, [])
            _check_columns(len(table.names))
            table.columns = [[] for _ in table.names]
            for number, row in enumerate(rows, start=1):
                limits.check_rows(number)
                # Usually an unquoted comma in the text, which pushes the labels into the wrong
                # columns. Guessing which comma it was could invent a wrong label.
                if len(row) != len(table.names):
                    broken.append(number)
                    continue
                table.row_numbers.append(number)
                for column, value in zip(table.columns, row, strict=True):
                    column.append(value[: MAX_TEXT + 1])
        except csv.Error as error:
            raise _damaged_csv(reader.line_num, error) from error
    if delimiter != ",":
        name = {";": "semicolons", "\t": "tabs", "|": "vertical bars"}[delimiter]
        table.warnings.append(f"The columns were read as separated by {name}, not commas.")
    _report_broken_rows(
        table, broken, "They have a different number of cells than the header. Put texts in quotes."
    )
    return table


def _damaged_csv(line: int, error: csv.Error) -> LoadError:
    return unsupported(
        f"The CSV file is damaged near line {line:,} ({error}). Often a text holds a quote that is "
        "not doubled."
    )


def _find_delimiter(file: io.TextIOWrapper) -> str:
    """The one that splits the header into the most columns. Excel's choice depends on the
    country it is set to."""
    csv.field_size_limit(2**31 - 1)  # the default refuses long texts, and we cut them ourselves
    header = next(_filled(_LimitedLines(file)), "")
    file.seek(0)
    return max(DELIMITERS, key=lambda one: len(next(csv.reader([header], delimiter=one), [])))


def _read_jsonl(data: bytes, limits: Limits) -> RawTable:
    table = RawTable()
    broken: list[int] = []
    columns: dict[str, list[Value]] = {}
    with _open_text(data) as file:
        number = 0
        for line in _filled(_LimitedLines(file)):
            number += 1
            limits.check_rows(number)
            try:
                record = json.loads(line)
            except (ValueError, RecursionError):
                record = None
            if not isinstance(record, dict):
                broken.append(number)
                continue
            n_before = len(table.row_numbers)
            table.row_numbers.append(number)
            for name, value in record.items():
                if name not in columns:
                    _check_columns(len(columns) + 1)
                    columns[name] = [None] * n_before
                if isinstance(value, dict | list):
                    table.nested.add(name)
                    value = None
                columns[name].append(value[: MAX_TEXT + 1] if isinstance(value, str) else value)
            for column in columns.values():
                if len(column) == n_before:  # this record doesn't have it
                    column.append(None)
    table.names, table.columns = list(columns), list(columns.values())
    _report_broken_rows(table, broken, "Each line must be one JSON object, such as {...}.")
    return table


def _filled(lines: _LimitedLines) -> Iterator[str]:
    """The lines that aren't blank, each of them a row of its own."""
    for line in lines:
        lines.row_done()
        if line.strip():
            yield line


def _read_parquet(data: bytes, limits: Limits, *, names_only: bool = False) -> RawTable:
    try:
        source = pa.BufferReader(data)
        schema = pq.read_schema(source)
        # Texts are read as a list of distinct values plus a number per row. Otherwise one long
        # text that is repeated in every row would be tiny in the file and enormous in memory.
        texts = [
            name
            for name, kind in zip(schema.names, schema.types, strict=True)
            if pa.types.is_string(kind) or pa.types.is_large_string(kind)
        ]
        file = pq.ParquetFile(source, read_dictionary=texts)
        about = file.metadata
        limits.check_rows(about.num_rows)
        _check_columns(len(schema.names))
        unpacked = sum(about.row_group(n).total_byte_size for n in range(about.num_row_groups))
        if unpacked > UNPACKED_FACTOR * limits.max_bytes:
            raise unsupported("The file is too large once it is unpacked. Keep fewer columns.")

        table = RawTable(names=list(schema.names))
        if names_only:
            nested = zip(schema.names, schema.types, strict=True)
            table.nested = {name for name, kind in nested if pa.types.is_nested(kind)}
            return table
        content = file.read()
        table.row_numbers = list(range(1, content.num_rows + 1))
        for name, column in zip(table.names, content.columns, strict=True):
            if pa.types.is_nested(column.type):
                table.nested.add(name)
                table.columns.append([None] * content.num_rows)
            else:
                table.columns.append([value for chunk in column.chunks for value in _values(chunk)])
    except LoadError:
        raise
    # pyarrow has many kinds of error for damaged files, and most inherit from these.
    except (pa.ArrowException, OSError, ValueError, TypeError, OverflowError, LookupError) as error:
        raise unsupported(
            f"The Parquet file can't be read ({type(error).__name__}). It may be damaged."
        ) from error
    return table


def _values(chunk: Any) -> list[Value]:
    if pa.types.is_dictionary(chunk.type):
        distinct = [_plain(value) for value in chunk.dictionary.to_pylist()]
        return [None if place is None else distinct[place] for place in chunk.indices.to_pylist()]
    return [_plain(value) for value in chunk.to_pylist()]


def _plain(value: Any) -> Value:
    """Dates, decimals and the like become text."""
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, bytes):
        value = value[: 4 * MAX_TEXT].decode("utf-8", "replace")
    return str(value)[: MAX_TEXT + 1]


def is_missing(value: Value) -> bool:
    if isinstance(value, str):
        return not value.strip()
    return value is None or (isinstance(value, float) and math.isnan(value))

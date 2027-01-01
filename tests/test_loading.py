import csv
import hashlib
import io
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from offdiagonal.core import loading, project
from offdiagonal.core.loading import Predictions, check_columns, load_predictions
from offdiagonal.core.reading import MAX_TEXT, Limits, LoadError
from offdiagonal.core.split import split_rows
from offdiagonal.core.store import Store
from offdiagonal.worker import process_run

type Table = dict[str, list[Any]]
type Load = Callable[..., Predictions]


def table(n_rows: int = 300, n_errors: int = 60, **more: list[Any]) -> Table:
    """A file with nothing to warn about."""
    return {
        "text": [f"ticket about subject {row}" for row in range(n_rows)],
        "y_true": ["billing"] * n_rows,
        "y_pred": ["returns" if row < n_errors else "billing" for row in range(n_rows)],
        **more,
    }


def as_csv(data: Table, delimiter: str = ",") -> bytes:
    file = io.StringIO(newline="")
    writer = csv.writer(file, delimiter=delimiter)
    writer.writerow(data)
    writer.writerows(zip(*data.values(), strict=True))
    return file.getvalue().encode("utf-8")


def as_jsonl(data: Table) -> bytes:
    rows = zip(*data.values(), strict=True)
    return "".join(json.dumps(dict(zip(data, row, strict=True))) + "\n" for row in rows).encode()


def as_parquet(data: Table, **options: Any) -> bytes:
    file = io.BytesIO()
    content: Any = pa.Table.from_pydict(data)  # pyright: ignore
    pq.write_table(content, file, **options)  # pyright: ignore[reportUnknownMemberType]
    return file.getvalue()


@pytest.fixture
def load(tmp_path: Path) -> Load:
    def load(content: bytes, kind: str = "csv", **options: Any) -> Predictions:
        path = tmp_path / f"secret-folder.{kind}"
        path.write_bytes(content)
        return load_predictions(path, **options)

    return load


def error_from(load: Load, content: bytes, kind: str = "csv", **options: Any) -> LoadError:
    with pytest.raises(LoadError) as caught:
        load(content, kind, **options)
    return caught.value


# Every kind of file


@pytest.mark.parametrize(
    ("kind", "write"), [("csv", as_csv), ("jsonl", as_jsonl), ("parquet", as_parquet)]
)
def test_all_kinds_of_file_give_the_same_rows(
    load: Load, kind: str, write: Callable[[Table], bytes]
) -> None:
    data = table(
        id=[f"T-{n}" for n in range(300)],
        confidence=[0.5] * 300,
        words=[n for n in range(300)],
        urgent=[n % 2 == 0 for n in range(300)],
        channel=["chat"] * 300,
    )
    content = write(data)
    loaded = load(content, kind)
    renamed = {f"meta.{name}": data.pop(name) for name in ("words", "urgent", "channel")}
    assert loaded.rows == data | renamed
    assert loaded.n_errors == 60
    assert loaded.warnings == ()
    assert loaded.source_sha256 == hashlib.sha256(content).hexdigest()


def test_without_ids_rows_get_their_number_in_the_file(load: Load) -> None:
    data = table()
    data["text"][1] = ""
    assert load(as_csv(data)).rows["id"][:3] == ["1", "3", "4"]


def test_a_loaded_file_can_be_processed(load: Load, tmp_path: Path) -> None:
    data = table(12, 5, channel=["chat", None] * 6)
    data["text"][0] = "half a character: \ud800"
    loaded = load(as_jsonl(data), "jsonl")
    store = Store(tmp_path / "home")
    run = store.create_run("Test", "file.jsonl", loaded.source_sha256, {"seed": 0})
    store.save_rows(run.run_id, loaded.rows)
    run = process_run(store, run.run_id)
    assert (run.status, run.n_rows, run.n_errors) == ("ready", 12, 5)


# Columns


def test_missing_columns_come_with_a_suggestion_that_works(load: Load) -> None:
    data = table()
    content = as_csv(
        {"Message": data["text"], "True Label": data["y_true"], "prediction": data["y_pred"]}
    )
    error = error_from(load, content)
    assert error.code == "COLUMNS_MISSING"
    assert "'Message', 'True Label', 'prediction'" in str(error)
    suggestion = json.loads(str(error).split("Suggested mapping: ")[1].split("}")[0] + "}")
    assert suggestion == {"text": "Message", "y_true": "True Label", "y_pred": "prediction"}
    assert load(content, columns=suggestion).columns == suggestion


@pytest.mark.parametrize(
    ("columns", "hint"),
    [
        ({"text": "nope"}, "no column 'nope'"),
        ({"label": "text"}, "'label' can't be mapped"),
        ({"y_true": "text", "y_pred": "text"}, "same column"),
    ],
)
def test_a_wrong_mapping_is_explained(load: Load, columns: dict[str, str], hint: str) -> None:
    error = error_from(load, as_csv(table()), columns=columns)
    assert error.code == "COLUMNS_MISSING"
    assert hint in str(error)


def test_unusual_column_names(load: Load) -> None:
    data = table()
    rows = [["", "text", "y_true", "y_pred", "note", "note"]]
    rows += [
        [str(n), text, "a", "b", "first", "second"] for n, text in enumerate(data["text"], start=10)
    ]
    file = io.StringIO(newline="")
    csv.writer(file).writerows(rows)
    loaded = load(file.getvalue().encode())
    assert loaded.rows["meta.column 1"][0] == 10
    assert loaded.rows["meta.note"][0] == "first"
    assert loaded.rows["meta.note (2)"][0] == "second"
    assert "More than one column is called 'note'" in loaded.warnings[0]


def test_extra_columns_get_one_type(load: Load) -> None:
    n = 300
    data = table(
        code=["007"] * n,
        long=["12345678901234567890"] * n,
        price=["1.50", "", "-3"] * 100,
        flag=["True", "false", ""] * 100,
        mixed=["1", "x"] * 150,
    )
    rows = load(as_csv(data)).rows
    assert rows["meta.code"][0] == "007"
    assert rows["meta.long"][0] == "12345678901234567890"
    assert rows["meta.price"][:3] == [1.5, None, -3]
    assert rows["meta.flag"][:3] == [True, False, None]
    assert rows["meta.mixed"][:2] == ["1", "x"]


def test_lists_are_left_out_or_refused(load: Load) -> None:
    data = table(vector=[[0.1, 0.2]] * 300)
    for write, kind in ((as_jsonl, "jsonl"), (as_parquet, "parquet")):
        loaded = load(write(data), kind)
        assert loaded.warnings == ("Left out 1 column of lists or objects: 'vector'.",)
        assert "meta.vector" not in loaded.rows
        error = error_from(load, write(data), kind, columns={"text": "vector"})
        assert "holds lists" in str(error)


@pytest.mark.parametrize("values", [["0.5", "87"], ["0.5", "high"], ["-0.1", "0.2"]])
def test_confidence_that_is_not_from_0_to_1_becomes_extra_information(
    load: Load, values: list[str]
) -> None:
    loaded = load(as_csv(table(confidence=values * 150)))
    assert "confidence" not in loaded.rows
    assert "meta.confidence" in loaded.rows
    assert "not used as confidence" in loaded.warnings[0]


# Limits


def test_the_size_limit_applies_before_reading(tmp_path: Path) -> None:
    path = tmp_path / "large.csv"
    with path.open("wb") as file:
        file.truncate(2_000_001)  # a sparse file, so it takes no space
    with pytest.raises(LoadError, match="larger than 2 MB"):
        load_predictions(path, limits=Limits(max_mb=2))


@pytest.mark.parametrize(
    ("kind", "write"), [("csv", as_csv), ("jsonl", as_jsonl), ("parquet", as_parquet)]
)
def test_the_row_limit(load: Load, kind: str, write: Callable[[Table], bytes]) -> None:
    content = write(table())
    assert len(load(content, kind, limits=Limits(max_rows=300)).rows["id"]) == 300
    error = error_from(load, content, kind, limits=Limits(max_rows=299))
    assert "more than 299 rows" in str(error)


@pytest.mark.parametrize(
    ("kind", "write"), [("csv", as_csv), ("jsonl", as_jsonl), ("parquet", as_parquet)]
)
def test_very_long_texts_are_cut(load: Load, kind: str, write: Callable[[Table], bytes]) -> None:
    data = table()
    data["text"][0] = "x" * 5_000_000
    data["text"][1] = "y" * MAX_TEXT
    loaded = load(write(data), kind)
    assert [len(text) for text in loaded.rows["text"][:2]] == [MAX_TEXT, MAX_TEXT]
    assert loaded.warnings == ("Cut 1 text to 20,000 characters.",)


def test_a_parquet_file_that_unpacks_to_far_more_is_refused(load: Load) -> None:
    data = table(filler=[f"{row}{'x' * 100_000}" for row in range(300)])
    content = as_parquet(data, compression="zstd", use_dictionary=False)
    assert len(content) < 1_000_000
    error = error_from(load, content, "parquet", limits=Limits(max_mb=1))
    assert "too large once it is unpacked" in str(error)


def test_too_many_columns_are_refused(load: Load) -> None:
    data = table() | {f"dimension {n}": [0] * 300 for n in range(200)}
    for write, kind in ((as_csv, "csv"), (as_jsonl, "jsonl"), (as_parquet, "parquet")):
        assert "more than 200 columns" in str(error_from(load, write(data), kind))


def test_limits_come_from_the_settings(load: Load, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OFFDIAGONAL_MAX_ROWS", "10")
    assert "more than 10 rows" in str(error_from(load, as_csv(table())))
    monkeypatch.setenv("OFFDIAGONAL_MAX_ROWS", "many")
    assert "OFFDIAGONAL_MAX_ROWS must be a whole number" in str(error_from(load, b"text"))


# The input rows of the edge case table (spec section 15), in its order


def test_no_errors_at_all(load: Load) -> None:
    error = error_from(load, as_csv(table(n_errors=0)))
    assert error.code == "NO_ERRORS_FOUND"
    assert "isn't a copy of y_true" in str(error)


def test_everything_is_wrong(load: Load) -> None:
    loaded = load(as_csv(table(n_errors=300)))
    assert loaded.n_errors == 300
    assert "Every prediction is wrong" in loaded.warnings[0]


def test_labels_that_differ_only_by_case_or_spaces(load: Load) -> None:
    data = table()
    data["y_pred"][-2:] = ["Billing", "billing "]
    loaded = load(as_csv(data))
    assert loaded.rows["y_pred"][-2:] == ["Billing", "billing "]
    assert loaded.n_errors == 62
    (warning,) = loaded.warnings
    assert "'Billing' and 'billing' and 'billing '" in warning


def test_numbers_in_one_label_column_and_text_in_the_other(load: Load) -> None:
    data = table() | {"y_true": [1.0] * 300, "y_pred": ["2"] * 60 + ["1"] * 240}
    for write, kind in ((as_jsonl, "jsonl"), (as_parquet, "parquet")):
        loaded = load(write(data), kind)
        assert loaded.n_errors == 60
        assert set(loaded.rows["y_true"]) == {"1"}
        assert "Compared both as text" in loaded.warnings[0]
        assert "'1' and '1.0' were taken as equal" in loaded.warnings[1]
    loaded = load(as_csv(data))
    assert loaded.n_errors == 60
    assert "'1' and '1.0' were taken as equal" in loaded.warnings[0]


def test_missing_labels_and_texts(load: Load) -> None:
    data = table()
    data["text"][0] = "  "
    data["y_true"][1] = None
    data["y_pred"][2] = float("nan")
    data["y_pred"][3] = "none"  # a label like any other
    loaded = load(as_jsonl(data), "jsonl")
    assert len(loaded.rows["text"]) == 297
    assert loaded.rows["y_pred"][0] == "none"
    assert loaded.warnings == ("Left out 3 rows without a text or a label.",)


@pytest.mark.parametrize("second", ["T-1", ""])
def test_duplicate_or_missing_ids(load: Load, second: str) -> None:
    ids = ["T-1", second, *[f"T-{n}" for n in range(2, 300)]]
    loaded = load(as_csv(table(ticket=ids)), columns={"id": "ticket"})
    assert loaded.rows["id"][:2] == ["1", "2"]
    assert loaded.rows["meta.ticket"][0] == "T-1"
    assert "identified by their number" in loaded.warnings[0]


def test_duplicate_texts_are_kept_and_share_a_half(load: Load) -> None:
    data = table()
    data["text"][100:200] = ["Same  text", "same text"] * 50
    loaded = load(as_csv(data))
    assert loaded.warnings == ()
    is_error = np.array(loaded.rows["y_true"]) != np.array(loaded.rows["y_pred"])
    confirm = split_rows(loaded.rows["text"], is_error, seed=0)
    assert len(set(confirm[100:200].tolist())) == 1


def test_one_text_with_two_true_labels(load: Load) -> None:
    data = table()
    data["text"][298:] = ["private words", "Private words"]
    data["y_true"][299] = "returns"
    loaded = load(as_csv(data))
    (warning,) = loaded.warnings
    assert warning.startswith("1 text has more than one true label")
    assert "private" not in warning.lower()


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16"])
@pytest.mark.parametrize(("kind", "write"), [("csv", as_csv), ("jsonl", as_jsonl)])
def test_a_byte_order_mark_is_handled(
    load: Load, encoding: str, kind: str, write: Callable[[Table], bytes]
) -> None:
    data = table()
    data["text"][0] = "größer 日本"
    loaded = load(write(data).decode().encode(encoding), kind)
    assert loaded.rows["text"] == data["text"]
    assert loaded.warnings == ()


@pytest.mark.parametrize(
    ("encoding", "hint"), [("cp1252", "probably Windows-1252"), ("utf-16-le", "probably UTF-16")]
)
def test_other_encodings_get_a_clear_error(load: Load, encoding: str, hint: str) -> None:
    data = table()
    data["text"][250] = "größer"
    error = error_from(load, as_csv(data).decode().encode(encoding))
    assert error.code == "UNSUPPORTED_FILE"
    assert hint in str(error)
    assert "UTF-8" in str(error)


def test_extra_columns_that_share_a_name_with_ours(load: Load) -> None:
    data = table()
    content = as_csv(
        {
            "body": data["text"],
            "gold": data["y_true"],
            "y_pred": data["y_pred"],
            "text": ["other text"] * 300,
            "y_true": ["other label"] * 300,
        }
    )
    rows = load(content, columns={"text": "body", "y_true": "gold"}).rows
    assert (rows["text"][0], rows["y_true"][0]) == (data["text"][0], "billing")
    assert (rows["meta.text"][0], rows["meta.y_true"][0]) == ("other text", "other label")


def test_a_file_that_changes_after_loading_does_not_matter(load: Load, tmp_path: Path) -> None:
    content = as_csv(table())
    loaded = load(content)
    (tmp_path / "secret-folder.csv").write_bytes(b"something else")
    assert loaded.rows["text"] == table()["text"]
    assert loaded.source_sha256 == hashlib.sha256(content).hexdigest()


# Small data and languages, from the same table


@pytest.mark.parametrize(("n_rows", "n_errors"), [(199, 60), (300, 39)])
def test_little_data_is_loaded_with_a_warning(load: Load, n_rows: int, n_errors: int) -> None:
    (warning,) = load(as_csv(table(n_rows, n_errors))).warnings
    assert "This is little data" in warning


def test_very_little_data(load: Load) -> None:
    assert loading.MIN_ROWS_FOR_UMAP == project.MIN_ROWS_FOR_UMAP
    assert "PCA" in load(as_csv(table(14, 5))).warnings[0]
    assert "PCA" not in str(load(as_csv(table(15, 5))).warnings)


def test_identical_texts(load: Load) -> None:
    loaded = load(as_csv(table() | {"text": ["Same", "same "] * 150}))
    assert "All texts are the same" in str(loaded.warnings)


def test_languages_without_spaces(load: Load) -> None:
    japanese = ["注文した商品がまだ届きません"] * 100 + [f"ticket {n}" for n in range(200)]
    korean = ["주문한 상품이 아직 오지 않았어요"] * 100 + [f"ticket {n}" for n in range(200)]
    assert "without spaces" in str(load(as_csv(table() | {"text": japanese})).warnings)
    assert load(as_csv(table() | {"text": korean})).warnings == ()


# Damaged files


def test_semicolons_and_tabs_are_recognised(load: Load) -> None:
    data = table()
    data["text"][0] = "one, two, three"
    for delimiter, name in ((";", "semicolons"), ("\t", "tabs"), ("|", "vertical bars")):
        loaded = load(as_csv(data, delimiter))
        assert loaded.rows["text"] == data["text"]
        assert name in loaded.warnings[0]


def test_a_few_broken_rows_are_left_out_and_counted(load: Load) -> None:
    broken_csv = as_csv(table()) + b"hello, I have a comma,billing,returns\nshort\n"
    loaded = load(broken_csv)
    assert len(loaded.rows["text"]) == 300
    assert "2 rows could not be read and were left out, the first of them row 301" in str(
        loaded.warnings
    )
    loaded = load(as_jsonl(table()) + b'[1, 2]\n\n{"text": "cut o', "jsonl")
    assert len(loaded.rows["text"]) == 300
    assert "2 rows could not be read" in loaded.warnings[0]


@pytest.mark.parametrize(
    ("kind", "content", "hint"),
    [
        ("csv", b"", "is empty"),
        ("csv", b" \n\n", "is empty"),
        ("csv", b"text,y_true,y_pred\n", "no rows"),
        ("csv", b"text,y_true,y_pred\n,a,b\n", "Every row lacks"),
        ("csv", b'text,y_true,y_pred\n"never closed,a,b\nx,a,b\n', "damaged near line"),
        ("csv", b"text,y_true,y_pred\na,b\n1,2,3,4\n", "Put texts in quotes"),
        ("jsonl", b"[\n{},\n{}\n]", "one JSON object"),
        ("jsonl", b"[" * 100_000, "one JSON object"),
        ("jsonl", b'{"text": ' + b"9" * 5_000 + b"}", "one JSON object"),
        ("parquet", b"text,y_true,y_pred\n", "Parquet file can't be read"),
        ("parquet", b"PAR1" + b"\0" * 100 + b"PAR1", "Parquet file can't be read"),
        ("json", b"{}", "Only .csv, .jsonl and .parquet"),
        ("pkl", b"", "Only .csv, .jsonl and .parquet"),
    ],
)
def test_unusable_files_say_why(load: Load, kind: str, content: bytes, hint: str) -> None:
    error = error_from(load, content, kind)
    assert error.code == "UNSUPPORTED_FILE"
    assert hint in str(error)
    assert "secret-folder" not in str(error)


def test_a_path_that_is_not_a_file(tmp_path: Path) -> None:
    (tmp_path / "folder.csv").mkdir()
    for name in ("folder.csv", "absent.csv", "nul\0.csv", "x" * 5_000 + ".csv"):
        with pytest.raises(LoadError) as caught:
            load_predictions(tmp_path / name)
        assert str(tmp_path) not in str(caught.value)


GOOD_FILES = {"csv": as_csv(table(20, 5)), "jsonl": as_jsonl(table(20, 5))}
GOOD_FILES["parquet"] = as_parquet(table(20, 5))


@settings(max_examples=150, deadline=None)
@given(st.data())
def test_no_file_gives_anything_but_a_load_error(
    tmp_path_factory: pytest.TempPathFactory, data: st.DataObject
) -> None:
    """Random bytes, and good files with a piece replaced by random bytes."""
    kind = data.draw(st.sampled_from(sorted(GOOD_FILES)))
    good = GOOD_FILES[kind]
    tricky = st.text(',;"\n\r\\{}[]:0.é\0', max_size=40).map(str.encode)
    noise = data.draw(st.binary(max_size=40) | tricky)
    start = data.draw(st.integers(0, len(good)))
    end = data.draw(st.integers(start, min(start + 60, len(good))))
    content = data.draw(st.sampled_from([noise, good[:start] + noise + good[end:], good[:start]]))
    path = tmp_path_factory.getbasetemp() / f"fuzz.{kind}"
    path.write_bytes(content)
    try:
        loaded = load_predictions(path)
    except LoadError as error:
        assert len(str(error)) < 5_000
    else:
        assert len({len(column) for column in loaded.rows.values()}) == 1
        pa.table(loaded.rows)  # pyright: ignore[reportUnknownMemberType] - it can be saved


# Checking only the columns


@pytest.mark.parametrize(
    ("kind", "write"), [("csv", as_csv), ("jsonl", as_jsonl), ("parquet", as_parquet)]
)
def test_the_quick_check_agrees_with_a_full_load(
    load: Load, kind: Any, write: Callable[[Table], bytes]
) -> None:
    data = table(channel=["email"] * 300)
    renamed = {"message" if name == "text" else name: values for name, values in data.items()}
    content = write(renamed)
    limits = Limits()
    chosen, other = check_columns(content, kind, {"text": "message"}, limits)
    assert chosen == load(content, kind, columns={"text": "message"}).columns
    assert other == ["channel"]
    with pytest.raises(LoadError) as quick:
        check_columns(content, kind, None, limits)
    full = error_from(load, content, kind)
    assert (quick.value.code, str(quick.value)) == (full.code, str(full))


def test_the_quick_check_looks_further_in_jsonl_before_it_refuses() -> None:
    """A column may first appear after the lines it looks at, and those may all be damaged."""
    good = as_jsonl(table())
    for start in (b'{"note": "x"}\n' * 200, b"not json\n" * 200):
        chosen, _ = check_columns(start + good, "jsonl", None, Limits())
        assert chosen == {"text": "text", "y_true": "y_true", "y_pred": "y_pred"}
        with pytest.raises(LoadError):
            check_columns(start[:900], "jsonl", None, Limits())


@pytest.mark.parametrize("kind", ["csv", "jsonl", "parquet"])
def test_the_quick_check_of_a_damaged_file_raises_only_load_errors(kind: Any) -> None:
    for content in (b"\x00\xff\xfe" * 50, b'"never closed\n' * 50, b"PAR1", b"\xff\xfe\x00"):
        with pytest.raises(LoadError):
            check_columns(content, kind, None, Limits())

"""Runs and selections on disk: one SQLite database, plus a folder of files per run (section 5.2).

Several server processes can use one data folder at once, so nothing is kept in memory. Every
operation opens its own connection and closes it again.
"""

# pyarrow ships without full type information, so its results are unknown to pyright.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

import errno
import json
import os
import re
import secrets
import shutil
import sqlite3
import sys
import time
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path, PureWindowsPath
from typing import IO, Any, Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray
from platformdirs import user_data_path

BUSY_TIMEOUT_SECONDS = 5  # how long a connection waits for another process to finish writing
STALE_AFTER = timedelta(seconds=60)  # without a heartbeat, a worker counts as gone after this
START_PATIENCE = timedelta(seconds=30)  # how long a new worker may take to claim its run
WORKER_LOG = "worker.log"
REPORT = "report.md"
SOURCE = "source"
IMAGE_FOLDER = "image_folder.txt"
RUN_ID = re.compile(r"run_[0-9a-f]{16}")

INTERRUPTED = (
    "Processing stopped without a reason. The computer may have been restarted, asleep or out of "
    "memory"
)

RunStatus = Literal["queued", "running", "ready", "failed", "cancelled", "interrupted"]
Origin = Literal["view", "agent"]
Severity = Literal["low", "medium", "high"]
ModeStatus = Literal["proposed", "confirmed"]
JsonObject = dict[str, Any]

# Migration number N takes a database from version N-1 to N. Each ends by recording its number.
# Once released, never edit one: people's databases have already run it. Add another instead.
MIGRATIONS = (
    """
    CREATE TABLE runs (
      run_id        TEXT PRIMARY KEY,
      name          TEXT NOT NULL,
      source_name   TEXT NOT NULL,              -- file name only, not the full path
      source_sha256 TEXT NOT NULL,
      config_json   TEXT NOT NULL,              -- seed, embedder, versions
      status        TEXT NOT NULL CHECK (status IN
                    ('queued','running','ready','failed','cancelled','interrupted')),
      stage         TEXT,
      progress      REAL NOT NULL DEFAULT 0,
      error_code    TEXT,
      error_message TEXT,
      worker_pid    INTEGER,
      heartbeat_at  TEXT,
      n_rows        INTEGER,
      n_errors      INTEGER,
      created_at    TEXT NOT NULL
    );

    CREATE TABLE selections (
      selection_id TEXT PRIMARY KEY,
      seq          INTEGER NOT NULL,            -- decides what "latest" means
      run_id       TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
      region_json  TEXT NOT NULL,               -- polygon, cluster or rule
      origin       TEXT NOT NULL CHECK (origin IN ('view','agent')),
      n_rows       INTEGER NOT NULL,            -- explore half only
      n_errors     INTEGER NOT NULL,
      created_at   TEXT NOT NULL,
      UNIQUE (run_id, seq)
    );

    CREATE TABLE tests (                        -- the ledger: rows are only ever added
      test_id      TEXT PRIMARY KEY,
      run_id       TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
      statement    TEXT NOT NULL,
      rule_json    TEXT NOT NULL,               -- canonical form
      rule_sha256  TEXT NOT NULL,
      n_in         INTEGER NOT NULL,
      err_in       INTEGER NOT NULL,
      n_out        INTEGER NOT NULL,
      err_out      INTEGER NOT NULL,
      p_value      REAL NOT NULL,
      created_at   TEXT NOT NULL,
      UNIQUE (run_id, rule_sha256)              -- asking twice is not a new test
    );

    CREATE TABLE failure_modes (
      mode_id     TEXT PRIMARY KEY,
      run_id      TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
      test_id     TEXT REFERENCES tests(test_id),
      name        TEXT NOT NULL,
      notes       TEXT NOT NULL DEFAULT '',
      severity    TEXT NOT NULL CHECK (severity IN ('low','medium','high')),
      status      TEXT NOT NULL CHECK (status IN ('proposed','confirmed')),
      created_at  TEXT NOT NULL,
      updated_at  TEXT NOT NULL,
      UNIQUE (run_id, name)
    );

    PRAGMA user_version = 1;
    """,
    """
    ALTER TABLE runs ADD COLUMN warnings_json TEXT NOT NULL DEFAULT '[]'; -- about the file
    PRAGMA user_version = 2;
    """,
)


class NotFoundError(LookupError):
    """The run or selection does not exist, or the selection belongs to another run."""


class SplitExistsError(RuntimeError):
    """The run already has a split, and a run's split must never change."""


class RunEndedError(RuntimeError):
    """The run has already ended, for example because its worker seemed to be gone."""


class NameTakenError(RuntimeError):
    """The run already has a failure mode with this name, and the user has confirmed it."""


class NewerDatabaseError(RuntimeError):
    """The database was written by a later version of Offdiagonal."""


@dataclass(frozen=True)
class Run:
    run_id: str
    name: str
    source_name: str
    source_sha256: str
    config: JsonObject
    status: RunStatus
    stage: str | None
    progress: float
    error_code: str | None
    error_message: str | None
    worker_pid: int | None
    heartbeat_at: str | None
    n_rows: int | None
    n_errors: int | None
    created_at: str
    warnings: list[str]


@dataclass(frozen=True)
class Selection:
    selection_id: str
    seq: int
    run_id: str
    region: JsonObject
    origin: Origin
    n_rows: int
    n_errors: int
    created_at: str


@dataclass(frozen=True)
class LedgerTest:
    """One tested idea. The counts are of held-out rows."""

    test_id: str
    run_id: str
    statement: str
    rule_json: str  # a rule in canonical form, or the region of a selection
    rule_sha256: str
    n_in: int  # rows that match, and how many of them are wrong
    err_in: int
    n_out: int  # all other rows
    err_out: int
    p_value: float  # not corrected: that depends on the tests that follow
    created_at: str


@dataclass(frozen=True)
class FailureMode:
    """A named pattern. `confirmed` means that the user agreed to it, not that it holds up."""

    mode_id: str
    run_id: str
    test_id: str | None
    name: str
    notes: str
    severity: Severity
    status: ModeStatus
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class Split:
    seed: int
    confirm: NDArray[np.bool_]  # one value per row: False is the explore half


def data_folder() -> Path:
    """OFFDIAGONAL_HOME if set, otherwise the usual place for a program's data.

    Windows is different. An app installed as a package, as Claude Desktop can be, gets a private
    copy of AppData, for itself and the programs it starts. A run built in a terminal would then
    be missing from the chat. A folder directly in the user's home is the same for both.
    """
    if home := os.environ.get("OFFDIAGONAL_HOME"):
        return Path(home)
    if sys.platform == "win32":
        return Path.home() / ".offdiagonal"
    return user_data_path("offdiagonal", appauthor=False)


class Store:
    """All saved state. The object itself only remembers where the data folder is."""

    def __init__(self, folder: Path | None = None) -> None:
        self.folder = folder or data_folder()
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._runs = self.folder / "runs"
        self._runs.mkdir(mode=0o700, exist_ok=True)
        self._database = self.folder / "offdiagonal.db"
        self._database.touch(mode=0o600)  # SQLite would create it readable by other users
        self._migrate()

    @contextmanager
    def connect(self) -> Generator[sqlite3.Connection]:
        """Open a connection with the settings that SQLite does not remember between them."""
        # autocommit=True means Python never opens a transaction behind our back: see _write.
        connection = sqlite3.connect(self._database, timeout=BUSY_TIMEOUT_SECONDS, autocommit=True)
        try:
            connection.row_factory = sqlite3.Row
            _use_write_ahead_log(connection)
            connection.execute("PRAGMA foreign_keys = ON")
            yield connection
        finally:
            connection.close()

    @contextmanager
    def _write(self) -> Generator[sqlite3.Connection]:
        """A transaction that takes the write lock first, and undoes everything on an error.

        A plain BEGIN takes the lock only at the first write. By then another process may have
        changed what we read, and SQLite fails at once instead of waiting.
        """
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
                connection.execute("COMMIT")
            except BaseException:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise

    def _migrate(self) -> None:
        with self.connect() as connection:
            version = _schema_version(connection)
        if version > len(MIGRATIONS):
            raise NewerDatabaseError(
                "The data folder was used by a newer version of Offdiagonal. Update Offdiagonal, "
                "or set OFFDIAGONAL_HOME to a different folder."
            )
        if version == len(MIGRATIONS):
            return
        with self._write() as connection:
            # Read the version again: another process may have migrated while we waited.
            for script in MIGRATIONS[_schema_version(connection) :]:
                connection.executescript(script)

    def create_run(
        self,
        name: str,
        source: str,
        source_sha256: str,
        config: JsonObject,
        rows: Mapping[str, Sequence[Any]] | None = None,
        file: tuple[str, bytes] | None = None,
        image_folder: Path | None = None,
    ) -> Run:
        """Add a queued run and its folder. Only the file name of the source is kept.

        Another process may start on the run as soon as it is listed. So pass the rows here, or
        the type and content of a file for the worker to read: they are saved first. For images,
        `image_folder` is where the file came from. That is kept only until they have been read.
        """
        run_id = f"run_{secrets.token_hex(8)}"
        source_name = PureWindowsPath(source).name  # understands both / and \
        folder = self.run_folder(run_id)
        folder.mkdir(mode=0o700)
        try:
            if rows:
                self.save_rows(run_id, rows)
            if file:
                kind, content = file
                (folder / f"{SOURCE}.{kind}").write_bytes(content)
            if image_folder:
                (folder / IMAGE_FOLDER).write_text(str(image_folder), encoding="utf-8")
            with self._write() as connection:
                row = connection.execute(
                    "INSERT INTO runs (run_id, name, source_name, source_sha256, config_json,"
                    " status, created_at) VALUES (?, ?, ?, ?, ?, 'queued', ?) RETURNING *",
                    (run_id, name, source_name, source_sha256, json.dumps(config), _now()),
                ).fetchone()
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return _run(row)

    def get_run(self, run_id: str) -> Run:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"No such run: {run_id}")
        return _run(row)

    def list_runs(self) -> list[Run]:
        """Every run, newest first."""
        with self.connect() as connection:
            rows = connection.execute("SELECT * FROM runs ORDER BY rowid DESC").fetchall()
        return [_run(row) for row in rows]

    def find_same_run(self, source_sha256: str, config: JsonObject) -> Run | None:
        """The newest run of the same data with the same settings, finished or on its way."""
        for run in self.list_runs():
            if (
                run.status in ("queued", "running", "ready")
                and run.source_sha256 == source_sha256
                and run.config == config
            ):
                return run
        return None

    def next_to_start(self) -> str | None:
        """The oldest waiting run, if nothing is being processed. Whoever gets it must start it.

        Runs whose worker is gone are marked as interrupted first, so they never block others.
        """
        now = datetime.now(UTC)
        with self._write() as connection:
            stopped = _interrupt_stale_runs(connection, now)
            # For a waiting run, the heartbeat is when a worker was last started for it.
            row = connection.execute(
                "UPDATE runs SET heartbeat_at = ? WHERE run_id ="
                " (SELECT run_id FROM runs WHERE status = 'queued' ORDER BY rowid LIMIT 1)"
                " AND NOT EXISTS (SELECT 1 FROM runs WHERE status = 'running')"
                " AND (heartbeat_at IS NULL OR heartbeat_at < ?) RETURNING run_id",
                (now.isoformat(), (now - START_PATIENCE).isoformat()),
            ).fetchone()
        for run_id in stopped:
            self.discard_files(run_id)
        return row["run_id"] if row else None

    def claim_run(self, run_id: str, worker_pid: int) -> bool:
        """Take a waiting run, unless another one is being processed. Only one process can."""
        now = datetime.now(UTC)
        with self._write() as connection:
            stopped = _interrupt_stale_runs(connection, now)
            claimed = connection.execute(
                "UPDATE runs SET status = 'running', stage = 'starting', worker_pid = ?,"
                " heartbeat_at = ? WHERE run_id = ? AND status = 'queued'"
                " AND NOT EXISTS (SELECT 1 FROM runs WHERE status = 'running')",
                (worker_pid, now.isoformat(), run_id),
            ).rowcount
        for other in stopped:
            self.discard_files(other)
        return claimed == 1

    def beat(self, run_id: str) -> bool:
        """Record that the worker is alive. False means the run has ended, so it should stop."""
        with self._write() as connection:
            changed = connection.execute(
                "UPDATE runs SET heartbeat_at = ? WHERE run_id = ? AND status = 'running'",
                (_now(), run_id),
            ).rowcount
        return changed == 1

    def has_worker(self, run_id: str) -> bool:
        """Whether the run is being processed, and its worker gave a recent sign of life."""
        oldest = (datetime.now(UTC) - STALE_AFTER).isoformat()
        with self.connect() as connection:
            row = connection.execute(
                "SELECT 1 FROM runs WHERE run_id = ? AND status = 'running' AND heartbeat_at >= ?",
                (run_id, oldest),
            ).fetchone()
        return row is not None

    def set_stage(self, run_id: str, stage: str, progress: float) -> Run:
        """Record what the worker is doing now. Progress goes from 0 to 1."""
        return self._update_run(
            "UPDATE runs SET status = 'running', stage = ?, progress = ?, heartbeat_at = ?"
            " WHERE run_id = ? AND status IN ('queued', 'running') RETURNING *",
            (stage, progress, _now(), run_id),
        )

    def finish_run(self, run_id: str, n_rows: int, n_errors: int) -> Run:
        return self._update_run(
            "UPDATE runs SET status = 'ready', stage = NULL, progress = 1, n_rows = ?,"
            " n_errors = ? WHERE run_id = ? AND status IN ('queued', 'running') RETURNING *",
            (n_rows, n_errors, run_id),
        )

    def fail_run(self, run_id: str, code: str, message: str) -> Run:
        """Mark a run as failed. The stage stays, to show how far it got."""
        return self._update_run(
            "UPDATE runs SET status = 'failed', error_code = ?, error_message = ?"
            " WHERE run_id = ? AND status IN ('queued', 'running') RETURNING *",
            (code, message, run_id),
        )

    def interrupt_run(self, run_id: str) -> Run:
        """Mark a run whose worker disappeared without giving a reason."""
        return self._update_run(
            "UPDATE runs SET status = 'interrupted', error_code = 'INTERRUPTED',"
            " error_message = ? WHERE run_id = ? AND status IN ('queued', 'running') RETURNING *",
            (INTERRUPTED, run_id),
        )

    def cancel_run(self, run_id: str) -> Run:
        """Mark a run that the user no longer wants. A worker that has it stops by itself."""
        return self._update_run(
            "UPDATE runs SET status = 'cancelled', error_code = 'CANCELLED',"
            " error_message = 'It was stopped from a chat app'"
            " WHERE run_id = ? AND status IN ('queued', 'running') RETURNING *",
            (run_id,),
        )

    def _update_run(self, sql: str, values: tuple[str | float, ...]) -> Run:
        """Run one of the fixed statements above. The run ID is the last value.

        They only change runs that haven't ended. A worker that was given up on, for instance
        while the computer was asleep, can't bring its run back.
        """
        with self._write() as connection:
            row = connection.execute(sql, values).fetchone()
        if row is None:
            run = self.get_run(str(values[-1]))  # raises NotFoundError if it was deleted
            raise RunEndedError(f"{run.run_id} is already {run.status}")
        return _run(row)

    def source_file(self, run_id: str) -> Path | None:
        """Our copy of the file the run was made from, until the worker has read it."""
        return next(self.run_folder(run_id).glob(f"{SOURCE}.*"), None)

    def image_folder(self, run_id: str) -> Path | None:
        """Where the images are, until the worker has read them."""
        note = self.run_folder(run_id) / IMAGE_FOLDER
        return Path(note.read_text("utf-8")) if note.exists() else None

    def forget_sources(self, run_id: str) -> None:
        """Delete our copy of the file and the note about the folder, once both are used."""
        for path in (self.source_file(run_id), self.run_folder(run_id) / IMAGE_FOLDER):
            with suppress(OSError):  # on Windows, a virus scanner may have it open
                if path:
                    path.unlink()

    def save_warnings(self, run_id: str, warnings: Sequence[str]) -> Run:
        return self._update_run(
            "UPDATE runs SET warnings_json = ? WHERE run_id = ?"
            " AND status IN ('queued', 'running') RETURNING *",
            (json.dumps(list(warnings)), run_id),
        )

    def discard_files(self, run_id: str) -> None:
        """Delete what an unfinished run left behind, apart from its log.

        On Windows, a file that is still open can't be deleted. It goes when the run is deleted.
        """
        folder = self.run_folder(run_id)
        for path in list(folder.iterdir()) if folder.exists() else []:
            if path.name != WORKER_LOG:
                with suppress(OSError):
                    path.unlink()

    def delete_run(self, run_id: str) -> None:
        """Delete a run, everything recorded about it, and its files."""
        with self._write() as connection:
            deleted = connection.execute("DELETE FROM runs WHERE run_id = ?", (run_id,)).rowcount
            if not deleted:
                raise NotFoundError(f"No such run: {run_id}")
            # Inside the transaction, so if a file can't be deleted (on Windows, because it is
            # open), the run stays listed and can be deleted again. No data is left unlisted.
            folder = self.run_folder(run_id)
            if folder.exists():
                shutil.rmtree(folder)

    def create_selection(
        self, run_id: str, region: JsonObject, origin: Origin, n_rows: int, n_errors: int
    ) -> Selection:
        """Save a selection. It becomes the run's latest."""
        with self._write() as connection:
            if not connection.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone():
                raise NotFoundError(f"No such run: {run_id}")
            # Safe only because we hold the write lock: nobody else can take this number.
            (seq,) = connection.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 FROM selections WHERE run_id = ?", (run_id,)
            ).fetchone()
            selection_id = f"sel_{secrets.token_hex(8)}"
            row = connection.execute(
                "INSERT INTO selections VALUES (?, ?, ?, ?, ?, ?, ?, ?) RETURNING *",
                (selection_id, seq, run_id, json.dumps(region), origin, n_rows, n_errors, _now()),
            ).fetchone()
        return _selection(row)

    def get_selection(self, run_id: str, selection_id: str = "latest") -> Selection:
        with self.connect() as connection:
            if selection_id == "latest":
                row = connection.execute(
                    "SELECT * FROM selections WHERE run_id = ? ORDER BY seq DESC LIMIT 1",
                    (run_id,),
                ).fetchone()
            else:
                row = connection.execute(
                    "SELECT * FROM selections WHERE run_id = ? AND selection_id = ?",
                    (run_id, selection_id),
                ).fetchone()
        if row is None:
            raise NotFoundError(f"No such selection in {run_id}: {selection_id}")
        return _selection(row)

    def record_test(
        self,
        run_id: str,
        statement: str,
        rule_json: str,
        rule_sha256: str,
        counts: tuple[int, int, int, int],
        p_value: float,
    ) -> LedgerTest:
        """Add a test to the run's ledger. If the rule is in there already, nothing changes.

        Returns what the ledger holds, so for a repeated rule that is the first test with it.
        `counts` are n_in, err_in, n_out and err_out.
        """
        with self._write() as connection:
            if not connection.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone():
                raise NotFoundError(f"No such run: {run_id}")
            connection.execute(
                "INSERT INTO tests VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT (run_id, rule_sha256) DO NOTHING",
                (
                    *(f"test_{secrets.token_hex(8)}", run_id, statement, rule_json, rule_sha256),
                    *counts,
                    *(p_value, _now()),
                ),
            )
            row = connection.execute(
                "SELECT * FROM tests WHERE run_id = ? AND rule_sha256 = ?", (run_id, rule_sha256)
            ).fetchone()
        return LedgerTest(**dict(row))

    def list_tests(self, run_id: str) -> list[LedgerTest]:
        """The run's ledger: every idea tested on it, oldest first."""
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM tests WHERE run_id = ? ORDER BY rowid", (run_id,)
            ).fetchall()
        return [LedgerTest(**dict(row)) for row in rows]

    def save_failure_mode(
        self,
        run_id: str,
        test_id: str | None,
        name: str,
        notes: str,
        severity: Severity,
        status: ModeStatus,
    ) -> FailureMode:
        """Save a named pattern. It replaces a proposal of the same name, never a confirmed one.

        A replacement gets a new ID. So a Confirm button that still shows the old proposal can't
        confirm something the user hasn't read.
        """
        now = _now()
        with self._write() as connection:
            if not connection.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone():
                raise NotFoundError(f"No such run: {run_id}")
            if test_id is not None:
                same_run = "SELECT 1 FROM tests WHERE test_id = ? AND run_id = ?"
                if not connection.execute(same_run, (test_id, run_id)).fetchone():
                    raise NotFoundError(f"No such test in {run_id}: {test_id}")
            connection.execute(
                "DELETE FROM failure_modes WHERE run_id = ? AND name = ? AND status = 'proposed'",
                (run_id, name),
            )
            row = connection.execute(
                "INSERT INTO failure_modes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT (run_id, name) DO NOTHING RETURNING *",
                (
                    *(f"mode_{secrets.token_hex(8)}", run_id, test_id, name, notes, severity),
                    *(status, now, now),
                ),
            ).fetchone()
            if row is None:
                raise NameTakenError(f"{run_id} already has a confirmed failure mode of this name")
        return FailureMode(**dict(row))

    def confirm_failure_mode(self, mode_id: str) -> FailureMode:
        """Mark a proposal as confirmed by the user. Doing it twice changes nothing."""
        with self._write() as connection:
            connection.execute(
                "UPDATE failure_modes SET status = 'confirmed', updated_at = ?"
                " WHERE mode_id = ? AND status = 'proposed'",
                (_now(), mode_id),
            )
            row = connection.execute(
                "SELECT * FROM failure_modes WHERE mode_id = ?", (mode_id,)
            ).fetchone()
        if row is None:
            raise NotFoundError(f"No such failure mode: {mode_id}")
        return FailureMode(**dict(row))

    def list_failure_modes(self, run_id: str) -> list[FailureMode]:
        """The run's failure modes, oldest first."""
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM failure_modes WHERE run_id = ? ORDER BY rowid", (run_id,)
            ).fetchall()
        return [FailureMode(**dict(row)) for row in rows]

    def save_split(self, run_id: str, split: Split) -> None:
        """Save which half each row is in. This works once per run.

        A second split would move rows that someone has already seen into the confirm half.
        """
        # The write lock is not for the database: it stops two processes both finding no split.
        with self._write() as connection:
            if not connection.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone():
                raise NotFoundError(f"No such run: {run_id}")
            if (self.run_folder(run_id) / "split.npz").exists():
                raise SplitExistsError(f"{run_id} already has a split")
            arrays = {"seed": np.array(split.seed, dtype=np.int64), "confirm": split.confirm}
            self.save_arrays(run_id, "split", arrays)

    def load_split(self, run_id: str) -> Split:
        arrays = self.load_arrays(run_id, "split")
        return Split(seed=int(arrays["seed"]), confirm=arrays["confirm"])

    def run_folder(self, run_id: str) -> Path:
        # Run IDs arrive from the agent and the view, so "../.." must never become a path.
        if not RUN_ID.fullmatch(run_id):
            raise NotFoundError(f"No such run: {run_id}")
        return self._runs / run_id

    def save_rows(self, run_id: str, columns: Mapping[str, Sequence[Any]]) -> None:
        """Write the run's rows, replacing any earlier version. Each column is a list of values."""
        table = pa.table(dict(columns))
        with self._replace_file(run_id, "rows.parquet") as file:
            pq.write_table(table, file)

    def load_rows(self, run_id: str, columns: Sequence[str] | None = None) -> dict[str, list[Any]]:
        """Read the run's rows. Name the columns you need: skipping the texts is much faster."""
        with (self.run_folder(run_id) / "rows.parquet").open("rb") as file:
            table = pq.read_table(file, columns=list(columns) if columns else None)
        return table.to_pydict()

    def save_report(self, run_id: str, text: str) -> Path:
        """Write the report into the run's folder, and nowhere else. It replaces an earlier one."""
        with self._replace_file(run_id, REPORT) as file:
            file.write(text.encode("utf-8"))
        return self.run_folder(run_id) / REPORT

    def save_arrays(self, run_id: str, name: str, arrays: Mapping[str, NDArray[Any]]) -> None:
        """Write arrays to <name>.npz in the run's folder."""
        with self._replace_file(run_id, f"{name}.npz") as file:
            np.savez(file, allow_pickle=False, **arrays)

    @contextmanager
    def _replace_file(self, run_id: str, name: str) -> Generator[IO[bytes]]:
        """Write elsewhere and rename, so another process never reads a half-written file."""
        folder = self.run_folder(run_id)
        temporary = folder / f"{name}.{secrets.token_hex(4)}.tmp"
        try:
            with temporary.open("xb") as file:
                yield file
            temporary.replace(folder / name)
        finally:
            temporary.unlink(missing_ok=True)

    def load_arrays(self, run_id: str, name: str) -> dict[str, NDArray[Any]]:
        # A pickled object can run code when it is loaded, so NumPy must refuse them.
        with np.load(self.run_folder(run_id) / f"{name}.npz", allow_pickle=False) as file:
            return dict(file)


def _use_write_ahead_log(connection: sqlite3.Connection) -> None:
    """Let others read while one process writes.

    The first switch on a new database is the one step that ignores the busy timeout and can
    fail at once. Chat hosts may start two servers together, so wait and retry here instead.
    """
    deadline = time.monotonic() + BUSY_TIMEOUT_SECONDS
    while True:
        try:
            connection.execute("PRAGMA journal_mode = WAL")
            return
        except sqlite3.OperationalError as error:
            if error.sqlite_errorcode != sqlite3.SQLITE_BUSY or time.monotonic() > deadline:
                raise
            time.sleep(0.01)


def is_disk_full(error: BaseException) -> bool:
    if isinstance(error, sqlite3.OperationalError):
        return error.sqlite_errorcode == sqlite3.SQLITE_FULL
    return isinstance(error, OSError) and error.errno == errno.ENOSPC


def _interrupt_stale_runs(connection: sqlite3.Connection, now: datetime) -> list[str]:
    """Mark runs whose worker gave no sign of life for a while, and return their IDs.

    A running run without any heartbeat was left by version 0.1, which didn't record one.
    """
    rows = connection.execute(
        "UPDATE runs SET status = 'interrupted', error_code = 'INTERRUPTED', error_message = ?"
        " WHERE status = 'running' AND (heartbeat_at IS NULL OR heartbeat_at < ?)"
        " RETURNING run_id",
        (INTERRUPTED, (now - STALE_AFTER).isoformat()),
    ).fetchall()
    return [row["run_id"] for row in rows]


def _schema_version(connection: sqlite3.Connection) -> int:
    return connection.execute("PRAGMA user_version").fetchone()[0]


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _run(row: sqlite3.Row) -> Run:
    values = dict(row)
    config, warnings = (json.loads(values.pop(name)) for name in ("config_json", "warnings_json"))
    return Run(config=config, warnings=warnings, **values)


def _selection(row: sqlite3.Row) -> Selection:
    values = dict(row)
    return Selection(region=json.loads(values.pop("region_json")), **values)

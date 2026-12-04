"""Append-only attempt ledger (U0 frozen interface).

Every attempt gets a row, rejected drafts included. Track C extends the reporting on
top of this; the row shape and these two methods do not change.
"""

from __future__ import annotations

import sqlite3
import threading

from app.schemas import AttemptRecord

_COLUMNS = tuple(AttemptRecord.model_fields)

# The column names are the frozen AttemptRecord field names, so they are Python
# identifiers from this repo and can never carry caller input. Asserted, not assumed,
# because that assertion is what makes the one suppression below legitimate.
if not all(c.isidentifier() for c in _COLUMNS):
    msg = f"ledger column names must be identifiers: {_COLUMNS}"
    raise RuntimeError(msg)

_DDL = f"""
CREATE TABLE IF NOT EXISTS attempts (
    {", ".join(f"{c} TEXT" for c in _COLUMNS)},
    PRIMARY KEY (attempt_id)
);
CREATE INDEX IF NOT EXISTS attempts_by_request ON attempts (request_id);
"""

_PLACEHOLDERS = ", ".join("?" for _ in _COLUMNS)
# Values are always bound parameters; only the validated identifiers are interpolated.
_INSERT_SQL = f"INSERT OR REPLACE INTO attempts ({', '.join(_COLUMNS)}) VALUES ({_PLACEHOLDERS})"  # noqa: S608


class Ledger:
    """Durable, append-only. Writes are atomic and never block on analytics."""

    def __init__(self, path: str = ":memory:") -> None:
        self._lock = threading.Lock()  # ponytail: one lock, per-shard if write volume ever matters
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._conn:
            self._conn.executescript(_DDL)

    def write_attempt(self, record: AttemptRecord) -> None:
        values = [record.model_dump()[c] for c in _COLUMNS]
        with self._lock, self._conn:
            self._conn.execute(_INSERT_SQL, [None if v is None else str(v) for v in values])

    def close(self) -> None:
        """Release the file. Append-only is about what this class WRITES, not about holding
        a handle forever: on Windows an open connection keeps the file locked, which stops a
        per-run evidence export from replacing the file a previous run left behind.
        """
        with self._lock:
            self._conn.close()

    def attempts_for(self, request_id: str) -> list[AttemptRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM attempts WHERE request_id = ? ORDER BY started", (request_id,)
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def all_attempts(self) -> list[AttemptRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM attempts ORDER BY started").fetchall()
        return [self._row_to_record(r) for r in rows]

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> AttemptRecord:
        # SQLite gives back text. None stays None so an unknown cost never becomes 0.0.
        # sqlite3.Row iterates its VALUES, so .keys() is required here, not a style slip.
        raw = {k: row[k] for k in row.keys()}  # noqa: SIM118
        return AttemptRecord.model_validate(raw)

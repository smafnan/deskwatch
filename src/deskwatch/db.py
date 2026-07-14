"""SQLite storage. Both the tracker and the web process write to this file.

Coordination rules, applied to every connection: WAL mode (readers never block
the writer), busy_timeout, and short transactions only.

Nothing here ever stores a frame, an image or anything derived from one.
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from .activities import DEFAULT_MAPPING, Activity
from .fsm import PauseReason, Segment

SCHEMA_VERSION = 2
MAPPINGS = ("productive", "neutral", "wasted", "unknown")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL);

CREATE TABLE IF NOT EXISTS segments (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    start_utc     REAL    NOT NULL,
    end_utc       REAL    NOT NULL,
    activity      TEXT    NOT NULL,
    paused_reason TEXT,
    confidence    REAL    NOT NULL DEFAULT 1.0,
    -- What the camera originally decided. Kept even after you correct it, so we
    -- can measure how often the detector is wrong instead of quietly forgetting.
    auto_activity TEXT,
    corrected     INTEGER NOT NULL DEFAULT 0,
    note          TEXT
);
CREATE INDEX IF NOT EXISTS idx_segments_start ON segments(start_utc);
CREATE INDEX IF NOT EXISTS idx_segments_end   ON segments(end_utc);

-- The activity -> productive/neutral/wasted mapping. Editable, applied at read
-- time, so changing one recolours all of history.
CREATE TABLE IF NOT EXISTS activity_map (
    activity TEXT PRIMARY KEY,
    mapping  TEXT NOT NULL CHECK (mapping IN
              ('productive','neutral','wasted','unknown'))
);

CREATE TABLE IF NOT EXISTS status (
    id                     INTEGER PRIMARY KEY CHECK (id = 1),
    state                  TEXT,
    paused_reason          TEXT,
    state_since_utc        REAL,
    raw_observation        TEXT,
    raw_confidence         REAL,
    raw_reason             TEXT,
    posture                TEXT,
    zones                  TEXT,
    objects                TEXT,
    people                 INTEGER,
    open_segment_start_utc REAL,
    pending_segment        TEXT,
    camera_status          TEXT,
    fps                    REAL,
    paused                 INTEGER NOT NULL DEFAULT 0,
    updated_utc            REAL
);

CREATE TABLE IF NOT EXISTS commands (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    command      TEXT NOT NULL,
    argument     TEXT,
    created_utc  REAL NOT NULL,
    consumed_utc REAL
);
CREATE INDEX IF NOT EXISTS idx_commands_unconsumed
    ON commands(consumed_utc) WHERE consumed_utc IS NULL;

CREATE TABLE IF NOT EXISTS heartbeat (
    ts_utc           REAL PRIMARY KEY,
    fps              REAL,
    queue_depth      INTEGER,
    last_write_age_s REAL
);
"""


def connect(path: Path | str) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), timeout=5.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    # executescript() issues an implicit COMMIT, so DDL cannot live inside our
    # transaction. It is all CREATE ... IF NOT EXISTS, so re-running is safe.
    conn.executescript(_SCHEMA)
    with _tx(conn):
        row = conn.execute("SELECT version FROM schema_version").fetchone()
        if row is None:
            conn.execute(
                "INSERT INTO schema_version(version) VALUES (?)", (SCHEMA_VERSION,)
            )
        conn.execute("INSERT OR IGNORE INTO status(id) VALUES (1)")
        # Seed the mapping for any activity that does not have one yet, so a new
        # activity in a later version cannot silently vanish from the report.
        for activity, mapping in DEFAULT_MAPPING.items():
            conn.execute(
                "INSERT OR IGNORE INTO activity_map(activity, mapping) VALUES (?,?)",
                (activity, mapping),
            )


class _Tx:
    """A short, explicit transaction. Rolls back on any exception."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def __enter__(self) -> sqlite3.Connection:
        self.conn.execute("BEGIN IMMEDIATE")
        return self.conn

    def __exit__(self, exc_type, exc, tb) -> None:
        self.conn.execute("COMMIT" if exc_type is None else "ROLLBACK")


def _tx(conn: sqlite3.Connection) -> _Tx:
    return _Tx(conn)


# ---------------------------------------------------------------------------
# Segments
# ---------------------------------------------------------------------------


def insert_segment(conn: sqlite3.Connection, seg: Segment) -> int:
    with _tx(conn):
        cur = conn.execute(
            "INSERT INTO segments(start_utc, end_utc, activity, paused_reason,"
            " confidence, auto_activity, corrected) VALUES (?,?,?,?,?,?,0)",
            (
                seg.start_utc,
                seg.end_utc,
                seg.state.value,
                seg.paused_reason.value if seg.paused_reason else None,
                seg.confidence,
                seg.state.value,
            ),
        )
        return int(cur.lastrowid)


def segments_between(
    conn: sqlite3.Connection, start_utc: float, end_utc: float
) -> list[sqlite3.Row]:
    return list(
        conn.execute(
            "SELECT * FROM segments WHERE end_utc > ? AND start_utc < ?"
            " ORDER BY start_utc",
            (start_utc, end_utc),
        )
    )


def correct_segment(
    conn: sqlite3.Connection, segment_id: int, activity: str
) -> None:
    """You told it what you were really doing. Your answer always wins."""
    with _tx(conn):
        conn.execute(
            "UPDATE segments SET activity = ?, corrected = 1, confidence = 1.0"
            " WHERE id = ?",
            (activity, segment_id),
        )


def merge_segments(conn: sqlite3.Connection, ids: list[int], activity: str) -> None:
    """Relabel several adjacent segments at once."""
    if not ids:
        return
    marks = ",".join("?" * len(ids))
    with _tx(conn):
        conn.execute(
            f"UPDATE segments SET activity = ?, corrected = 1, confidence = 1.0"
            f" WHERE id IN ({marks})",
            [activity, *ids],
        )


def correction_rate(conn: sqlite3.Connection, since_utc: float) -> tuple[int, int]:
    """(corrected, total) since a time. This is how you know if it is any good."""
    row = conn.execute(
        "SELECT COUNT(*) AS total, COALESCE(SUM(corrected), 0) AS corrected"
        " FROM segments WHERE start_utc >= ?",
        (since_utc,),
    ).fetchone()
    return int(row["corrected"]), int(row["total"])


# ---------------------------------------------------------------------------
# Activity -> productive/neutral/wasted
# ---------------------------------------------------------------------------


def activity_map(conn: sqlite3.Connection) -> dict[str, str]:
    return {
        r["activity"]: r["mapping"] for r in conn.execute("SELECT * FROM activity_map")
    }


def set_mapping(conn: sqlite3.Connection, activity: str, mapping: str) -> None:
    if mapping not in MAPPINGS:
        raise ValueError(f"bad mapping: {mapping}")
    with _tx(conn):
        conn.execute(
            "INSERT INTO activity_map(activity, mapping) VALUES (?,?)"
            " ON CONFLICT(activity) DO UPDATE SET mapping = excluded.mapping",
            (activity, mapping),
        )


# ---------------------------------------------------------------------------
# Status (tracker -> web, once per tick)
# ---------------------------------------------------------------------------


def write_status(
    conn: sqlite3.Connection,
    *,
    state: Activity | None,
    paused_reason: PauseReason | None,
    state_since_utc: float | None,
    reading,
    open_segment_start_utc: float | None,
    pending: Segment | None,
    camera_status: str,
    fps: float,
    paused: bool,
    now: float,
) -> None:
    pending_json = (
        json.dumps(
            {
                "start_utc": pending.start_utc,
                "end_utc": pending.end_utc,
                "activity": pending.state.value,
                "paused_reason": pending.paused_reason.value
                if pending.paused_reason
                else None,
                "confidence": pending.confidence,
            }
        )
        if pending
        else None
    )
    with _tx(conn):
        conn.execute(
            "UPDATE status SET state=?, paused_reason=?, state_since_utc=?,"
            " raw_observation=?, raw_confidence=?, raw_reason=?, posture=?,"
            " zones=?, objects=?, people=?, open_segment_start_utc=?,"
            " pending_segment=?, camera_status=?, fps=?, paused=?, updated_utc=?"
            " WHERE id=1",
            (
                state.value if state else None,
                paused_reason.value if paused_reason else None,
                state_since_utc,
                reading.observation.value if reading else None,
                reading.confidence if reading else None,
                reading.reason if reading else None,
                reading.posture if reading else None,
                ", ".join(reading.zones) if reading else None,
                ", ".join(reading.objects) if reading else None,
                reading.people if reading else None,
                open_segment_start_utc,
                pending_json,
                camera_status,
                fps,
                int(paused),
                now,
            ),
        )


def read_status(conn: sqlite3.Connection) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM status WHERE id = 1").fetchone()


# ---------------------------------------------------------------------------
# Commands (web -> tracker)
# ---------------------------------------------------------------------------


def push_command(
    conn: sqlite3.Connection, command: str, argument: str | None = None
) -> int:
    with _tx(conn):
        cur = conn.execute(
            "INSERT INTO commands(command, argument, created_utc) VALUES (?,?,?)",
            (command, argument, time.time()),
        )
        return int(cur.lastrowid)


def take_commands(conn: sqlite3.Connection, now: float) -> list[sqlite3.Row]:
    with _tx(conn):
        rows = list(
            conn.execute(
                "SELECT * FROM commands WHERE consumed_utc IS NULL ORDER BY id"
            )
        )
        if rows:
            conn.execute(
                "UPDATE commands SET consumed_utc = ? WHERE consumed_utc IS NULL",
                (now,),
            )
        return rows


# ---------------------------------------------------------------------------
# Heartbeat
# ---------------------------------------------------------------------------


def write_heartbeat(
    conn: sqlite3.Connection,
    now: float,
    fps: float,
    queue_depth: int,
    last_write_age_s: float,
) -> None:
    with _tx(conn):
        conn.execute(
            "INSERT OR REPLACE INTO heartbeat(ts_utc, fps, queue_depth,"
            " last_write_age_s) VALUES (?,?,?,?)",
            (now, fps, queue_depth, last_write_age_s),
        )


def heartbeats_between(
    conn: sqlite3.Connection, start_utc: float, end_utc: float
) -> list[float]:
    return [
        r["ts_utc"]
        for r in conn.execute(
            "SELECT ts_utc FROM heartbeat WHERE ts_utc >= ? AND ts_utc < ?"
            " ORDER BY ts_utc",
            (start_utc, end_utc),
        )
    ]


def last_heartbeat(conn: sqlite3.Connection) -> float | None:
    row = conn.execute("SELECT MAX(ts_utc) AS t FROM heartbeat").fetchone()
    return row["t"] if row and row["t"] is not None else None


# ---------------------------------------------------------------------------
# Crash recovery
# ---------------------------------------------------------------------------


@dataclass
class Recovery:
    closed_segment: Segment | None = None
    flushed_pending: Segment | None = None


def recover_open_segment(conn: sqlite3.Connection) -> Recovery:
    """Close the segment that was open when the tracker died.

    The status row carries the open segment's start and the pending segment on
    every tick, so a crash costs nothing but the span between the last heartbeat
    and the restart -- which is exactly what NO_DATA renders.
    """
    st = read_status(conn)
    result = Recovery()
    if st is None:
        return result

    if st["pending_segment"]:
        data = json.loads(st["pending_segment"])
        seg = Segment(
            start_utc=data["start_utc"],
            end_utc=data["end_utc"],
            state=Activity(data["activity"]),
            paused_reason=PauseReason(data["paused_reason"])
            if data["paused_reason"]
            else None,
            confidence=data.get("confidence", 1.0),
        )
        if not _exists(conn, seg):
            insert_segment(conn, seg)
            result.flushed_pending = seg

    start = st["open_segment_start_utc"]
    state = st["state"]
    end = last_heartbeat(conn)
    if start is not None and state is not None and end is not None and end > start:
        seg = Segment(
            start_utc=start,
            end_utc=end,
            state=Activity(state),
            paused_reason=PauseReason(st["paused_reason"])
            if st["paused_reason"]
            else None,
        )
        if not _exists(conn, seg):
            insert_segment(conn, seg)
            result.closed_segment = seg

    with _tx(conn):
        conn.execute(
            "UPDATE status SET open_segment_start_utc = NULL, pending_segment = NULL,"
            " state = NULL, paused_reason = NULL, state_since_utc = NULL WHERE id = 1"
        )
    return result


def _exists(conn: sqlite3.Connection, seg: Segment) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM segments WHERE start_utc = ? AND end_utc = ? AND activity = ?",
            (seg.start_utc, seg.end_utc, seg.state.value),
        ).fetchone()
        is not None
    )


# ---------------------------------------------------------------------------
# Destructive operations (typed confirmation required in the UI)
# ---------------------------------------------------------------------------


def delete_range(conn: sqlite3.Connection, start_utc: float, end_utc: float) -> int:
    with _tx(conn):
        cur = conn.execute(
            "DELETE FROM segments WHERE start_utc >= ? AND start_utc < ?",
            (start_utc, end_utc),
        )
        conn.execute(
            "DELETE FROM heartbeat WHERE ts_utc >= ? AND ts_utc < ?",
            (start_utc, end_utc),
        )
        return cur.rowcount


def delete_all(conn: sqlite3.Connection) -> None:
    with _tx(conn):
        conn.execute("DELETE FROM segments")
        conn.execute("DELETE FROM heartbeat")
        conn.execute("DELETE FROM commands")

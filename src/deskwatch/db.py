"""SQLite storage. Both the tracker and the web process write to this file.

Coordination rules, applied to every connection: WAL mode (readers never block
the writer), busy_timeout, and short transactions only.

Nothing here ever stores a frame, an image or anything derived from one.
"""

from __future__ import annotations

import json
import secrets
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from .activities import DEFAULT_MAPPING, Activity
from .fsm import PauseReason, Segment

SCHEMA_VERSION = 3
MAPPINGS = ("productive", "neutral", "wasted", "unknown")

#: Rolling retention for operational tables. Segments are never pruned -- they
#: are the product. Heartbeats and consumed commands are plumbing, and without
#: pruning they grow by ~1,440 rows a day forever.
HEARTBEAT_RETENTION_S = 90 * 24 * 3600
COMMAND_RETENTION_S = 7 * 24 * 3600
#: Moments are the fine detail -- every look, every phone pick-up, to the
#: second. They are kept for a season and then dropped; the activity segments,
#: which are the long-term record, stay.
MOMENT_RETENTION_S = 90 * 24 * 3600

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

-- The fine detail: runs of "this was true from then to then". track 'gaze'
-- says where the person was looking and tiles the watched time without gaps,
-- so every second belongs to exactly one row; track 'action' says what else
-- was going on (phone in hand, hand at face) and may overlap.
CREATE TABLE IF NOT EXISTS moments (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    start_utc REAL NOT NULL,
    end_utc   REAL NOT NULL,
    track     TEXT NOT NULL,
    kind      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_moments_start ON moments(start_utc);
CREATE INDEX IF NOT EXISTS idx_moments_end   ON moments(end_utc);

-- Small facts the processes share. Today: the key the tracker proves itself
-- to the dashboard with when it sends the live feed.
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def connect(path: Path | str) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), timeout=5.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=5000")
    # Deleting is a promise, so deleted rows are overwritten with zeros instead
    # of being left readable in the file until something happens to reuse them.
    conn.execute("PRAGMA secure_delete=ON")
    return conn


def _add_moments(conn: sqlite3.Connection) -> None:
    """2 -> 3: the `moments` and `meta` tables. Both are CREATE ... IF NOT
    EXISTS in the schema above, which init_db has already run, so there is
    nothing left to do here but record that the step was taken."""


#: version N -> function that upgrades the schema from N to N+1, run inside a
#: transaction by init_db.
MIGRATIONS: dict[int, callable] = {2: _add_moments}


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
        else:
            version = int(row["version"])
            if version > SCHEMA_VERSION:
                raise RuntimeError(
                    f"database schema is version {version}, but this build only "
                    f"understands up to {SCHEMA_VERSION}. Update DeskWatch."
                )
            while version < SCHEMA_VERSION:
                migrate = MIGRATIONS.get(version)
                if migrate is None:
                    raise RuntimeError(
                        f"no migration from schema version {version}; "
                        "the database cannot be upgraded"
                    )
                migrate(conn)
                version += 1
                conn.execute("UPDATE schema_version SET version = ?", (version,))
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
    """You told it what you were really doing. Your answer always wins.

    The detector's original confidence is deliberately left untouched: together
    with auto_activity it is the record of how sure the camera was when it got
    this one wrong, and the CSV export exists to let you analyse exactly that.
    """
    with _tx(conn):
        conn.execute(
            "UPDATE segments SET activity = ?, corrected = 1 WHERE id = ?",
            (activity, segment_id),
        )


def correction_rate(
    conn: sqlite3.Connection, since_utc: float, until_utc: float | None = None
) -> tuple[int, int]:
    """(corrected, total) for segments starting in [since, until).

    This is how you know if it is any good. Without `until` the count runs to
    the present, which is right for "today" and wrong for any earlier day --
    a past day would report every correction made since.
    """
    where, params = "start_utc >= ?", [since_utc]
    if until_utc is not None:
        where += " AND start_utc < ?"
        params.append(until_utc)
    row = conn.execute(
        "SELECT COUNT(*) AS total, COALESCE(SUM(corrected), 0) AS corrected"
        f" FROM segments WHERE {where}",
        params,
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
    set_mappings(conn, {activity: mapping})


def set_mappings(conn: sqlite3.Connection, mappings: dict[str, str]) -> None:
    """Several at once, all or none."""
    for mapping in mappings.values():
        if mapping not in MAPPINGS:
            raise ValueError(f"bad mapping: {mapping}")
    with _tx(conn):
        conn.executemany(
            "INSERT INTO activity_map(activity, mapping) VALUES (?,?)"
            " ON CONFLICT(activity) DO UPDATE SET mapping = excluded.mapping",
            list(mappings.items()),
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


def last_command_id(conn: sqlite3.Connection) -> int:
    """The id of the newest command ever queued, consumed or not (0 if none).

    A tracker notes this when it starts: anything at or below it was meant for
    an earlier tracker. Queue order, not timestamps, because the wall clock can
    be set back and a real click must never look like a leftover.
    """
    row = conn.execute(
        "SELECT seq FROM sqlite_sequence WHERE name = 'commands'"
    ).fetchone()
    return int(row["seq"]) if row else 0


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


def discard_commands(conn: sqlite3.Connection, command: str, now: float) -> None:
    """Mark every pending `command` as consumed without acting on it."""
    with _tx(conn):
        conn.execute(
            "UPDATE commands SET consumed_utc = ?"
            " WHERE consumed_utc IS NULL AND command = ?",
            (now, command),
        )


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


#: Queued by the delete functions for a running tracker: it holds a pending
#: segment and the one in progress in memory, and would otherwise write them
#: back, with their old start times, after the deletion.
FORGET = "forget"


def _forget_in_status(
    conn: sqlite3.Connection, start_utc: float, end_utc: float
) -> None:
    """Clip the pending segment carried in the status row.

    Crash recovery re-inserts it on the next start, so it has to honour the
    deletion too. (The open segment needs nothing here: recovery closes it at
    the last heartbeat, and the heartbeats in the span are deleted with it.)
    """
    row = conn.execute("SELECT pending_segment FROM status WHERE id = 1").fetchone()
    if row is None or not row["pending_segment"]:
        return
    p = json.loads(row["pending_segment"])
    if p["end_utc"] <= start_utc or p["start_utc"] >= end_utc:
        return
    if p["start_utc"] < start_utc:
        p["end_utc"] = start_utc
    elif p["end_utc"] > end_utc:
        p["start_utc"] = end_utc
    else:
        p = None
    conn.execute(
        "UPDATE status SET pending_segment = ? WHERE id = 1",
        (json.dumps(p) if p else None,),
    )


def delete_range(
    conn: sqlite3.Connection,
    start_utc: float,
    end_utc: float,
    *,
    notify: bool = True,
) -> int:
    """Remove every trace of activity inside [start_utc, end_utc).

    "Delete this day" is a privacy promise, so it must hold for segments that
    merely *overlap* the range, not just those that start inside it -- a sleep
    segment that began yesterday 23:00 must lose its tail, not survive intact.
    Segments straddling a boundary are clipped; a segment spanning the whole
    range is split in two. Returns the number of segments affected.

    `notify` queues a FORGET for the tracker, in the same transaction, so that
    what it still holds in memory is clipped as well. The tracker itself passes
    False when it repeats the deletion on receiving one.
    """
    with _tx(conn):
        affected = 0

        # A segment that covers the whole range: keep both ends, drop the middle.
        spanning = list(
            conn.execute(
                "SELECT * FROM segments WHERE start_utc < ? AND end_utc > ?",
                (start_utc, end_utc),
            )
        )
        for row in spanning:
            conn.execute(
                "UPDATE segments SET end_utc = ? WHERE id = ?",
                (start_utc, row["id"]),
            )
            conn.execute(
                "INSERT INTO segments(start_utc, end_utc, activity, paused_reason,"
                " confidence, auto_activity, corrected, note)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (
                    end_utc,
                    row["end_utc"],
                    row["activity"],
                    row["paused_reason"],
                    row["confidence"],
                    row["auto_activity"],
                    row["corrected"],
                    row["note"],
                ),
            )
        affected += len(spanning)

        cur = conn.execute(
            "DELETE FROM segments WHERE start_utc >= ? AND end_utc <= ?",
            (start_utc, end_utc),
        )
        affected += cur.rowcount

        # Straddles the start: clip its tail off.
        cur = conn.execute(
            "UPDATE segments SET end_utc = ?"
            " WHERE start_utc < ? AND end_utc > ? AND end_utc <= ?",
            (start_utc, start_utc, start_utc, end_utc),
        )
        affected += cur.rowcount

        # Straddles the end: clip its head off.
        cur = conn.execute(
            "UPDATE segments SET start_utc = ?"
            " WHERE start_utc >= ? AND start_utc < ? AND end_utc > ?",
            (end_utc, start_utc, end_utc, end_utc),
        )
        affected += cur.rowcount

        conn.execute(
            "DELETE FROM heartbeat WHERE ts_utc >= ? AND ts_utc < ?",
            (start_utc, end_utc),
        )
        _delete_moments(conn, start_utc, end_utc)
        _forget_in_status(conn, start_utc, end_utc)
        if notify:
            conn.execute(
                "INSERT INTO commands(command, argument, created_utc) VALUES (?,?,?)",
                (FORGET, json.dumps([start_utc, end_utc]), time.time()),
            )
        return affected


def delete_all(conn: sqlite3.Connection, *, notify: bool = True) -> None:
    """Remove all history. See delete_range for `notify`."""
    with _tx(conn):
        conn.execute("DELETE FROM segments")
        conn.execute("DELETE FROM moments")
        conn.execute("DELETE FROM heartbeat")
        conn.execute("DELETE FROM commands")
        # The status row carries the pending segment (which crash recovery
        # would re-insert) and when the current activity began. The start is
        # moved to now rather than cleared: that it is set at all is how a
        # restart knows the last tracker died instead of being stopped.
        now = time.time()
        conn.execute(
            "UPDATE status SET pending_segment = NULL,"
            " open_segment_start_utc = CASE WHEN open_segment_start_utc IS NULL"
            "   THEN NULL ELSE ? END,"
            " state_since_utc = CASE WHEN state_since_utc IS NULL THEN NULL ELSE ? END"
            " WHERE id = 1",
            (now, now),
        )
        if notify:
            conn.execute(
                "INSERT INTO commands(command, argument, created_utc) VALUES (?,?,?)",
                (FORGET, None, now),
            )


def scrub(conn: sqlite3.Connection) -> None:
    """After a deletion: fold the write-ahead log back into the database file.

    secure_delete zeroes the deleted rows in the database, but the pages as
    they were before can sit in the -wal file until the next checkpoint. Best
    effort -- a reader in the middle of a query makes SQLite decline, and then
    the ordinary automatic checkpoint does the same job a little later.
    """
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
    except sqlite3.Error:
        pass


# ---------------------------------------------------------------------------
# Moments (the fine detail) and the live key
# ---------------------------------------------------------------------------


def insert_moments(conn: sqlite3.Connection, runs) -> None:
    """Store finished runs (attention.Run). One transaction for the batch."""
    rows = [(r.start, r.end, r.track, r.kind) for r in runs if r.end > r.start]
    if not rows:
        return
    with _tx(conn):
        conn.executemany(
            "INSERT INTO moments(start_utc, end_utc, track, kind) VALUES (?,?,?,?)",
            rows,
        )


def moments_between(
    conn: sqlite3.Connection, start_utc: float, end_utc: float
) -> list[sqlite3.Row]:
    """Runs that overlap [start_utc, end_utc), oldest first."""
    return list(
        conn.execute(
            "SELECT * FROM moments WHERE end_utc > ? AND start_utc < ?"
            " ORDER BY start_utc, id",
            (start_utc, end_utc),
        )
    )


def _delete_moments(conn: sqlite3.Connection, start_utc: float, end_utc: float) -> None:
    """Remove [start_utc, end_utc) from the moments, clipping what straddles it
    -- the same four cases as segments in delete_range."""
    for row in list(
        conn.execute(
            "SELECT * FROM moments WHERE start_utc < ? AND end_utc > ?",
            (start_utc, end_utc),
        )
    ):
        conn.execute("UPDATE moments SET end_utc = ? WHERE id = ?", (start_utc, row["id"]))
        conn.execute(
            "INSERT INTO moments(start_utc, end_utc, track, kind) VALUES (?,?,?,?)",
            (end_utc, row["end_utc"], row["track"], row["kind"]),
        )
    conn.execute(
        "DELETE FROM moments WHERE start_utc >= ? AND end_utc <= ?", (start_utc, end_utc)
    )
    conn.execute(
        "UPDATE moments SET end_utc = ? WHERE start_utc < ? AND end_utc > ? AND end_utc <= ?",
        (start_utc, start_utc, start_utc, end_utc),
    )
    conn.execute(
        "UPDATE moments SET start_utc = ?"
        " WHERE start_utc >= ? AND start_utc < ? AND end_utc > ?",
        (end_utc, start_utc, end_utc, end_utc),
    )


def live_key(conn: sqlite3.Connection) -> str:
    """The shared secret for the live feed; made the first time it is asked for.

    It keeps another program on this computer from feeding the Live page made-up
    readings. It lives beside the history it protects: anything that can read
    this file can read all of that already.
    """
    row = conn.execute("SELECT value FROM meta WHERE key = 'live_key'").fetchone()
    if row is not None:
        return row["value"]
    with _tx(conn):
        conn.execute(
            "INSERT OR IGNORE INTO meta(key, value) VALUES ('live_key', ?)",
            (secrets.token_urlsafe(24),),
        )
    return conn.execute("SELECT value FROM meta WHERE key = 'live_key'").fetchone()["value"]


# ---------------------------------------------------------------------------
# Housekeeping
# ---------------------------------------------------------------------------


def prune(conn: sqlite3.Connection, now: float) -> None:
    """Drop old operational rows. Run once at tracker start-up.

    Segments are never touched: they are the user's history. Heartbeats older
    than the retention window can no longer render a "tracker off" gap anyone
    will look at, consumed commands are pure debris, and moments -- the
    to-the-second detail -- are kept for MOMENT_RETENTION_S and no longer.
    """
    with _tx(conn):
        conn.execute(
            "DELETE FROM heartbeat WHERE ts_utc < ?", (now - HEARTBEAT_RETENTION_S,)
        )
        conn.execute(
            "DELETE FROM moments WHERE end_utc < ?", (now - MOMENT_RETENTION_S,)
        )
        conn.execute(
            "DELETE FROM commands WHERE consumed_utc IS NOT NULL"
            " AND consumed_utc < ?",
            (now - COMMAND_RETENTION_S,),
        )

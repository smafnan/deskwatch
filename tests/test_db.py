"""Storage, IPC tables, corrections and crash recovery."""

from __future__ import annotations

import json
import sqlite3

import pytest

from deskwatch import db
from deskwatch.activities import Activity
from deskwatch.fsm import PauseReason, Segment
from deskwatch.observations import Reading

T0 = 1_700_000_000.0


@pytest.fixture()
def conn(tmp_path):
    c = db.connect(tmp_path / "test.db")
    db.init_db(c)
    yield c
    c.close()


def reading(activity=Activity.AT_DESK, conf=0.9):
    return Reading(activity, conf, "because", "sitting", ("Desk",), (), 1, 0.0)


def test_init_is_idempotent(tmp_path):
    c = db.connect(tmp_path / "x.db")
    db.init_db(c)
    db.init_db(c)
    assert len(db.activity_map(c)) == len(db.DEFAULT_MAPPING)
    assert c.execute("SELECT COUNT(*) c FROM status").fetchone()["c"] == 1
    assert (
        c.execute("SELECT version FROM schema_version").fetchone()[0]
        == db.SCHEMA_VERSION
    )
    c.close()


def test_wal_mode_is_on(conn):
    assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"


def test_two_connections_can_write_concurrently(tmp_path):
    # The tracker and the web process both hold a connection to this file.
    a = db.connect(tmp_path / "x.db")
    db.init_db(a)
    b = db.connect(tmp_path / "x.db")

    db.insert_segment(a, Segment(T0, T0 + 60, Activity.AT_DESK))
    db.push_command(b, "pause")

    assert len(db.segments_between(b, T0 - 1, T0 + 100)) == 1
    assert len(db.take_commands(a, T0)) == 1
    a.close()
    b.close()


def test_commands_are_consumed_exactly_once(conn):
    db.push_command(conn, "pause")
    db.push_command(conn, "resume")

    first = db.take_commands(conn, T0)
    assert [r["command"] for r in first] == ["pause", "resume"]
    assert db.take_commands(conn, T0 + 1) == []


# --------------------------------------------------------------------------
# Corrections -- your answer always wins
# --------------------------------------------------------------------------


def test_correcting_a_segment_overrides_the_camera_and_remembers_its_guess(conn):
    sid = db.insert_segment(
        conn, Segment(T0, T0 + 600, Activity.WATCHING_TV, confidence=0.5)
    )

    db.correct_segment(conn, sid, Activity.PRAYING.value)

    row = conn.execute("SELECT * FROM segments WHERE id = ?", (sid,)).fetchone()
    assert row["activity"] == Activity.PRAYING.value
    assert row["corrected"] == 1
    # The original guess AND its confidence survive: they are the record of how
    # sure the camera was when it was wrong, which the CSV export exists to show.
    assert row["confidence"] == 0.5
    assert row["auto_activity"] == Activity.WATCHING_TV.value


def test_correction_rate_tells_you_how_good_the_detector_is(conn):
    a = db.insert_segment(conn, Segment(T0, T0 + 600, Activity.AT_DESK))
    db.insert_segment(conn, Segment(T0 + 600, T0 + 1200, Activity.AWAY))
    db.insert_segment(conn, Segment(T0 + 1200, T0 + 1800, Activity.EATING))
    db.correct_segment(conn, a, Activity.ON_PHONE.value)

    corrected, total = db.correction_rate(conn, T0 - 1)
    assert (corrected, total) == (1, 3)


# --------------------------------------------------------------------------
# The activity -> productive/neutral/wasted mapping
# --------------------------------------------------------------------------


def test_desk_time_is_neutral_by_default(conn):
    """The camera cannot tell working from browsing, so it must not claim to."""
    assert db.activity_map(conn)[Activity.AT_DESK.value] == "neutral"


def test_sleep_is_not_wasted_time(conn):
    assert db.activity_map(conn)[Activity.SLEEPING.value] == "neutral"


def test_remapping_an_activity_is_persisted(conn):
    db.set_mapping(conn, Activity.AT_DESK.value, "productive")
    assert db.activity_map(conn)[Activity.AT_DESK.value] == "productive"


def test_a_bad_mapping_is_refused(conn):
    with pytest.raises(ValueError):
        db.set_mapping(conn, Activity.AT_DESK.value, "amazing")


# --------------------------------------------------------------------------
# Crash recovery
# --------------------------------------------------------------------------


def test_recovery_closes_the_orphaned_segment_at_the_last_heartbeat(conn):
    db.write_heartbeat(conn, T0 + 600, 1.0, 0, 0.5)
    db.write_status(
        conn,
        state=Activity.AT_DESK,
        paused_reason=None,
        state_since_utc=T0,
        reading=reading(),
        open_segment_start_utc=T0,
        pending=None,
        camera_status="ok",
        fps=1.0,
        paused=False,
        now=T0 + 640,
    )

    rec = db.recover_open_segment(conn)

    assert rec.closed_segment is not None
    assert rec.closed_segment.start_utc == T0
    assert rec.closed_segment.end_utc == T0 + 600  # last heartbeat, not the crash
    assert rec.closed_segment.state is Activity.AT_DESK

    assert len(db.segments_between(conn, T0 - 1, T0 + 10_000)) == 1
    # The status row is cleared, so a second recovery is a no-op.
    assert db.recover_open_segment(conn).closed_segment is None
    assert len(db.segments_between(conn, T0 - 1, T0 + 10_000)) == 1


def test_recovery_also_persists_the_pending_segment(conn):
    db.write_heartbeat(conn, T0 + 900, 1.0, 0, 0.5)
    db.write_status(
        conn,
        state=Activity.MOVING_ABOUT,
        paused_reason=None,
        state_since_utc=T0 + 800,
        reading=reading(Activity.MOVING_ABOUT),
        open_segment_start_utc=T0 + 800,
        pending=Segment(T0, T0 + 800, Activity.SLEEPING),
        camera_status="ok",
        fps=1.0,
        paused=False,
        now=T0 + 900,
    )

    rec = db.recover_open_segment(conn)

    assert rec.flushed_pending is not None
    assert rec.flushed_pending.state is Activity.SLEEPING
    rows = db.segments_between(conn, T0 - 1, T0 + 10_000)
    assert [r["activity"] for r in rows] == ["sleeping", "moving_about"]
    # Contiguous: one ends exactly where the next begins.
    assert rows[0]["end_utc"] == rows[1]["start_utc"]


def test_recovery_preserves_the_pause_reason(conn):
    db.write_heartbeat(conn, T0 + 300, 1.0, 0, 0.5)
    db.write_status(
        conn,
        state=Activity.PAUSED,
        paused_reason=PauseReason.COVERED,
        state_since_utc=T0,
        reading=None,
        open_segment_start_utc=T0,
        pending=None,
        camera_status="ok",
        fps=1.0,
        paused=False,
        now=T0 + 300,
    )
    rec = db.recover_open_segment(conn)
    assert rec.closed_segment.paused_reason is PauseReason.COVERED


def test_recovery_is_a_noop_on_a_clean_database(conn):
    rec = db.recover_open_segment(conn)
    assert rec.closed_segment is None and rec.flushed_pending is None


def test_a_failed_write_leaves_the_database_usable(tmp_path):
    """A transaction that raises must leave nothing behind."""
    path = tmp_path / "x.db"
    c = db.connect(path)
    db.init_db(c)
    db.insert_segment(c, Segment(T0, T0 + 60, Activity.AT_DESK))

    with pytest.raises(sqlite3.IntegrityError):
        with db._tx(c):
            c.execute("INSERT INTO segments(start_utc) VALUES (?)", (T0,))  # NOT NULL

    c.close()
    c2 = db.connect(path)
    assert len(db.segments_between(c2, T0 - 1, T0 + 1000)) == 1
    c2.close()


# --------------------------------------------------------------------------
# Deletion -- a privacy promise, so overlap semantics matter
# --------------------------------------------------------------------------


def test_delete_range_removes_segments_fully_inside_it(conn):
    db.insert_segment(conn, Segment(T0 + 100, T0 + 200, Activity.AT_DESK))
    n = db.delete_range(conn, T0, T0 + 1000)
    assert n == 1
    assert db.segments_between(conn, T0 - 1, T0 + 10_000) == []


def test_delete_range_clips_a_segment_straddling_the_start(conn):
    # Sleep began the evening before the deleted day. The day's share must go;
    # the previous day keeps its share.
    db.insert_segment(conn, Segment(T0 - 3600, T0 + 3600, Activity.SLEEPING))
    db.delete_range(conn, T0, T0 + 86_400)

    rows = db.segments_between(conn, T0 - 10_000, T0 + 100_000)
    assert len(rows) == 1
    assert rows[0]["start_utc"] == T0 - 3600
    assert rows[0]["end_utc"] == T0  # nothing of it remains inside the range


def test_delete_range_clips_a_segment_straddling_the_end(conn):
    db.insert_segment(conn, Segment(T0 + 86_000, T0 + 90_000, Activity.SLEEPING))
    db.delete_range(conn, T0, T0 + 86_400)

    rows = db.segments_between(conn, T0 - 1, T0 + 200_000)
    assert len(rows) == 1
    assert rows[0]["start_utc"] == T0 + 86_400
    assert rows[0]["end_utc"] == T0 + 90_000


def test_delete_range_splits_a_segment_spanning_the_whole_range(conn):
    db.insert_segment(
        conn, Segment(T0 - 1000, T0 + 2000, Activity.AT_DESK, confidence=0.7)
    )
    db.delete_range(conn, T0, T0 + 1000)

    rows = db.segments_between(conn, T0 - 10_000, T0 + 10_000)
    assert [(r["start_utc"], r["end_utc"]) for r in rows] == [
        (T0 - 1000, T0),
        (T0 + 1000, T0 + 2000),
    ]
    # The split-off tail keeps the segment's metadata.
    assert all(r["confidence"] == 0.7 for r in rows)


def test_delete_range_leaves_nothing_of_the_range_behind(conn):
    for i in range(5):
        db.insert_segment(
            conn, Segment(T0 + i * 500 - 250, T0 + i * 500 + 250, Activity.AT_DESK)
        )
    db.delete_range(conn, T0, T0 + 2000)
    for r in db.segments_between(conn, T0 - 10_000, T0 + 10_000):
        overlap = min(r["end_utc"], T0 + 2000) - max(r["start_utc"], T0)
        assert overlap <= 0, "segment still overlaps the deleted range"


# --------------------------------------------------------------------------
# Housekeeping
# --------------------------------------------------------------------------


def test_prune_drops_old_heartbeats_and_consumed_commands_only(conn):
    now = T0 + 200 * 24 * 3600
    db.write_heartbeat(conn, T0, 1.0, 0, 0.5)                    # ancient
    db.write_heartbeat(conn, now - 60, 1.0, 0, 0.5)              # fresh
    db.push_command(conn, "pause")
    db.take_commands(conn, T0)                                    # consumed long ago
    db.push_command(conn, "resume")                               # never consumed

    db.prune(conn, now)

    assert db.heartbeats_between(conn, 0, now + 1) == [now - 60]
    remaining = [r["command"] for r in conn.execute("SELECT command FROM commands")]
    assert remaining == ["resume"], "unconsumed commands must never be pruned"


def test_prune_never_touches_segments(conn):
    db.insert_segment(conn, Segment(T0, T0 + 60, Activity.AT_DESK))
    db.prune(conn, T0 + 10 * 365 * 24 * 3600)
    assert len(db.segments_between(conn, T0 - 1, T0 + 100)) == 1


# --------------------------------------------------------------------------
# Schema versioning
# --------------------------------------------------------------------------


def test_a_newer_schema_than_this_build_understands_is_refused(tmp_path):
    c = db.connect(tmp_path / "future.db")
    db.init_db(c)
    with db._tx(c):
        c.execute("UPDATE schema_version SET version = ?", (db.SCHEMA_VERSION + 1,))
    with pytest.raises(RuntimeError, match="Update DeskWatch"):
        db.init_db(c)
    c.close()


def test_an_older_schema_with_no_migration_is_a_hard_error_not_silent(tmp_path):
    """Silently running new code against an old schema corrupts by stealth."""
    c = db.connect(tmp_path / "old.db")
    db.init_db(c)
    with db._tx(c):
        c.execute("UPDATE schema_version SET version = 1")
    with pytest.raises(RuntimeError, match="no migration"):
        db.init_db(c)
    c.close()


def test_a_registered_migration_runs_and_bumps_the_version(tmp_path):
    c = db.connect(tmp_path / "mig.db")
    db.init_db(c)
    with db._tx(c):
        c.execute("UPDATE schema_version SET version = 1")

    ran = []
    db.MIGRATIONS[1] = lambda conn: ran.append(True)
    try:
        db.init_db(c)
    finally:
        db.MIGRATIONS.pop(1, None)

    assert ran == [True]
    assert c.execute("SELECT version FROM schema_version").fetchone()[0] == db.SCHEMA_VERSION
    c.close()


# --------------------------------------------------------------------------
# Day-bounded correction counts, and discarding commands
# --------------------------------------------------------------------------


def test_correction_rate_for_a_past_day_stops_at_the_end_of_that_day(conn):
    """Regression: with no upper bound, a past day's "you corrected N of M"
    counted every segment recorded since -- so yesterday's page changed every
    time you corrected something today."""
    day = 86400.0
    first = db.insert_segment(conn, Segment(T0, T0 + 600, Activity.AT_DESK))
    db.insert_segment(conn, Segment(T0 + 600, T0 + 1200, Activity.AWAY))
    later = db.insert_segment(conn, Segment(T0 + day, T0 + day + 600, Activity.EATING))
    db.correct_segment(conn, first, Activity.ON_PHONE.value)
    db.correct_segment(conn, later, Activity.COOKING.value)

    assert db.correction_rate(conn, T0, T0 + day) == (1, 2)
    assert db.correction_rate(conn, T0 + day, T0 + 2 * day) == (1, 1)
    # Open-ended still means "from here to now".
    assert db.correction_rate(conn, T0) == (2, 3)


def test_discarding_a_command_consumes_it_without_touching_the_others(conn):
    db.push_command(conn, "shutdown")
    db.push_command(conn, "pause")
    db.push_command(conn, "shutdown")

    db.discard_commands(conn, "shutdown", T0)

    assert [r["command"] for r in db.take_commands(conn, T0 + 1)] == ["pause"]


# --------------------------------------------------------------------------
# Delete means delete
# --------------------------------------------------------------------------


def test_deleted_rows_are_overwritten_not_just_unlinked(conn):
    assert conn.execute("PRAGMA secure_delete").fetchone()[0] == 1


def test_command_order_survives_deleting_everything(conn):
    """A tracker tells old commands from new ones by their place in the queue,
    so the numbering must never start again -- not even after "delete all"."""
    assert db.last_command_id(conn) == 0
    db.push_command(conn, "pause")
    first = db.last_command_id(conn)
    db.delete_all(conn)
    assert db.push_command(conn, "pause") > first
    assert db.last_command_id(conn) > first


def _pending_in_status(conn, start, end):
    db.write_status(
        conn, state=Activity.AT_DESK, paused_reason=None, state_since_utc=end,
        reading=None, open_segment_start_utc=end,
        pending=Segment(start, end, Activity.EATING, confidence=0.7),
        camera_status="ok", fps=1.0, paused=False, now=end + 10,
    )


def test_delete_all_tells_the_tracker_and_empties_what_recovery_would_restore(conn):
    _pending_in_status(conn, T0, T0 + 300)
    db.delete_all(conn)

    assert [(r["command"], r["argument"]) for r in db.take_commands(conn, T0)] == [
        (db.FORGET, None)
    ]
    assert db.read_status(conn)["pending_segment"] is None
    # A tracker that crashed and restarts now must not bring anything back.
    db.recover_open_segment(conn)
    assert conn.execute("SELECT COUNT(*) FROM segments").fetchone()[0] == 0


def test_delete_range_tells_the_tracker_which_span_and_clips_the_pending_segment(conn):
    _pending_in_status(conn, T0, T0 + 300)
    db.delete_range(conn, T0 + 100, T0 + 1000)

    [row] = db.take_commands(conn, T0)
    assert row["command"] == db.FORGET
    assert json.loads(row["argument"]) == [T0 + 100, T0 + 1000]
    pending = json.loads(db.read_status(conn)["pending_segment"])
    assert (pending["start_utc"], pending["end_utc"]) == (T0, T0 + 100)


def test_a_pending_segment_wholly_inside_the_deleted_span_is_dropped(conn):
    _pending_in_status(conn, T0 + 200, T0 + 300)
    db.delete_range(conn, T0 + 100, T0 + 1000)
    assert db.read_status(conn)["pending_segment"] is None


def test_the_trackers_own_repeat_of_a_deletion_queues_nothing(conn):
    db.delete_range(conn, T0, T0 + 10, notify=False)
    db.delete_all(conn, notify=False)
    assert db.take_commands(conn, T0) == []

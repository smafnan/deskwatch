"""Storage, IPC tables, corrections and crash recovery."""

from __future__ import annotations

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
    assert row["confidence"] == 1.0, "you are certain, even if the camera was not"
    # The original guess survives, so we can measure how wrong the camera is.
    assert row["auto_activity"] == Activity.WATCHING_TV.value


def test_correction_rate_tells_you_how_good_the_detector_is(conn):
    a = db.insert_segment(conn, Segment(T0, T0 + 600, Activity.AT_DESK))
    db.insert_segment(conn, Segment(T0 + 600, T0 + 1200, Activity.AWAY))
    db.insert_segment(conn, Segment(T0 + 1200, T0 + 1800, Activity.EATING))
    db.correct_segment(conn, a, Activity.ON_PHONE.value)

    corrected, total = db.correction_rate(conn, T0 - 1)
    assert (corrected, total) == (1, 3)


def test_merge_relabels_several_segments_at_once(conn):
    ids = [
        db.insert_segment(conn, Segment(T0 + i * 600, T0 + (i + 1) * 600, Activity.UNKNOWN))
        for i in range(3)
    ]
    db.merge_segments(conn, ids, Activity.COOKING.value)
    rows = db.segments_between(conn, T0 - 1, T0 + 5000)
    assert all(r["activity"] == Activity.COOKING.value for r in rows)
    assert all(r["corrected"] == 1 for r in rows)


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

    with pytest.raises(Exception):
        with db._tx(c):
            c.execute("INSERT INTO segments(start_utc) VALUES (?)", (T0,))  # NOT NULL

    c.close()
    c2 = db.connect(path)
    assert len(db.segments_between(c2, T0 - 1, T0 + 1000)) == 1
    c2.close()

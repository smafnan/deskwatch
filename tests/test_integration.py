"""Capture -> perceive -> classify -> FSM -> SQLite, end to end.

The two YOLO models are stubbed (they would not recognise a synthetic rectangle),
but every other layer is real: real frames, real frame statistics, real posture
geometry, real activity rules, real state machine, real database.
"""

from __future__ import annotations

import logging
import signal
import time

import numpy as np
import pytest

from deskwatch import db
from deskwatch.activities import Activity, DetectedObject, Person, ZoneKind
from deskwatch.camera import CaptureThread, FakeCamera
from deskwatch.config import Config
from deskwatch.hotkey import NullHotkey
from deskwatch.posture import Keypoint as K
from deskwatch.posture import Posture, PostureResult
from deskwatch.tracker import Tracker

T0 = 1_700_000_000.0

# Right half of the frame is the desk; left half is the bed.
DESK = [[0.5, 0.0], [1.0, 0.0], [1.0, 1.0], [0.5, 1.0]]
BED = [[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]]
ZONES = [
    {"name": "Desk", "kind": ZoneKind.DESK.value, "polygon": DESK},
    {"name": "Bed", "kind": ZoneKind.BED.value, "polygon": BED},
]


class StubPerception:
    """Reads the scripted scene straight off the frame's brightness pattern.

    FakeCamera draws its "person" as a bright rectangle; we turn that into a
    Person, a Posture and (optionally) a phone. That exercises everything from
    the zone test onwards without needing YOLO to recognise a white box.
    """

    def __init__(self) -> None:
        self.posture = Posture.SITTING
        self.objects: list[DetectedObject] = []

    def load(self) -> None:
        pass

    def perceive(self, frame):
        gray = frame.mean(axis=2)
        ys, xs = np.where(gray > 200)
        if xs.size == 0:
            return [], [], list(self.objects)

        h, w = gray.shape
        x1, x2 = float(xs.min()) / w, float(xs.max()) / w
        y1, y2 = float(ys.min()) / h, float(ys.max()) / h
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

        # A skeleton whose wrists sit at the body centre, so an object placed
        # there counts as "in hand".
        kps = [K(cx, y1, 0.9)] * 5
        kps += [K(cx - 0.04, cy - 0.1, 0.9), K(cx + 0.04, cy - 0.1, 0.9)]  # shoulders
        kps += [K(cx - 0.05, cy, 0.9), K(cx + 0.05, cy, 0.9)]              # elbows
        kps += [K(cx, cy, 0.9), K(cx, cy, 0.9)]                            # wrists
        kps += [K(cx, cy + 0.1, 0.9)] * 6

        person = Person(x1, y1, x2, y2, 0.9, tuple(kps))
        return [person], [PostureResult(self.posture, 0.85)], list(self.objects)


class NoHotkey:
    active = False

    def start(self):
        pass

    def stop(self):
        pass


def make_tracker(tmp_path, script):
    config = Config(zones=list(ZONES))
    fake = FakeCamera(script)
    perception = StubPerception()
    tracker = Tracker(
        tmp_path, config, source=fake, perception=perception, hotkey=NoHotkey()
    )
    # Drive capture by hand: FakeCamera has no frame rate, so a real capture
    # thread would burn the whole script in milliseconds.
    tracker.capture = CaptureThread(fake)
    tracker.frame_timeout = 0.001
    fake.open()
    return tracker, fake, perception


def drive(tracker, fake, ticks, start=T0):
    for i in range(ticks):
        frame = fake.read()
        if frame is not None:
            tracker.capture.queue.put(frame)
        tracker._tick(start + i)
    return start + ticks - 1


def activities(conn):
    return [r["activity"] for r in db.segments_between(conn, T0 - 1, T0 + 100_000)]


# --------------------------------------------------------------------------


def test_sitting_in_the_desk_zone_records_at_desk(tmp_path):
    tracker, fake, _ = make_tracker(tmp_path, ["person_at_desk"] * 120)
    try:
        drive(tracker, fake, 120)
        assert tracker.fsm.state is Activity.AT_DESK
    finally:
        tracker.conn.close()


def test_lying_still_in_the_bed_zone_becomes_sleeping(tmp_path):
    # FakeCamera draws "person_in_room" on the left, which is the bed zone.
    tracker, fake, perception = make_tracker(tmp_path, ["person_in_room"] * 400)
    perception.posture = Posture.LYING
    try:
        drive(tracker, fake, 400)
        # Under 5 minutes of stillness it is "in bed awake"; past it, sleeping.
        assert tracker.fsm.state is Activity.SLEEPING
    finally:
        tracker.conn.close()


def test_lying_in_bed_is_not_called_sleeping_too_early(tmp_path):
    tracker, fake, perception = make_tracker(tmp_path, ["person_in_room"] * 120)
    perception.posture = Posture.LYING
    try:
        drive(tracker, fake, 120)
        assert tracker.fsm.state is Activity.IN_BED_AWAKE
    finally:
        tracker.conn.close()


def test_a_phone_in_hand_in_bed_beats_sleeping(tmp_path):
    tracker, fake, perception = make_tracker(tmp_path, ["person_in_room"] * 400)
    perception.posture = Posture.LYING
    # Place the phone at the body centre, where the stub puts the wrists.
    perception.objects = [DetectedObject("cell_phone", 0.23, 0.48, 0.27, 0.52, 0.7)]
    try:
        drive(tracker, fake, 400)
        assert tracker.fsm.state is Activity.ON_PHONE
        assert Activity.SLEEPING.value not in activities(tracker.conn)
    finally:
        tracker.conn.close()


def test_an_empty_room_becomes_away(tmp_path):
    tracker, fake, _ = make_tracker(tmp_path, ["empty"] * 120)
    try:
        drive(tracker, fake, 120)
        assert tracker.fsm.state is Activity.AWAY
    finally:
        tracker.conn.close()


def test_segments_are_written_contiguously(tmp_path):
    script = ["person_at_desk"] * 300 + ["empty"] * 200 + ["person_at_desk"] * 100
    tracker, fake, _ = make_tracker(tmp_path, script)
    try:
        drive(tracker, fake, len(script))
        from deskwatch.fsm import flush

        tracker.fsm, tail = flush(tracker.fsm, T0 + len(script))
        for seg in tail:
            tracker._store(seg)

        rows = db.segments_between(tracker.conn, T0 - 1, T0 + 100_000)
        assert [r["activity"] for r in rows][0] == Activity.AT_DESK.value
        assert Activity.AWAY.value in [r["activity"] for r in rows]
        for a, b in zip(rows, rows[1:], strict=False):
            assert a["end_utc"] == b["start_utc"], "no gaps, no overlaps"
    finally:
        tracker.conn.close()


def test_a_covered_lens_pauses_and_never_reads_as_away(tmp_path):
    script = ["person_at_desk"] * 60 + ["black"] * 120 + ["person_at_desk"] * 60
    tracker, fake, _ = make_tracker(tmp_path, script)
    try:
        drive(tracker, fake, len(script))
        assert tracker.fsm.state is Activity.AT_DESK  # auto-resumed

        acts = activities(tracker.conn)
        assert Activity.PAUSED.value in acts
        assert Activity.AWAY.value not in acts
    finally:
        tracker.conn.close()


def test_a_dark_room_is_unobserved_not_sleeping(tmp_path):
    """Darkness is absence of data. Calling it sleep would invent activity."""
    script = ["person_at_desk"] * 60 + ["dim"] * 200
    tracker, fake, _ = make_tracker(tmp_path, script)
    try:
        drive(tracker, fake, len(script))
        assert tracker.fsm.state is Activity.UNOBSERVED
        acts = activities(tracker.conn)
        assert Activity.SLEEPING.value not in acts
        assert Activity.AWAY.value not in acts
    finally:
        tracker.conn.close()


def test_status_row_explains_itself(tmp_path):
    tracker, fake, _ = make_tracker(tmp_path, ["person_at_desk"] * 40)
    try:
        drive(tracker, fake, 40)
        st = db.read_status(tracker.conn)
        assert st["state"] == Activity.AT_DESK.value
        assert st["posture"] == "sitting"
        assert "Desk" in st["zones"]
        assert st["raw_reason"], "the UI shows this; it must never be empty"
        assert 0 < st["raw_confidence"] <= 1
    finally:
        tracker.conn.close()


def test_pause_command_releases_the_camera(tmp_path):
    tracker, fake, _ = make_tracker(tmp_path, ["person_at_desk"] * 200)
    try:
        drive(tracker, fake, 30)
        db.push_command(tracker.conn, "pause")
        tracker._tick(T0 + 30)

        assert tracker.paused is True
        assert fake._open is False, "the camera device must actually be released"
        assert tracker.fsm.state is Activity.PAUSED

        db.push_command(tracker.conn, "resume")
        tracker._tick(T0 + 31)
        assert tracker.paused is False
    finally:
        tracker.capture.stop()
        tracker.conn.close()


def test_a_dead_camera_is_not_recorded_as_away(tmp_path):
    tracker, fake, _ = make_tracker(tmp_path, ["person_at_desk"] * 30)
    try:
        drive(tracker, fake, 30)
        beats_before = db.last_heartbeat(tracker.conn)

        for i in range(30, 400):  # camera yields nothing from here on
            tracker._tick(T0 + i)

        # Blind for longer than a gap: the desk segment was closed where the
        # frames stopped, and nothing is in progress any more.
        assert tracker.fsm.state is None
        assert activities(tracker.conn) == [Activity.AT_DESK.value]
        assert Activity.AWAY.value not in activities(tracker.conn)
        # No heartbeats written, so the span renders as "tracker off".
        assert db.last_heartbeat(tracker.conn) == beats_before
    finally:
        tracker.conn.close()


def test_capture_drops_the_oldest_frame_and_never_blocks():
    fake = FakeCamera(["person_at_desk"] * 10)
    fake.open()
    capture = CaptureThread(fake)
    for _ in range(10):
        capture._offer(np.zeros((4, 4, 3), dtype=np.uint8))
    assert capture.queue.qsize() == 2  # maxsize is 2; it never grows


def test_the_hotkey_works_from_a_foreign_thread(tmp_path):
    """Regression: the hotkey fires on pynput's listener thread. Routing it
    through the tracker's SQLite connection raised ProgrammingError on every
    press (sqlite3 objects are bound to their creating thread), which the
    hotkey wrapper swallowed -- the advertised feature silently never worked.
    The toggle must be thread-safe and must actually pause the tracker."""
    import threading

    tracker, fake, _ = make_tracker(tmp_path, ["person_at_desk"] * 40)
    try:
        drive(tracker, fake, 10)
        assert tracker.paused is False

        errors: list[BaseException] = []

        def press():
            try:
                tracker.toggle_pause()
            except BaseException as exc:  # noqa: BLE001 - the assertion IS the test
                errors.append(exc)

        t = threading.Thread(target=press)
        t.start()
        t.join()
        assert errors == [], f"hotkey raised from its thread: {errors}"

        tracker._tick(T0 + 10)
        assert tracker.paused is True, "the press must take effect on the next tick"

        t = threading.Thread(target=press)
        t.start()
        t.join()
        tracker._tick(T0 + 11)
        assert tracker.paused is False, "a second press must resume"
    finally:
        tracker.capture.stop()
        tracker.conn.close()


# --------------------------------------------------------------------------
# Stopping, and what survives a restart
# --------------------------------------------------------------------------


def test_a_shutdown_command_ends_the_loop_cleanly(tmp_path):
    """How the tracker is asked to stop where no signal can reach it (a
    DeskWatch started without a console on Windows)."""
    tracker, fake, _ = make_tracker(tmp_path, ["person_at_desk"] * 40)
    try:
        drive(tracker, fake, 10)
        assert tracker.running is True
        db.push_command(tracker.conn, "shutdown")
        tracker._tick(T0 + 10)
        assert tracker.running is False
    finally:
        tracker.conn.close()


def test_a_shutdown_meant_for_an_earlier_tracker_is_ignored(tmp_path):
    """A request that outlived the tracker it was sent to must not make the
    next one exit the moment it starts -- that would be a restart loop."""
    conn = db.connect(tmp_path / "deskwatch.db")
    db.init_db(conn)
    db.push_command(conn, "shutdown")  # queued before this tracker exists
    conn.close()

    tracker, fake, _ = make_tracker(tmp_path, ["person_at_desk"] * 40)
    try:
        drive(tracker, fake, 5)
        assert tracker.running is True
        assert db.take_commands(tracker.conn, T0 + 5) == [], "consumed, not left to fire later"
    finally:
        tracker.conn.close()


def test_stopping_leaves_no_shutdown_request_behind(tmp_path):
    tracker, fake, _ = make_tracker(tmp_path, ["person_at_desk"] * 40)
    drive(tracker, fake, 10)
    # The request arrives, but a signal wins the race and the loop never reads it.
    db.push_command(tracker.conn, "shutdown")
    tracker._shutdown()

    conn = db.connect(tmp_path / "deskwatch.db")
    try:
        assert db.take_commands(conn, T0 + 20) == []
    finally:
        conn.close()


def test_the_hotkey_can_be_switched_off_in_config(tmp_path):
    """`hotkey_enabled` was written to every config file and read by nothing."""
    tracker = Tracker(
        tmp_path, Config(hotkey_enabled=False),
        source=FakeCamera([]), perception=StubPerception(),
    )
    try:
        assert isinstance(tracker.hotkey, NullHotkey)
        tracker.hotkey.start()  # must not import pynput or hook the keyboard
        assert tracker.hotkey.active is False
    finally:
        tracker.conn.close()


def _status_as_left_by(tmp_path, *, paused, clean, age_s=5.0):
    """Write the status row a previous tracker would have left behind."""
    conn = db.connect(tmp_path / "deskwatch.db")
    db.init_db(conn)
    then = time.time() - age_s
    db.write_status(
        conn,
        state=None if clean else Activity.PAUSED,
        paused_reason=None,
        state_since_utc=None if clean else then - 60,
        reading=None,
        open_segment_start_utc=None if clean else then - 60,
        pending=None,
        camera_status="released",
        fps=1.0,
        paused=paused,
        now=then,
    )
    conn.close()


def test_a_tracker_killed_while_paused_comes_back_paused(tmp_path):
    """You paused it for a call; then it crashed and was restarted. Coming back
    with the camera on would undo your pause without telling you."""
    _status_as_left_by(tmp_path, paused=True, clean=False)
    tracker, _, _ = make_tracker(tmp_path, [])
    try:
        assert tracker._was_paused_when_killed() is True
    finally:
        tracker.conn.close()


def test_a_clean_stop_and_start_begins_unpaused(tmp_path):
    _status_as_left_by(tmp_path, paused=True, clean=True)
    tracker, _, _ = make_tracker(tmp_path, [])
    try:
        assert tracker._was_paused_when_killed() is False
    finally:
        tracker.conn.close()


def test_a_pause_does_not_silently_outlive_the_night(tmp_path):
    """Paused, then the computer was switched off (a hard kill, on Windows).
    Next morning it starts fresh: a pause nobody remembers would cost the day."""
    _status_as_left_by(tmp_path, paused=True, clean=False, age_s=8 * 3600)
    tracker, _, _ = make_tracker(tmp_path, [])
    try:
        assert tracker._was_paused_when_killed() is False
    finally:
        tracker.conn.close()


def test_a_tracker_killed_while_running_comes_back_running(tmp_path):
    _status_as_left_by(tmp_path, paused=False, clean=False)
    tracker, _, _ = make_tracker(tmp_path, [])
    try:
        assert tracker._was_paused_when_killed() is False
    finally:
        tracker.conn.close()


# --------------------------------------------------------------------------
# Commands meant for an earlier tracker
# --------------------------------------------------------------------------


@pytest.mark.parametrize("command", ["pause", "toggle_pause", "resume"])
def test_a_command_meant_for_an_earlier_tracker_is_ignored(tmp_path, command):
    """Pause was clicked on the dashboard while DeskWatch was off. Hours or days
    later it starts: obeying that click now would switch the tracking off (or
    back on) behind your back."""
    conn = db.connect(tmp_path / "deskwatch.db")
    db.init_db(conn)
    db.push_command(conn, command)
    conn.close()

    tracker, fake, _ = make_tracker(tmp_path, ["person_at_desk"] * 40)
    try:
        drive(tracker, fake, 5)
        assert tracker.paused is False
        assert db.take_commands(tracker.conn, T0 + 5) == [], "consumed, not left to fire later"
    finally:
        tracker.capture.stop()
        tracker.conn.close()


def test_a_fresh_command_is_obeyed_whatever_the_clock_says(tmp_path):
    """Old or new is decided by the order the commands were queued in, never by
    their timestamps: a clock that was set back must not make a real click look
    like a leftover."""
    tracker, fake, _ = make_tracker(tmp_path, ["person_at_desk"] * 40)
    try:
        drive(tracker, fake, 5)
        db.push_command(tracker.conn, "pause")
        tracker.conn.execute("UPDATE commands SET created_utc = created_utc - 7200")
        tracker._tick(T0 + 5)
        assert tracker.paused is True
    finally:
        tracker.capture.stop()
        tracker.conn.close()


# --------------------------------------------------------------------------
# The camera goes away
# --------------------------------------------------------------------------


def _stored(tmp_path):
    """(activity, start, end) of every stored segment, in seconds after T0."""
    conn = db.connect(tmp_path / "deskwatch.db")
    try:
        return [
            (r["activity"], r["start_utc"] - T0, r["end_utc"] - T0)
            for r in conn.execute("SELECT * FROM segments ORDER BY start_utc")
        ]
    finally:
        conn.close()


def test_a_long_camera_outage_is_not_credited_to_what_you_did_before(tmp_path):
    """Ten minutes at the desk, then the camera is gone for four hours (unplugged,
    or taken by another app), then DeskWatch is stopped. Frames existed for ten
    minutes, so ten minutes is all that may be recorded."""
    tracker, fake, _ = make_tracker(tmp_path, ["person_at_desk"] * 600)
    drive(tracker, fake, 600)
    for i in range(600, 600 + 4 * 3600, 30):  # ticks, but no frames
        tracker._tick(T0 + i)

    st = db.read_status(tracker.conn)
    assert st["open_segment_start_utc"] is None, "nothing is in progress while blind"
    assert st["state"] is None

    tracker._shutdown()
    assert _stored(tmp_path) == [(Activity.AT_DESK.value, 0.0, 599.0)]


def test_stopping_during_a_short_outage_ends_the_segment_at_the_last_frame(tmp_path):
    tracker, fake, _ = make_tracker(tmp_path, ["person_at_desk"] * 600)
    drive(tracker, fake, 600)
    for i in range(600, 660):  # a minute without frames: too short to be a gap
        tracker._tick(T0 + i)
    assert tracker.fsm.state is Activity.AT_DESK, "a short outage does not end the segment"

    tracker._shutdown()  # the real clock is years after T0
    [(activity, start, end)] = _stored(tmp_path)
    assert (activity, start) == (Activity.AT_DESK.value, 0.0)
    assert 599.0 <= end <= 600.0, "ends where the frames ended, not at the stop"


# --------------------------------------------------------------------------
# The clock is changed
# --------------------------------------------------------------------------


def test_setting_the_clock_back_does_not_stop_the_recording(tmp_path):
    tracker, fake, _ = make_tracker(tmp_path, ["person_at_desk"] * 400)
    try:
        drive(tracker, fake, 200)
        back = T0 + 200 - 3600  # someone sets the clock back an hour
        drive(tracker, fake, 200, start=back)

        assert tracker.fsm.state is Activity.AT_DESK, "recording again, on the new clock"
        assert tracker.fsm.state_since >= back
        # What was recorded before the step ends where it really ended.
        assert (Activity.AT_DESK.value, 0.0, 199.0) in _stored(tmp_path)
        beats = db.heartbeats_between(tracker.conn, back, back + 200)
        assert len(beats) >= 3, "heartbeats carry on at once, on the new clock"
    finally:
        tracker.conn.close()


class SteppingClock:
    """Stands in for the `time` module inside deskwatch.tracker."""

    def __init__(self, wall: float) -> None:
        self.wall = wall
        self.mono = 1000.0

    def time(self) -> float:
        return self.wall

    def monotonic(self) -> float:
        return self.mono

    def perf_counter(self) -> float:
        # The clock the loop paces itself on: forwards only, like monotonic.
        return self.mono

    def sleep(self, seconds: float) -> None:
        self.wall += seconds
        self.mono += seconds


def test_the_loop_keeps_its_pace_when_the_clock_is_set_back(tmp_path, monkeypatch):
    """Regression: the loop waited for the wall clock to catch up with its next
    tick, so setting the clock back an hour froze the tracker for an hour -- no
    recording, no pause, no status."""
    from deskwatch import tracker as trk

    tracker, _, _ = make_tracker(tmp_path, [])
    clock = SteppingClock(T0)
    monkeypatch.setattr(trk, "time", clock)
    seen: list[float] = []

    def tick(now: float) -> None:
        seen.append(now)
        if len(seen) == 10:
            clock.wall -= 3600
        if len(seen) == 40:
            tracker.running = False

    tracker._tick = tick
    try:
        tracker._loop()
        assert len(seen) == 40
        assert clock.mono - 1000.0 < 45, "one tick a second, clock change or not"
        assert seen[-1] < T0, "ticks carry the wall time, whatever it now says"
    finally:
        tracker.conn.close()


# --------------------------------------------------------------------------
# A pause must hold
# --------------------------------------------------------------------------


@pytest.fixture()
def restore_signals():
    names = [n for n in ("SIGINT", "SIGTERM", "SIGBREAK") if hasattr(signal, n)]
    before = {n: signal.getsignal(getattr(signal, n)) for n in names}
    yield
    for n, handler in before.items():
        signal.signal(getattr(signal, n), handler)


class LoadCrashes(StubPerception):
    """The restart dies while loading the models, before its first tick."""

    def load(self) -> None:
        raise RuntimeError("simulated crash while loading the models")


def test_a_pause_survives_a_restart_that_dies_before_its_first_tick(tmp_path, restore_signals):
    """Paused, crashed, restarted -- and the restart crashed too, before it ever
    ticked. The one after that must still come back paused: starting the camera
    there would undo your pause without telling you."""
    _status_as_left_by(tmp_path, paused=True, clean=False)

    first = Tracker(
        tmp_path, Config(), source=FakeCamera([]), perception=LoadCrashes(), hotkey=NoHotkey()
    )
    assert first._was_paused_when_killed() is True
    with pytest.raises(RuntimeError):
        first.run()
    first.conn.close()

    second, _, _ = make_tracker(tmp_path, [])
    try:
        assert second._was_paused_when_killed() is True
    finally:
        second.conn.close()


# --------------------------------------------------------------------------
# Delete means delete
# --------------------------------------------------------------------------


def test_deleting_everything_also_forgets_what_is_in_progress(tmp_path):
    """"Delete all history" while you sit at the desk: the desk session that was
    already running must not come back, with its old start time, when it ends."""
    script = ["person_at_desk"] * 300 + ["empty"] * 300
    tracker, fake, _ = make_tracker(tmp_path, script)
    try:
        drive(tracker, fake, 200)

        web = db.connect(tmp_path / "deskwatch.db")
        db.delete_all(web)
        web.close()

        drive(tracker, fake, 400, start=T0 + 200)
        stored = _stored(tmp_path)
        assert [a for a, _, _ in stored] == [Activity.AT_DESK.value]
        assert stored[0][1] >= 200.0, "nothing from before the deletion survives"
    finally:
        tracker.conn.close()


def test_deleting_a_span_clips_the_segment_in_progress(tmp_path):
    tracker, fake, _ = make_tracker(tmp_path, ["person_at_desk"] * 300)
    try:
        drive(tracker, fake, 200)

        web = db.connect(tmp_path / "deskwatch.db")
        db.delete_range(web, T0 + 100, T0 + 150)
        web.close()

        tracker.capture.queue.put(fake.read())
        tracker._tick(T0 + 200)
        assert _stored(tmp_path) == [(Activity.AT_DESK.value, 0.0, 100.0)]
        assert tracker.fsm.state is Activity.AT_DESK
        assert tracker.fsm.state_since == T0 + 150
    finally:
        tracker.conn.close()


def test_the_log_says_how_the_tracker_is_doing_never_what_you_were_doing(tmp_path, caplog):
    script = ["person_at_desk"] * 200 + ["empty"] * 200
    tracker, fake, _ = make_tracker(tmp_path, script)
    with caplog.at_level(logging.INFO, logger="deskwatch"):
        drive(tracker, fake, 400)
        tracker._shutdown()

    text = "\n".join(r.getMessage() for r in caplog.records if r.levelno >= logging.INFO)
    assert "heartbeat" in text, "the health line is still there"
    for word in ("at_desk", "away", "sitting", "Desk"):
        assert word not in text

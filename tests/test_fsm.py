"""Exhaustive tests for the state machine.

Every test drives a synthetic observation stream; no camera, no clock, no DB.
"""

from __future__ import annotations

import pytest

from deskwatch.activities import Activity as State
from deskwatch.config import MIN_SEGMENT_S
from deskwatch.fsm import Control, FsmState, PauseReason, Segment, flush, step


class Obs:
    """The observation vocabulary, under the names the tests already use."""

    PERSON_AT_DESK = State.AT_DESK
    PERSON_IN_ROOM = State.MOVING_ABOUT
    NO_PERSON = State.AWAY
    DARK = State.UNOBSERVED
    COVERED = Control.COVERED
    MANUAL_PAUSE = Control.MANUAL_PAUSE

    @classmethod
    def all(cls):
        return [
            cls.PERSON_AT_DESK, cls.PERSON_IN_ROOM, cls.NO_PERSON,
            cls.DARK, cls.COVERED, cls.MANUAL_PAUSE,
        ]

T0 = 1_700_000_000.0  # arbitrary fixed epoch; the FSM never reads a clock


def run(stream: list[Obs], start: float = T0) -> tuple[FsmState, list[Segment], float]:
    """Feed a stream at 1 Hz. Returns (state, emitted segments, last tick time)."""
    st = FsmState()
    out: list[Segment] = []
    now = start
    for i, obs in enumerate(stream):
        now = start + i
        st, emitted = step(st, obs, now)
        out += emitted
    return st, out, now


def run_and_flush(stream: list[Obs], start: float = T0) -> list[Segment]:
    st, out, now = run(stream, start)
    _, tail = flush(st, now)
    return out + tail


def assert_contiguous(segments: list[Segment]) -> None:
    """No gaps, no overlaps, no zero/negative durations."""
    for seg in segments:
        assert seg.end_utc > seg.start_utc, f"non-positive duration: {seg}"
    for a, b in zip(segments, segments[1:], strict=False):
        assert a.end_utc == b.start_utc, f"boundary break between {a} and {b}"


# --------------------------------------------------------------------------
# Committing, dwell and backdating
# --------------------------------------------------------------------------


def test_first_observation_commits_immediately():
    st, _, _ = run([Obs.PERSON_AT_DESK])
    assert st.state is State.AT_DESK
    assert st.state_since == T0


def test_transition_needs_seven_of_ten_ticks():
    # 20 s at desk, then in-room. The window is 10 ticks and needs 70%, so the
    # 7th consecutive in-room tick is the one that flips it.
    st = FsmState()
    now = T0
    for i in range(20):
        st, _ = step(st, Obs.PERSON_AT_DESK, T0 + i)
    assert st.state is State.AT_DESK

    for i in range(6):
        now = T0 + 20 + i
        st, _ = step(st, Obs.PERSON_IN_ROOM, now)
        assert st.state is State.AT_DESK, f"flipped too early after {i + 1} ticks"

    st, _ = step(st, Obs.PERSON_IN_ROOM, T0 + 26)  # 7th in-room tick
    assert st.state is State.MOVING_ABOUT


def test_transition_is_backdated_to_first_tick_of_winning_run():
    # Desk until t=99, in-room from t=100. The commit happens at t=106 but the
    # boundary must land at t=100, when the person actually moved.
    stream = [Obs.PERSON_AT_DESK] * 100 + [Obs.PERSON_IN_ROOM] * 60
    segments = run_and_flush(stream)
    assert segments[0].state is State.AT_DESK
    assert segments[0].start_utc == T0
    assert segments[0].end_utc == T0 + 100
    assert segments[1].state is State.MOVING_ABOUT
    assert segments[1].start_utc == T0 + 100
    assert_contiguous(segments)


def test_single_tick_flicker_is_suppressed():
    stream: list[Obs] = []
    for _ in range(12):
        stream += [Obs.PERSON_AT_DESK] * 9 + [Obs.PERSON_IN_ROOM]  # 10% noise
    st, emitted, _ = run(stream)
    assert st.state is State.AT_DESK
    assert emitted == [], "a lone stray tick every 10 s must not create segments"


def test_alternating_noise_never_commits():
    # 50/50 flapping: no candidate ever reaches 70%.
    stream = [Obs.PERSON_AT_DESK, Obs.PERSON_IN_ROOM] * 40
    st, emitted, _ = run(stream)
    assert st.state is State.AT_DESK  # the very first tick, never overturned
    assert emitted == []


# --------------------------------------------------------------------------
# Minimum segment duration (pending-emit)
# --------------------------------------------------------------------------


def test_short_segment_is_absorbed_into_its_neighbours():
    # Desk, a 20 s trip out of the zone, desk again -> ONE desk segment.
    stream = (
        [Obs.PERSON_AT_DESK] * 600 + [Obs.PERSON_IN_ROOM] * 20 + [Obs.PERSON_AT_DESK] * 600
    )
    segments = run_and_flush(stream)
    assert [s.state for s in segments] == [State.AT_DESK]
    assert segments[0].duration_s == pytest.approx(len(stream) - 1)
    assert_contiguous(segments)


def test_segment_at_the_minimum_survives():
    # A 30 s in-room segment is exactly at the threshold and must be kept.
    stream = (
        [Obs.PERSON_AT_DESK] * 600 + [Obs.PERSON_IN_ROOM] * 30 + [Obs.PERSON_AT_DESK] * 600
    )
    segments = run_and_flush(stream)
    assert [s.state for s in segments] == [State.AT_DESK, State.MOVING_ABOUT, State.AT_DESK]
    assert segments[1].duration_s >= MIN_SEGMENT_S
    assert_contiguous(segments)


def test_short_paused_segment_is_exempt_and_kept():
    # Covering the lens for 8 s is well under 30 s but must still be recorded:
    # it is a deliberate pause, not detector noise.
    stream = (
        [Obs.PERSON_AT_DESK] * 600 + [Obs.COVERED] * 8 + [Obs.PERSON_AT_DESK] * 600
    )
    segments = run_and_flush(stream)
    states = [(s.state, s.paused_reason) for s in segments]
    assert states == [
        (State.AT_DESK, None),
        (State.PAUSED, PauseReason.COVERED),
        (State.AT_DESK, None),
    ]
    assert segments[1].duration_s < MIN_SEGMENT_S
    assert_contiguous(segments)


def test_short_unobserved_segment_is_exempt_and_kept():
    stream = [Obs.PERSON_AT_DESK] * 600 + [Obs.DARK] * 15 + [Obs.PERSON_AT_DESK] * 600
    segments = run_and_flush(stream)
    assert [s.state for s in segments] == [
        State.AT_DESK,
        State.UNOBSERVED,
        State.AT_DESK,
    ]
    assert segments[1].duration_s < MIN_SEGMENT_S
    assert_contiguous(segments)


def test_pending_segment_is_emitted_once_successor_reaches_thirty_seconds():
    # The desk segment must not sit unwritten forever: it is released as soon as
    # the segment that follows it has lasted 30 s.
    st = FsmState()
    for i in range(600):
        st, _ = step(st, Obs.PERSON_AT_DESK, T0 + i)

    emitted_total: list[Segment] = []
    for i in range(600, 700):
        st, emitted = step(st, Obs.PERSON_IN_ROOM, T0 + i)
        emitted_total += emitted

    assert len(emitted_total) == 1
    assert emitted_total[0].state is State.AT_DESK
    # In-room commits at t=606 (7th tick), backdated to 600; released 30 s later.
    assert st.pending is None


# --------------------------------------------------------------------------
# AWAY
# --------------------------------------------------------------------------


def test_away_requires_sixty_seconds_of_no_person():
    st = FsmState()
    for i in range(120):
        st, _ = step(st, Obs.PERSON_AT_DESK, T0 + i)

    # Anything short of a full minute of nobody in frame is not yet AWAY.
    for i in range(60):  # t+120 .. t+179, i.e. up to 59 s elapsed
        st, _ = step(st, Obs.NO_PERSON, T0 + 120 + i)
        assert st.state is State.AT_DESK, f"went AWAY after only {i}s"

    st, _ = step(st, Obs.NO_PERSON, T0 + 180)  # 60 s elapsed
    assert st.state is State.AWAY


def test_away_is_backdated_to_the_moment_the_person_vanished():
    stream = [Obs.PERSON_AT_DESK] * 300 + [Obs.NO_PERSON] * 300
    segments = run_and_flush(stream)
    assert [s.state for s in segments] == [State.AT_DESK, State.AWAY]
    assert segments[0].end_utc == T0 + 300  # not T0 + 360
    assert segments[1].start_utc == T0 + 300
    assert_contiguous(segments)


def test_away_countdown_restarts_if_person_reappears():
    # Gone 40 s, back for a couple of seconds, gone again: AWAY must not fire
    # on the old run.
    stream = (
        [Obs.PERSON_AT_DESK] * 120
        + [Obs.NO_PERSON] * 40
        + [Obs.PERSON_IN_ROOM] * 2
        + [Obs.NO_PERSON] * 30
    )
    st, _, _ = run(stream)
    assert st.state is State.AT_DESK  # 30 s < 60 s of the *new* run


def test_one_isolated_sighting_does_not_restart_the_away_countdown():
    """A single tick of "someone there" in an otherwise empty minute is the
    detector seeing a coat on a chair, far more often than a person who came
    back for one second. It used to restart the countdown every time."""
    stream = (
        [Obs.PERSON_AT_DESK] * 120
        + [Obs.NO_PERSON] * 40
        + [Obs.PERSON_AT_DESK] * 1
        + [Obs.NO_PERSON] * 30
    )
    st, _, _ = run(stream)
    assert st.state is State.AWAY


def test_an_empty_room_with_a_false_sighting_now_and_then_is_away():
    """Measured before the fix: one false sighting every 45 s kept an empty
    room recorded as "at desk" for the whole hour."""
    hour = ([Obs.NO_PERSON] * 44 + [Obs.PERSON_AT_DESK]) * 80
    segments = run_and_flush([Obs.PERSON_AT_DESK] * 120 + hour)

    assert [s.state for s in segments] == [State.AT_DESK, State.AWAY]
    assert segments[1].start_utc == T0 + 120, "backdated to when you really left"
    assert_contiguous(segments)


def test_two_sightings_in_a_row_are_someone_coming_back():
    stream = [Obs.PERSON_AT_DESK] * 120 + ([Obs.NO_PERSON] * 44 + [Obs.PERSON_AT_DESK] * 2) * 40
    st, _, _ = run(stream)
    assert st.state is State.AT_DESK, "the countdown restarts each time, as before"


def test_dark_is_unobserved_not_away():
    stream = [Obs.PERSON_AT_DESK] * 120 + [Obs.DARK] * 300
    segments = run_and_flush(stream)
    assert [s.state for s in segments] == [State.AT_DESK, State.UNOBSERVED]
    assert all(s.state is not State.AWAY for s in segments)
    assert_contiguous(segments)


# --------------------------------------------------------------------------
# Pause: both flavours
# --------------------------------------------------------------------------


def test_manual_pause_commits_on_the_very_first_tick():
    st = FsmState()
    for i in range(120):
        st, _ = step(st, Obs.PERSON_AT_DESK, T0 + i)
    st, _ = step(st, Obs.MANUAL_PAUSE, T0 + 120)
    assert st.state is State.PAUSED
    assert st.paused_reason is PauseReason.MANUAL
    assert st.state_since == T0 + 120  # not backdated: the pause happened now


def test_manual_pause_resumes_on_the_first_real_observation():
    stream = (
        [Obs.PERSON_AT_DESK] * 120 + [Obs.MANUAL_PAUSE] * 600 + [Obs.PERSON_AT_DESK] * 120
    )
    segments = run_and_flush(stream)
    states = [(s.state, s.paused_reason) for s in segments]
    assert states == [
        (State.AT_DESK, None),
        (State.PAUSED, PauseReason.MANUAL),
        (State.AT_DESK, None),
    ]
    assert segments[1].start_utc == T0 + 120
    assert segments[1].end_utc == T0 + 720
    assert_contiguous(segments)


def test_covered_pause_auto_resumes_after_three_clean_ticks():
    st = FsmState()
    for i in range(120):
        st, _ = step(st, Obs.PERSON_AT_DESK, T0 + i)
    for i in range(30):
        st, _ = step(st, Obs.COVERED, T0 + 120 + i)
    assert st.is_covered_paused

    st, _ = step(st, Obs.PERSON_AT_DESK, T0 + 150)
    assert st.is_covered_paused, "one clean tick is not enough"
    st, _ = step(st, Obs.PERSON_AT_DESK, T0 + 151)
    assert st.is_covered_paused, "two clean ticks are not enough"
    st, _ = step(st, Obs.PERSON_AT_DESK, T0 + 152)
    assert st.state is State.AT_DESK  # third clean tick resumes
    assert st.state_since == T0 + 150  # backdated to the first clean tick


def test_covered_pause_is_never_logged_as_away():
    # The lens is covered for 10 minutes. No person is visible the whole time,
    # but this must read as PAUSED, never AWAY.
    stream = [Obs.PERSON_AT_DESK] * 120 + [Obs.COVERED] * 600 + [Obs.PERSON_AT_DESK] * 120
    segments = run_and_flush(stream)
    assert all(s.state is not State.AWAY for s in segments)
    assert segments[1].state is State.PAUSED
    assert segments[1].paused_reason is PauseReason.COVERED
    assert segments[1].duration_s == pytest.approx(600)


def test_covered_flicker_does_not_bounce_out_of_pause():
    # A brief uncovering (2 ticks) should not resume: it needs 3 in a row.
    st = FsmState()
    for i in range(60):
        st, _ = step(st, Obs.PERSON_AT_DESK, T0 + i)
    for i in range(20):
        st, _ = step(st, Obs.COVERED, T0 + 60 + i)
    st, _ = step(st, Obs.PERSON_AT_DESK, T0 + 80)
    st, _ = step(st, Obs.PERSON_AT_DESK, T0 + 81)
    st, _ = step(st, Obs.COVERED, T0 + 82)
    assert st.is_covered_paused


def test_manual_pause_wins_over_covered():
    st = FsmState()
    for i in range(30):
        st, _ = step(st, Obs.COVERED, T0 + i)
    assert st.paused_reason is PauseReason.COVERED
    st, _ = step(st, Obs.MANUAL_PAUSE, T0 + 30)
    assert st.paused_reason is PauseReason.MANUAL


# --------------------------------------------------------------------------
# Gaps, flushing, determinism
# --------------------------------------------------------------------------


def test_long_tick_gap_closes_the_open_segment_at_the_last_heartbeat():
    # The machine slept for an hour. The desk segment must not swallow it.
    st = FsmState()
    for i in range(120):
        st, _ = step(st, Obs.PERSON_AT_DESK, T0 + i)
    st, emitted = step(st, Obs.PERSON_AT_DESK, T0 + 119 + 3600)
    assert len(emitted) == 1
    assert emitted[0].state is State.AT_DESK
    assert emitted[0].end_utc == T0 + 119, "segment must end at the last real tick"
    assert st.state is State.AT_DESK
    assert st.state_since == T0 + 119 + 3600  # fresh start after the hole


def test_flush_closes_pending_and_open_segments():
    # 7 in-room ticks are exactly enough to commit, so at shutdown there is a
    # pending desk segment AND an open in-room segment. Both must survive.
    stream = [Obs.PERSON_AT_DESK] * 100 + [Obs.PERSON_IN_ROOM] * 7
    st, emitted, now = run(stream)
    assert emitted == [], "in-room has not lasted 30 s, so nothing is final yet"
    _, tail = flush(st, now)
    assert [s.state for s in tail] == [State.AT_DESK, State.MOVING_ABOUT]
    assert_contiguous(tail)


def test_uncommitted_run_is_not_lost_on_flush():
    # A 5-tick in-room blip never wins the window, so the desk segment simply
    # runs through it: shutdown must still account for every second.
    stream = [Obs.PERSON_AT_DESK] * 100 + [Obs.PERSON_IN_ROOM] * 5
    st, emitted, now = run(stream)
    assert emitted == []
    _, tail = flush(st, now)
    assert [s.state for s in tail] == [State.AT_DESK]
    assert tail[0].start_utc == T0 and tail[0].end_utc == now


def test_replay_is_deterministic():
    stream = (
        [Obs.PERSON_AT_DESK] * 200
        + [Obs.NO_PERSON] * 100
        + [Obs.PERSON_IN_ROOM] * 40
        + [Obs.PERSON_AT_DESK] * 300
        + [Obs.COVERED] * 20
        + [Obs.PERSON_AT_DESK] * 100
        + [Obs.DARK] * 90
        + [Obs.MANUAL_PAUSE] * 50
        + [Obs.PERSON_AT_DESK] * 200
    )
    first = run_and_flush(stream)
    second = run_and_flush(stream)
    assert first == second
    assert_contiguous(first)
    assert len(first) > 5


@pytest.mark.parametrize("obs", Obs.all())
def test_every_observation_is_handled_from_every_state(obs: Obs):
    """No observation may crash the machine, whatever state it is in."""
    setups: dict[str, list[Obs]] = {
        "cold": [],
        "at_desk": [Obs.PERSON_AT_DESK] * 20,
        "in_room": [Obs.PERSON_IN_ROOM] * 20,
        "away": [Obs.NO_PERSON] * 80,
        "paused_manual": [Obs.MANUAL_PAUSE] * 5,
        "paused_covered": [Obs.COVERED] * 5,
        "unobserved": [Obs.DARK] * 20,
    }
    for name, prefix in setups.items():
        st, _, now = run(prefix)
        st, emitted = step(st, obs, now + 1)
        assert st.state is not None, name
        for seg in emitted:
            assert seg.end_utc > seg.start_utc, name


# --------------------------------------------------------------------------
# Forgetting a deleted span
# --------------------------------------------------------------------------


def _at_desk_since_t0(seconds=200):
    st = FsmState()
    for i in range(seconds):
        st, _ = step(st, Obs.PERSON_AT_DESK, T0 + i)
    return st


def test_forgetting_everything_starts_the_machine_over():
    from deskwatch.fsm import forget

    st, kept = forget(_at_desk_since_t0(), float("-inf"), float("inf"), T0 + 200)
    assert kept == []
    assert st == FsmState()


def test_forgetting_a_past_span_keeps_what_lies_outside_it():
    from deskwatch.fsm import forget

    st, kept = forget(_at_desk_since_t0(), T0 + 50, T0 + 80, T0 + 200)
    assert [(s.state, s.start_utc, s.end_utc) for s in kept] == [(State.AT_DESK, T0, T0 + 50)]
    assert (st.state, st.state_since) == (State.AT_DESK, T0 + 80)


def test_forgetting_a_span_that_touches_nothing_changes_nothing():
    from deskwatch.fsm import forget

    before = _at_desk_since_t0()
    st, kept = forget(before, T0 - 500, T0 - 100, T0 + 200)
    assert kept == [] and st == before


def test_forgetting_clips_the_pending_segment_too():
    from deskwatch.fsm import forget

    st = FsmState()
    for i in range(100):
        st, _ = step(st, Obs.PERSON_AT_DESK, T0 + i)
    for i in range(100, 115):  # away committed, the desk segment still pending
        st, _ = step(st, Obs.PERSON_IN_ROOM, T0 + i)
    assert st.pending is not None and st.pending.state is State.AT_DESK

    st, kept = forget(st, T0 + 60, T0 + 105, T0 + 115)
    assert st.pending is None
    assert [(s.state, s.start_utc, s.end_utc) for s in kept] == [(State.AT_DESK, T0, T0 + 60)]
    assert st.state_since == T0 + 105

"""Stillness must be judged on the tracked person's pixels, not the whole frame.

The failure this guards against: someone lies still in bed all night with a TV
flickering across the room. Whole-frame motion never drops below MOTION_STILL,
"still_seconds" never accumulates, and sleep is never detected. The person's
own bounding box is the only honest place to measure stillness.
"""

from __future__ import annotations

import numpy as np

from deskwatch.activities import (
    SLEEP_STILL_S,
    WAKE_EPISODES,
    WAKE_SUSTAINED_S,
    WAKE_WINDOW_S,
    Activity,
    Person,
)
from deskwatch.config import Config
from deskwatch.fsm import FsmState, flush, step
from deskwatch.observations import Observer, person_box_motion
from deskwatch.posture import Posture, PostureResult

BED = {"name": "Bed", "kind": "bed", "polygon": [[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]]}

#: A person lying in the left half of the frame (the bed zone).
SLEEPER = Person(x1=0.1, y1=0.3, x2=0.4, y2=0.7, confidence=0.9)
LYING = PostureResult(Posture.LYING, 0.9)


def tv_flicker_diff():
    """A 160x120 difference image: heavy change on the right (the TV), dead
    still on the left where the person is."""
    diff = np.zeros((120, 160), dtype=np.uint8)
    diff[:, 120:] = 200
    return diff


def test_person_box_motion_ignores_change_outside_the_box():
    assert person_box_motion(tv_flicker_diff(), SLEEPER) == 0.0


def test_person_box_motion_sees_change_inside_the_box():
    diff = np.zeros((120, 160), dtype=np.uint8)
    diff[40:80, 20:60] = 200  # inside the sleeper's box
    assert person_box_motion(diff, SLEEPER) > 0.5


def test_person_box_motion_refuses_a_degenerate_box():
    flat = Person(x1=0.5, y1=0.5, x2=0.5, y2=0.5, confidence=0.9)
    assert person_box_motion(np.zeros((120, 160), dtype=np.uint8), flat) is None


def test_a_tv_across_the_room_does_not_mask_sleep():
    observer = Observer(Config(zones=[BED]))
    diff = tv_flicker_diff()
    # Whole-frame motion is high every tick (the TV), but the sleeper's box is
    # dead still. After five minutes this must be SLEEPING.
    reading = None
    for _ in range(SLEEP_STILL_S + 5):
        reading = observer.observe(
            mean=110.0, std=30.0,
            people=[SLEEPER], postures=[LYING], objects=[],
            motion=0.25, dt=1.0, diff=diff,
        )
    assert reading.observation is Activity.SLEEPING


def test_without_a_diff_whole_frame_motion_still_counts():
    """First tick (no previous frame): the fallback must not invent stillness."""
    observer = Observer(Config(zones=[BED]))
    reading = None
    for _ in range(SLEEP_STILL_S + 5):
        reading = observer.observe(
            mean=110.0, std=30.0,
            people=[SLEEPER], postures=[LYING], objects=[],
            motion=0.25, dt=1.0, diff=None,
        )
    # Motion applied to the person, so this is lying awake, never sleep.
    assert reading.observation is Activity.IN_BED_AWAKE


def test_motion_energy_returns_a_three_tuple_contract():
    """Regression: motion_energy returns (energy, small, diff). Every caller
    (tracker, the spike CLI, tests) unpacks three values -- a 2-value unpack
    crashed `deskwatch spike` on its first frame."""
    frame = np.full((48, 64, 3), 100, dtype=np.uint8)
    from deskwatch.observations import motion_energy

    first = motion_energy(frame, None)
    assert len(first) == 3
    energy, small, diff = first
    assert energy == 0.0 and diff is None
    energy2, small2, diff2 = motion_energy(frame, small)
    assert diff2 is not None


# --------------------------------------------------------------------------
# Staying asleep: a sleeper who shifts is still asleep
# --------------------------------------------------------------------------

STILL_DIFF = np.zeros((120, 160), dtype=np.uint8)


def moving_diff():
    """Heavy change inside the sleeper's own box."""
    diff = np.zeros((120, 160), dtype=np.uint8)
    diff[40:80, 20:60] = 200
    return diff


def feed(observer, seconds, *, moving=False, people=(SLEEPER,), postures=(LYING,)):
    reading = None
    for _ in range(seconds):
        reading = observer.observe(
            mean=110.0, std=30.0,
            people=list(people), postures=list(postures), objects=[],
            motion=0.25 if moving else 0.0, dt=1.0,
            diff=moving_diff() if moving else STILL_DIFF,
        )
    return reading


def asleep_observer():
    observer = Observer(Config(zones=[BED]))
    assert feed(observer, SLEEP_STILL_S + 60).observation is Activity.SLEEPING
    return observer


def test_rolling_over_does_not_cost_five_minutes_of_sleep():
    """The defect: one twitch zeroed the stillness count, so the next five
    minutes were recorded as "in bed (awake)" -- every time, all night."""
    observer = asleep_observer()
    feed(observer, 6, moving=True)                       # a roll-over
    assert feed(observer, 1).observation is Activity.SLEEPING


def test_the_moment_of_movement_itself_is_not_called_sleep():
    # Lenient about the count, honest about the tick: while the body is moving
    # the reading says so. The state machine's dwell window absorbs it.
    observer = asleep_observer()
    assert feed(observer, 3, moving=True).observation is Activity.IN_BED_AWAKE


def test_sustained_movement_does_end_sleep():
    observer = asleep_observer()
    feed(observer, WAKE_SUSTAINED_S + 5, moving=True)    # this is being awake
    assert feed(observer, 30).observation is Activity.IN_BED_AWAKE
    # ...and getting back to sleep takes the full five still minutes again.
    assert feed(observer, SLEEP_STILL_S).observation is Activity.SLEEPING


def test_moving_little_and_often_ends_sleep():
    """Awake in bed -- reading, scrolling -- looks like many small movements,
    none of them long. That is not a sleeper shifting."""
    observer = asleep_observer()
    for _ in range(WAKE_EPISODES):
        feed(observer, 1, moving=True)
        feed(observer, 20)
    assert feed(observer, 1).observation is Activity.IN_BED_AWAKE


def test_a_couple_of_shifts_an_hour_apart_never_add_up():
    observer = asleep_observer()
    for _ in range(WAKE_EPISODES + 3):
        feed(observer, 5, moving=True)
        assert feed(observer, WAKE_WINDOW_S + 60).observation is Activity.SLEEPING


def test_falling_asleep_still_takes_unbroken_stillness():
    """The leniency is only for staying asleep. A twitch on the way there
    starts the five minutes again, exactly as before."""
    observer = Observer(Config(zones=[BED]))
    feed(observer, SLEEP_STILL_S - 60)
    feed(observer, 1, moving=True)
    assert feed(observer, SLEEP_STILL_S - 30).observation is Activity.IN_BED_AWAKE
    assert feed(observer, 40).observation is Activity.SLEEPING


def test_walking_into_a_still_empty_room_is_not_a_sleeper_stirring():
    """An empty room is perfectly still for hours. Whoever then walks in and
    lies down has not been asleep all that time."""
    observer = Observer(Config(zones=[BED]))
    feed(observer, 2 * SLEEP_STILL_S, people=(), postures=())   # nobody home
    standing = PostureResult(Posture.STANDING, 0.9)
    feed(observer, 5, moving=True, postures=(standing,))        # walks in
    assert feed(observer, 30).observation is Activity.IN_BED_AWAKE


def test_a_sleeper_the_detector_loses_for_a_moment_stays_asleep():
    """Under a blanket the pose model drops the person now and then. A still
    frame with nobody detected must not restart the count."""
    observer = asleep_observer()
    feed(observer, 5, people=(), postures=())
    assert feed(observer, 1).observation is Activity.SLEEPING


def test_a_roll_over_leaves_one_night_of_sleep_not_three_segments():
    """End to end through the state machine: what the timeline will show."""
    observer = Observer(Config(zones=[BED]))
    state, segments, now = FsmState(), [], 1_700_000_000.0

    def night(seconds, moving=False):
        nonlocal state, now
        for _ in range(seconds):
            reading = feed(observer, 1, moving=moving)
            state, out = step(state, reading.observation, now, reading.confidence)
            segments.extend(out)
            now += 1.0

    night(SLEEP_STILL_S + 1200)   # falls asleep
    night(8, moving=True)         # rolls over
    night(1800)                   # sleeps on
    state, out = flush(state, now)
    segments.extend(out)

    assert [s.state for s in segments] == [Activity.IN_BED_AWAKE, Activity.SLEEPING]
    assert segments[-1].duration_s > 3000, "one unbroken stretch of sleep"

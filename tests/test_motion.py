"""Stillness must be judged on the tracked person's pixels, not the whole frame.

The failure this guards against: someone lies still in bed all night with a TV
flickering across the room. Whole-frame motion never drops below MOTION_STILL,
"still_seconds" never accumulates, and sleep is never detected. The person's
own bounding box is the only honest place to measure stillness.
"""

from __future__ import annotations

import numpy as np

from deskwatch.activities import SLEEP_STILL_S, Activity, Person
from deskwatch.config import Config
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

"""Frame -> observation.

Everything that reasons lives in pure functions taking numbers, so it can be
tested exhaustively without a camera. Only `frame_stats` and `motion_energy`
touch pixels, and they read them -- nothing here writes an image, ever.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .activities import (
    Activity,
    DetectedObject,
    Person,
    Verdict,
    apply_confidence_floor,
    classify_activity,
)
from .config import COVERED_CONFIRM_TICKS, DARK_CONFIRM_TICKS, Config, Zone
from .fsm import Control, Observation
from .posture import PostureResult, classify_posture

#: Covered/dark are measured on this downscaled grayscale copy.
STATS_SIZE = (160, 120)


@dataclass(frozen=True)
class Reading:
    """One tick's worth of understanding. Everything the UI needs to explain itself."""

    observation: Observation
    confidence: float
    reason: str
    posture: str
    zones: tuple[str, ...]
    objects: tuple[str, ...]
    people: int
    motion: float


def point_in_polygon(x: float, y: float, polygon: Sequence[Sequence[float]]) -> bool:
    """Standard ray-casting test. Polygon is normalised 0-1, >= 3 points."""
    if len(polygon) < 3:
        return False
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i][0], polygon[i][1]
        x2, y2 = polygon[(i + 1) % n][0], polygon[(i + 1) % n][1]
        if (y1 > y) != (y2 > y):
            x_cross = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < x_cross:
                inside = not inside
    return inside


def zones_containing(x: float, y: float, zones: Sequence[Zone]) -> list[Zone]:
    return [z for z in zones if point_in_polygon(x, y, z.polygon)]


def frame_stats(frame) -> tuple[float, float]:
    """Mean and standard deviation of a 160x120 grayscale copy. Read-only."""
    import cv2
    import numpy as np

    small = cv2.resize(frame, STATS_SIZE, interpolation=cv2.INTER_AREA)
    if small.ndim == 3:
        small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(np.mean(small)), float(np.std(small))


def motion_energy(frame, previous) -> tuple[float, "object"]:
    """Fraction of the frame that changed since the last tick, 0-1.

    Computed on the same small grayscale copy, so it costs almost nothing.
    Returns the energy and the small frame, to be passed back in next tick.
    """
    import cv2
    import numpy as np

    small = cv2.resize(frame, STATS_SIZE, interpolation=cv2.INTER_AREA)
    if small.ndim == 3:
        small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    if previous is None:
        return 0.0, small
    diff = cv2.absdiff(small, previous)
    changed = float(np.count_nonzero(diff > 18)) / diff.size
    return changed, small


class Observer:
    """Turns detections into an observation, with the small amount of memory the
    job genuinely needs: covered/dark debounce, and how long you have been still.
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self.zones = config.zone_objects()
        self._covered_streak = 0
        self._dark_streak = 0
        self._still_seconds = 0.0

    def reset(self) -> None:
        """Called when the camera is released, so nothing survives a pause."""
        self._covered_streak = 0
        self._dark_streak = 0
        self._still_seconds = 0.0

    def observe(
        self,
        mean: float,
        std: float,
        people: Sequence[Person],
        postures: Sequence[PostureResult],
        objects: Sequence[DetectedObject],
        motion: float,
        dt: float = 1.0,
    ) -> Reading:
        cfg = self.config

        covered_now = mean < cfg.covered_mean_max and std < cfg.covered_std_max
        dark_now = (
            mean < cfg.dark_mean_max and std >= cfg.dark_std_min and not people
        )
        self._covered_streak = self._covered_streak + 1 if covered_now else 0
        self._dark_streak = self._dark_streak + 1 if dark_now else 0

        if self._covered_streak >= COVERED_CONFIRM_TICKS:
            return Reading(
                Control.COVERED, 1.0, "the lens is covered", "-", (), (), 0, motion
            )
        if self._dark_streak >= DARK_CONFIRM_TICKS:
            # Dark is its own bucket. It is NOT sleep: inferring "asleep" from a
            # dark room would fabricate activity out of the absence of data.
            return Reading(
                Activity.UNOBSERVED,
                1.0,
                "too dark to see anything",
                "-",
                (),
                (),
                0,
                motion,
            )

        # Track stillness for the sleep rule.
        from .activities import MOTION_STILL

        if motion < MOTION_STILL:
            self._still_seconds += dt
        else:
            self._still_seconds = 0.0

        if not people:
            return Reading(
                Activity.AWAY, 0.95, "nobody visible in frame", "-", (), (), 0, motion
            )

        # Multi-person: the person whose posture we are most sure of wins. There
        # is no per-person attribution in this version -- the room has one story.
        best = max(range(len(people)), key=lambda i: postures[i].confidence)
        person = people[best]
        posture = postures[best]

        cx, cy = person.center
        zones = zones_containing(cx, cy, self.zones)
        kinds = [z.kind for z in zones]

        verdict: Verdict = apply_confidence_floor(
            classify_activity(
                person=person,
                posture=posture.posture,
                posture_confidence=posture.confidence,
                zones=kinds,
                objects=objects,
                motion=motion,
                still_seconds=self._still_seconds,
            )
        )

        return Reading(
            observation=verdict.activity,
            confidence=verdict.confidence,
            reason=verdict.reason,
            posture=posture.posture.value,
            zones=tuple(z.name for z in zones),
            objects=tuple(sorted({o.name for o in objects})),
            people=len(people),
            motion=motion,
        )

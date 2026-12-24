"""Frame -> observation.

Everything that reasons lives in pure functions taking numbers, so it can be
tested exhaustively without a camera. Only `frame_stats` and `motion_energy`
touch pixels, and they read them -- nothing here writes an image, ever.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

from .activities import (
    MOTION_ACTIVE,
    MOTION_STILL,
    SLEEP_STILL_S,
    SLEEPER_HOLD_MAX_S,
    SLEEPER_MEMORY_S,
    SLEEPER_UP_TICKS,
    WAKE_EPISODES,
    WAKE_SUSTAINED_S,
    WAKE_WINDOW_S,
    Activity,
    DetectedObject,
    Person,
    Verdict,
    ZoneKind,
    apply_confidence_floor,
    classify_activity,
)
from .config import COVERED_CONFIRM_TICKS, DARK_CONFIRM_TICKS, Config, Zone
from .fsm import Control, Observation
from .posture import Posture, PostureResult

#: Covered/dark are measured on this downscaled grayscale copy.
STATS_SIZE = (160, 120)

#: With more than one person in view, the one whose box overlaps the box
#: followed a moment ago by at least this much is taken to be the same one.
#: This is "the same spot", not "the same person": nobody is recognised.
FOLLOW_MIN_OVERLAP = 0.3
#: How long that spot is remembered through missed detections.
FOLLOW_MEMORY_S = 5.0
#: Places you lie down to rest. Lying in one of them is what can become sleep.
RESTING_ZONES = (ZoneKind.BED.value, ZoneKind.COUCH.value)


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


#: A pixel that changed by more than this (0-255) counts as motion.
MOTION_DIFF_THRESHOLD = 18


def motion_energy(frame, previous) -> tuple[float, object, object]:
    """Fraction of the frame that changed since the last tick, 0-1.

    Computed on the same small grayscale copy, so it costs almost nothing.
    Returns (whole-frame energy, the small frame to pass back next tick, and
    the raw difference image so motion can also be measured inside a person's
    box). The diff is None on the first tick.
    """
    import cv2
    import numpy as np

    small = cv2.resize(frame, STATS_SIZE, interpolation=cv2.INTER_AREA)
    if small.ndim == 3:
        small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    if previous is None:
        return 0.0, small, None
    diff = cv2.absdiff(small, previous)
    changed = float(np.count_nonzero(diff > MOTION_DIFF_THRESHOLD)) / diff.size
    return changed, small, diff


def box_overlap(a: Person, b: Person) -> float:
    """Intersection over union of two person boxes, 0-1."""
    w = min(a.x2, b.x2) - max(a.x1, b.x1)
    h = min(a.y2, b.y2) - max(a.y1, b.y1)
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
    return inter / union if union > 0 else 0.0


def person_box_motion(diff, person: Person) -> float | None:
    """Motion energy inside one person's bounding box, 0-1.

    Whole-frame motion is the wrong signal for stillness: a TV flickering, a
    curtain, or a second person moving elsewhere in the room would keep
    "still_seconds" at zero forever and sleep would never be detected. Only the
    pixels of the person we are actually tracking get a vote.

    Returns None when the box is degenerate, so the caller can fall back to the
    whole-frame number rather than treat "no box" as "no motion".
    """
    import numpy as np

    if person.x2 <= person.x1 or person.y2 <= person.y1:
        return None

    h, w = diff.shape[:2]
    # A small margin, because a sleeper's blanket moves just outside the box.
    pad_x = 0.02
    pad_y = 0.02
    x1 = max(0, int((person.x1 - pad_x) * w))
    x2 = min(w, int((person.x2 + pad_x) * w))
    y1 = max(0, int((person.y1 - pad_y) * h))
    y2 = min(h, int((person.y2 + pad_y) * h))
    if x2 <= x1 or y2 <= y1:
        return None
    box = diff[y1:y2, x1:x2]
    return float(np.count_nonzero(box > MOTION_DIFF_THRESHOLD)) / box.size


class Observer:
    """Turns detections into an observation, with the small amount of memory the
    job genuinely needs: covered/dark debounce, and how long you have been still.
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self.zones = config.zone_objects()
        self._covered_streak = 0
        self._dark_streak = 0
        self._reset_stillness()
        #: Seconds of observation so far. Not wall time: it only advances when
        #: we are fed a tick, which is what keeps this class a pure function of
        #: its inputs.
        self._clock = 0.0
        self._last_lying_at: float | None = None
        self._tv_zone_drawn = any(z.kind == ZoneKind.TV.value for z in self.zones)
        self._forget_people()

    def reset(self) -> None:
        """Called when the camera is released, so nothing survives a pause."""
        self._covered_streak = 0
        self._dark_streak = 0
        self._reset_stillness()
        self._last_lying_at = None
        self._forget_people()

    def _forget_people(self) -> None:
        #: The box followed on the last tick anyone was seen, and when.
        self._followed: Person | None = None
        self._followed_at = 0.0
        #: Where someone was last seen lying in a resting zone, and the names
        #: of those zones -- the place to keep watching if the detector loses
        #: them (see _held_asleep).
        self._sleeper: Person | None = None
        self._sleeper_zones: tuple[str, ...] = ()
        #: How long they have now gone unseen, in seconds.
        self._unseen_for = 0.0
        #: Ticks in a row on which the person followed was not lying there.
        self._up_run = 0

    def _reset_stillness(self) -> None:
        self._still_seconds = 0.0
        #: Length of the movement currently in progress, in seconds.
        self._moving_run = 0.0
        #: When each recent movement began (on self._clock).
        self._episodes: deque[float] = deque()

    def observe(
        self,
        mean: float,
        std: float,
        people: Sequence[Person],
        postures: Sequence[PostureResult],
        objects: Sequence[DetectedObject],
        motion: float,
        dt: float = 1.0,
        diff=None,
    ) -> Reading:
        """`motion` is whole-frame change energy; `diff` is the small difference
        image it was measured on (optional). When a person is visible and the
        diff is available, motion is re-measured inside that person's box, so a
        TV or a second person elsewhere in the room cannot mask stillness."""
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

        if not people:
            held = self._held_asleep(motion, dt, diff)
            if held is not None:
                return held
            self._track_stillness(motion, dt, lying=False)
            return Reading(
                Activity.AWAY, 0.95, "nobody visible in frame", "-", (), (), 0, motion
            )

        # Multi-person: there is no per-person attribution in this version --
        # the room has one story, and _choose decides whose it is.
        best = self._choose(people, postures)
        person = people[best]
        posture = postures[best]

        # Stillness (the sleep rule) is judged on THIS person's pixels, falling
        # back to the whole frame only when no diff is available yet.
        person_motion = person_box_motion(diff, person) if diff is not None else None
        effective_motion = person_motion if person_motion is not None else motion
        self._track_stillness(
            effective_motion, dt, lying=posture.posture is Posture.LYING
        )

        cx, cy = person.center
        zones = zones_containing(cx, cy, self.zones)
        kinds = [z.kind for z in zones]

        self._followed, self._followed_at = person, self._clock
        self._unseen_for = 0.0
        if posture.posture is Posture.LYING and any(k in RESTING_ZONES for k in kinds):
            self._sleeper = person
            self._sleeper_zones = tuple(z.name for z in zones)
            self._up_run = 0
        elif self._sleeper is not None:
            # Seen, and not lying where they slept. One such tick is the pose
            # model wobbling; a few in a row is someone who got up.
            self._up_run += 1
            if self._up_run >= SLEEPER_UP_TICKS:
                self._sleeper = None

        verdict: Verdict = apply_confidence_floor(
            classify_activity(
                person=person,
                posture=posture.posture,
                posture_confidence=posture.confidence,
                zones=kinds,
                objects=objects,
                motion=effective_motion,
                still_seconds=self._still_seconds,
                tv_zone_drawn=self._tv_zone_drawn,
                no_zones_drawn=not self.zones,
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
            motion=effective_motion,
        )

    def _choose(
        self, people: Sequence[Person], postures: Sequence[PostureResult]
    ) -> int:
        """Whose story the room tells, when more than one person is in view.

        In order: someone inside a drawn zone (zones are where your own
        activities happen), then whoever is where the person followed a moment
        ago was, then the larger -- nearer -- body. How sure the geometry is of
        a posture comes last: on its own it made a visitor standing in the room
        beat you sitting at your desk, every second, because standing is the
        posture it is surest of.
        """
        if len(people) == 1:
            return 0
        recent = (
            self._followed
            if self._followed is not None
            and self._clock - self._followed_at <= FOLLOW_MEMORY_S
            else None
        )

        def rank(i: int) -> tuple:
            p = people[i]
            overlap = box_overlap(p, recent) if recent is not None else 0.0
            same_spot = overlap >= FOLLOW_MIN_OVERLAP
            return (
                bool(zones_containing(*p.center, self.zones)),
                same_spot,
                overlap if same_spot else 0.0,
                (p.x2 - p.x1) * (p.y2 - p.y1),
                postures[i].confidence,
            )

        return max(range(len(people)), key=rank)

    def _held_asleep(self, motion: float, dt: float, diff) -> Reading | None:
        """Nobody is detected. If someone was asleep and nothing has moved where
        they lay, they still are -- the pose model loses people under a blanket.

        Stillness is measured in the box they were last seen in, not across the
        frame: a TV flickering across the room is not the sleeper moving. The
        hold ends, and the tick reads as nobody there, when that spot moves a
        lot (they got up, unseen), when the stay-asleep rule says they woke, or
        when they have gone unseen for SLEEPER_HOLD_MAX_S.
        """
        sleeper = self._sleeper
        if sleeper is None or self._still_seconds < SLEEP_STILL_S:
            return None
        there = person_box_motion(diff, sleeper) if diff is not None else None
        there = motion if there is None else there
        if there >= MOTION_ACTIVE or self._unseen_for >= SLEEPER_HOLD_MAX_S:
            self._sleeper = None
            return None

        self._unseen_for += dt
        self._track_stillness(there, dt, lying=True)
        if self._still_seconds < SLEEP_STILL_S:
            # Awake by the stay-asleep rule, and still not to be seen: no
            # honest way to say what they are doing. Let go.
            self._sleeper = None
            return Reading(
                Activity.AWAY, 0.95, "nobody visible in frame", "-", (), (), 0, there
            )
        return Reading(
            Activity.SLEEPING,
            0.6,
            "asleep, out of the camera's sight; nothing has moved where you lay "
            f"for {int(self._still_seconds // 60)} min",
            Posture.LYING.value,
            self._sleeper_zones,
            (),
            0,
            there,
        )

    def _track_stillness(self, motion: float, dt: float, lying: bool) -> None:
        """Update how long the room's one story has been "still".

        Falling asleep is strict: any movement before five still minutes are up
        starts the count again. Staying asleep is lenient (see WAKE_* in
        activities.py): a sleeper who shifts is still asleep, so the count is
        held rather than zeroed, unless the movement is sustained or keeps
        happening.
        """
        self._clock += dt
        if lying:
            self._last_lying_at = self._clock

        if motion < MOTION_STILL:
            self._still_seconds += dt
            self._moving_run = 0.0
            return

        asleep = self._still_seconds >= SLEEP_STILL_S
        sleeper_here = (
            self._last_lying_at is not None
            and self._clock - self._last_lying_at <= SLEEPER_MEMORY_S
        )
        if not (asleep and sleeper_here):
            self._reset_stillness()
            return

        if self._moving_run == 0.0:
            self._episodes.append(self._clock)
        self._moving_run += dt
        while self._episodes and self._clock - self._episodes[0] > WAKE_WINDOW_S:
            self._episodes.popleft()
        if self._moving_run > WAKE_SUSTAINED_S or len(self._episodes) >= WAKE_EPISODES:
            self._reset_stillness()

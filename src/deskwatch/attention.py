"""From instant signals to moments: "looked left for three seconds".

signals.py says where the head points in one frame. This module watches those
numbers over time and decides what is going on, quickly but without flicker:

  * where the person is looking, compared with their own usual direction
    (which it learns, because nobody's camera sits in the same place);
  * what they are doing on top of that -- phone in hand, hand at the face,
    arms up, standing;
  * when each of those began and ended, as *runs*. Every second of watched
    time belongs to exactly one "looking" run, so every second is accounted
    for, and a quiet hour is a handful of rows instead of 3,600.

Pure logic: it is handed a time and a reading and keeps no clock of its own, so
the tests drive it through hours in milliseconds.

NOT TUNED ON RECORDED FOOTAGE. The angles and waits below are first values,
chosen from the geometry and from what makes the labels steady.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from statistics import median

from .face import FaceReading
from .signals import Body


class Gaze(str, Enum):
    #: Facing the way they usually face -- for someone at a desk, the screen.
    SCREEN = "screen"
    LEFT = "left"
    RIGHT = "right"
    DOWN = "down"
    UP = "up"
    #: Turned right round: a profile, or the back of the head.
    TURNED = "turned"
    #: Someone is there, but the head cannot be read (too dark, hidden, too far).
    UNSEEN = "unseen"
    #: Nobody in view.
    ABSENT = "absent"


GAZE_LABELS: dict[str, str] = {
    Gaze.SCREEN.value: "Facing the screen",
    Gaze.LEFT.value: "Looking left",
    Gaze.RIGHT.value: "Looking right",
    Gaze.DOWN.value: "Looking down",
    Gaze.UP.value: "Looking up",
    Gaze.TURNED.value: "Turned away",
    Gaze.UNSEEN.value: "In view, face hidden",
    Gaze.ABSENT.value: "Not in view",
}

#: Things that can be true at the same time as any direction of looking.
PHONE = "phone"
DRINKING = "drinking"
HAND_AT_FACE = "hand_at_face"
ARMS_UP = "arms_up"
STANDING = "standing"
LEANING_IN = "leaning_in"
# These three need the face model (face.py).
EYES_CLOSED = "eyes_closed"
TALKING = "talking"
YAWNING = "yawning"
#: Hand gestures the hand model (hands.py) can name.
GESTURE_LABELS: dict[str, str] = {
    "thumbs_up": "Thumbs up",
    "thumbs_down": "Thumbs down",
    "open_palm": "Open hand",
    "pointing_up": "Pointing up",
    "peace_sign": "Peace sign",
    "rock_sign": "Rock sign",
}

ACTION_LABELS: dict[str, str] = {
    PHONE: "Phone in hand",
    DRINKING: "Drinking",
    HAND_AT_FACE: "Hand at face",
    ARMS_UP: "Arms up",
    STANDING: "Standing",
    LEANING_IN: "Leaning in",
    EYES_CLOSED: "Eyes closed",
    TALKING: "Talking",
    YAWNING: "Yawning",
    **GESTURE_LABELS,
}

GAZE_TRACK = "gaze"
ACTION_TRACK = "action"

#: How a finished run reads in a list: "16:42:07  Looked left  3 s".
PAST_LABELS: dict[str, str] = {
    Gaze.SCREEN.value: "Faced the screen",
    Gaze.LEFT.value: "Looked left",
    Gaze.RIGHT.value: "Looked right",
    Gaze.DOWN.value: "Looked down",
    Gaze.UP.value: "Looked up",
    Gaze.TURNED.value: "Turned away",
    Gaze.UNSEEN.value: "Face hidden",
    Gaze.ABSENT.value: "Out of view",
    PHONE: "Phone in hand",
    DRINKING: "Drank something",
    HAND_AT_FACE: "Hand at face",
    ARMS_UP: "Arms up",
    STANDING: "Stood up",
    LEANING_IN: "Leaned in",
    EYES_CLOSED: "Eyes closed",
    TALKING: "Talked",
    YAWNING: "Yawned",
    **GESTURE_LABELS,
}

# -- looking ------------------------------------------------------------------
#: Degrees off the usual direction before a look counts as a look, and the
#: smaller angle it has to come back inside before it is over. Two numbers so a
#: head held right at the edge does not flip back and forth.
YAW_ENTER, YAW_EXIT = 20.0, 13.0
PITCH_ENTER, PITCH_EXIT = 16.0, 10.0
#: Past this the face is side-on or gone: not a glance, a turn.
TURNED_YAW = 60.0
#: A new direction has to hold this long before it is believed. Long enough to
#: ignore one bad frame, short enough to feel immediate.
GAZE_SETTLE_S = 0.3
#: Nobody found for this long is "not in view". Shorter gaps are the detector
#: blinking, and the last direction is held through them.
ABSENT_AFTER_S = 1.0

# -- the usual direction -------------------------------------------------------
#: Frontal readings collected before the first "usual direction" is set.
BASELINE_FIRST_SAMPLES = 8
#: Only readings this close to the usual direction refine it: a long look at
#: the door must not drag "the screen" towards the door.
BASELINE_LEARN_WITHIN = 12.0
#: How slowly it follows (seconds). Slumping in the chair over an afternoon
#: moves the usual direction with you; one long stare does not.
BASELINE_TAU_S = 90.0
#: The first second can be wrong: someone sits down while glancing aside, and
#: that glance would be "the screen" for the rest of the day. So every frontal
#: reading is also kept (one each half second, for this long), and the usual
#: direction is moved to wherever the head has pointed for clearly longer.
BASELINE_WINDOW_S = 30 * 60.0
BASELINE_SAMPLE_S = 0.5
#: "Clearly longer": this many times the readings near the present usual
#: direction, plus a couple, so that one early look cannot do it.
BASELINE_RESEAT_RATIO = 1.5
BASELINE_RESEAT_MARGIN = 2
#: Readings are counted in bands this wide (degrees).
_BAND = 8.0

# -- actions -------------------------------------------------------------------
#: How long each has to be seen before it is on, and unseen before it is off.
ACTION_WAITS: dict[str, tuple[float, float]] = {
    # Objects are looked for once a second, so "off" must outlast a miss or two.
    PHONE: (0.0, 2.5),
    DRINKING: (0.0, 2.0),
    HAND_AT_FACE: (0.6, 0.6),
    ARMS_UP: (0.5, 0.5),
    STANDING: (1.0, 1.0),
    LEANING_IN: (1.5, 1.0),
    # Longer than any blink before it counts as closed.
    EYES_CLOSED: (1.0, 0.3),
    # Speech has pauses; a sentence should not be a dozen runs.
    TALKING: (0.8, 1.5),
    YAWNING: (1.0, 0.5),
    **{name: (0.4, 0.6) for name in GESTURE_LABELS},
}
#: Shoulders this much wider than usual mean the person has come closer.
LEAN_IN_RATIO = 1.18

# -- the face ------------------------------------------------------------------
#: An eye this closed (0 open, 1 shut) is shut.
EYE_SHUT = 0.6
#: Both eyes shut for less than this is a blink; longer is eyes closed.
BLINK_MAX_S = 0.8
#: Blinks are counted over this long.
BLINK_WINDOW_S = 60.0
#: The mouth is "moving" when its opening has swung by this much (0-1) within
#: MOUTH_WINDOW_S. Chewing swings it too: this cannot tell eating from talking.
MOUTH_MOVING = 0.07
MOUTH_WINDOW_S = 1.0
#: A mouth held this far open is a yawn (or a very long vowel).
MOUTH_YAWN = 0.6

# -- focus ---------------------------------------------------------------------
#: A look away shorter than this does not break a stretch of focus: checking
#: the clock is not losing your place.
GLANCE_S = 3.0


@dataclass(frozen=True)
class Run:
    """Something that was true from `start` to `end`."""

    track: str  # GAZE_TRACK or ACTION_TRACK
    kind: str
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class Moment:
    """What is true right now -- one of these per frame, for the live view."""

    gaze: Gaze
    gaze_since: float
    actions: tuple[str, ...]
    #: Head angles against the usual direction (degrees), when measurable.
    yaw: float | None
    pitch: float | None
    #: True once the usual direction has been learnt.
    calibrated: bool
    #: When the current stretch of focus began, or None when not focused.
    focus_since: float | None
    #: 0-1: how much the body is moving.
    movement: float
    #: When each action in `actions` began.
    action_since: tuple[float, ...] = ()
    #: True when the direction was measured on the eyes as well as the head.
    eyes: bool = False
    #: Blinks in the last minute, or None without a face to count them on.
    blinks: int | None = None


class _Latch:
    """On after `on_s` of seeing it, off after `off_s` of not."""

    __slots__ = ("on_s", "off_s", "on", "since", "_edge", "_last_seen")

    def __init__(self, on_s: float, off_s: float) -> None:
        self.on_s, self.off_s = on_s, off_s
        self.on = False
        self.since: float | None = None  # when it switched on
        self._edge: float | None = None  # when the opposite reading began
        self._last_seen: float | None = None

    def feed(self, t: float, seen: bool) -> tuple[bool, float] | None:
        """Returns (now_on, switched_at) when it changes, else None."""
        if seen:
            self._last_seen = t
        if seen == self.on:
            self._edge = None
            return None
        if self._edge is None:
            self._edge = t
        wait = self.on_s if seen else self.off_s
        if t - self._edge < wait:
            return None
        if seen:
            self.on, self.since = True, self._edge
            switched = self._edge
        else:
            # It stopped when it was last seen, not when we gave up waiting.
            self.on = False
            switched = self._last_seen if self._last_seen is not None else self._edge
            self.since = None
        self._edge = None
        return self.on, switched


class Baseline:
    """The direction this person usually faces, learnt as they sit there."""

    def __init__(self) -> None:
        self.yaw: float | None = None
        self.pitch: float | None = None
        self.width: float | None = None
        self._first: list[tuple[float, float | None]] = []
        #: (time, yaw, pitch) of frontal readings, wherever they pointed.
        self._seen: deque[tuple[float, float, float | None]] = deque()

    @property
    def ready(self) -> bool:
        return self.yaw is not None

    def note(self, t: float, yaw: float, pitch: float | None) -> None:
        """Every frontal reading passes through here, whichever way it points.

        If the head has pointed somewhere else for clearly longer than it has
        pointed at the "usual direction", the usual direction was wrong (or
        the chair or the camera moved) and it is moved there.
        """
        if self._seen and t - self._seen[-1][0] < BASELINE_SAMPLE_S:
            return
        self._seen.append((t, yaw, pitch))
        while self._seen[0][0] < t - BASELINE_WINDOW_S:
            self._seen.popleft()
        if self.yaw is None:
            return

        here = sum(1 for _, y, _ in self._seen if abs(y - self.yaw) <= BASELINE_LEARN_WITHIN)
        bands = Counter(round(y / _BAND) for _, y, _ in self._seen)
        most, where = 0, 0
        for band in bands:
            n = bands[band - 1] + bands[band] + bands[band + 1]
            if n > most:
                most, where = n, band
        if most <= BASELINE_RESEAT_RATIO * here + BASELINE_RESEAT_MARGIN:
            return
        there = [(y, p) for _, y, p in self._seen if abs(y - where * _BAND) <= 1.5 * _BAND]
        centre = median(y for y, _ in there)
        if abs(centre - self.yaw) <= BASELINE_LEARN_WITHIN:
            return
        self.yaw = centre
        pitches = [p for _, p in there if p is not None]
        if pitches:
            self.pitch = median(pitches)

    def reset(self) -> None:
        self.__init__()

    def learn(self, yaw: float, pitch: float | None, dt: float) -> None:
        if self.yaw is None:
            self._first.append((yaw, pitch))
            if len(self._first) >= BASELINE_FIRST_SAMPLES:
                self.yaw = median(y for y, _ in self._first)
                pitches = [p for _, p in self._first if p is not None]
                self.pitch = median(pitches) if pitches else None
                self._first = []
            return
        if abs(yaw - self.yaw) > BASELINE_LEARN_WITHIN:
            return
        a = min(1.0, dt / BASELINE_TAU_S)
        if pitch is not None:
            if self.pitch is None:
                self.pitch = pitch
            elif abs(pitch - self.pitch) <= BASELINE_LEARN_WITHIN:
                self.pitch += a * (pitch - self.pitch)
            else:
                return
        self.yaw += a * (yaw - self.yaw)

    def learn_width(self, width: float, dt: float) -> None:
        if self.width is None:
            self.width = width
        else:
            self.width += min(1.0, dt / BASELINE_TAU_S) * (width - self.width)


class Attention:
    def __init__(self) -> None:
        #: The usual direction, as each of the two instruments measures it. The
        #: five face points and the face model do not agree to the degree, so
        #: each is only ever compared with its own idea of "the screen".
        self.baseline = Baseline()
        self.eye_baseline = Baseline()
        self._closed: list[Run] = []
        self._latches = {name: _Latch(*waits) for name, waits in ACTION_WAITS.items()}
        self._reset_tracking()

    def _reset_tracking(self) -> None:
        self._gaze: Gaze | None = None
        self._gaze_since = 0.0
        self._candidate: Gaze | None = None
        self._candidate_since = 0.0
        self._last_t: float | None = None
        self._last_present: float | None = None
        self._focus_since: float | None = None
        self._off_screen_since: float | None = None
        self._phone_until = float("-inf")
        self._movement = 0.0
        self._prev_points: tuple[tuple[float, float], ...] | None = None
        self._recent_yaw: deque[float] = deque(maxlen=3)
        self._recent_eye_yaw: deque[float] = deque(maxlen=3)
        self._eye_turn = (0.0, 0.0)
        self._shut_since: float | None = None
        self._blinks: deque[float] = deque()
        self._mouth: deque[tuple[float, float]] = deque()
        for latch in self._latches.values():
            latch.on, latch.since, latch._edge, latch._last_seen = False, None, None, None

    # -- public -----------------------------------------------------------

    def recentre(self) -> None:
        """Forget the usual direction; the next few frames set it again."""
        self.baseline.reset()
        self.eye_baseline.reset()

    def stop(self, t: float) -> None:
        """The watching stopped (pause, camera gone, shutdown): close every run."""
        if self._gaze is not None:
            self._close(GAZE_TRACK, self._gaze.value, self._gaze_since, t)
        for name, latch in self._latches.items():
            if latch.on and latch.since is not None:
                self._close(ACTION_TRACK, name, latch.since, t)
        self._reset_tracking()

    def drain(self) -> list[Run]:
        """Runs that have ended since the last call."""
        done, self._closed = self._closed, []
        return done

    def forget(self, start: float, end: float, t: float) -> None:
        """The user deleted [start, end). Nothing that began inside it may be
        written later: what is in progress restarts at the later of `end`/now."""
        self._closed = [r for r in self._closed if r.end <= start or r.start >= end]
        resume = min(max(end, start), t)
        if self._gaze is not None and start <= self._gaze_since < end:
            self._gaze_since = resume
        for latch in self._latches.values():
            if latch.on and latch.since is not None and start <= latch.since < end:
                latch.since = resume
        if self._focus_since is not None and start <= self._focus_since < end:
            self._focus_since = resume

    def update(
        self,
        t: float,
        body: Body | None,
        *,
        posture: str | None = None,
        held: Sequence[str] = (),
        at_face: Sequence[str] = (),
        points: Sequence[tuple[float, float]] = (),
        face: FaceReading | None = None,
        gestures: Sequence[str] = (),
    ) -> Moment:
        """`body` is None when nobody is in view. `held` and `at_face` are the
        names of objects in a hand / at the face (see livefeed). `points` are a
        few body points in shoulder-width units, for the movement level.
        `face` is the face model's reading of the same person when there is
        one, and `gestures` the names of hand gestures in view."""
        dt = 0.0 if self._last_t is None else max(0.0, min(t - self._last_t, 1.0))
        self._last_t = t

        yaw = pitch = None
        if body is None:
            seen = self._last_present is not None and t - self._last_present < ABSENT_AFTER_S
            raw = self._gaze if seen and self._gaze is not None else Gaze.ABSENT
            if not seen:
                self._prev_points = None
        else:
            self._last_present = t
            raw, yaw, pitch = self._read_gaze(body, dt, t, face)
            if body.shoulder_width and raw is Gaze.SCREEN:
                self.baseline.learn_width(body.shoulder_width, dt)

        self._settle_gaze(t, raw)
        self._track_movement(points if body is not None else (), dt)

        present = body is not None
        face = face if present else None
        mouth_moving, yawning = self._read_face(t, face)
        seen_actions = {
            PHONE: present and "phone" in held,
            DRINKING: present and any(n in ("cup", "bottle") for n in at_face),
            HAND_AT_FACE: present and body.hand_at_face and "phone" not in held,
            ARMS_UP: present and body.hands_raised >= 2,
            STANDING: present and posture == "standing",
            LEANING_IN: bool(
                present
                and body.shoulder_width
                and self.baseline.width
                and body.shoulder_width / self.baseline.width >= LEAN_IN_RATIO
            ),
            # Lids drop when the eyes do: looking down is not eyes closed.
            EYES_CLOSED: (
                face is not None
                and face.eyes_closed >= EYE_SHUT
                and self._gaze is not Gaze.DOWN
            ),
            TALKING: mouth_moving and not yawning,
            YAWNING: yawning,
            **{name: present and name in gestures for name in GESTURE_LABELS},
        }
        for name, latch in self._latches.items():
            was_since = latch.since
            change = latch.feed(t, bool(seen_actions[name]))
            if change is not None and not change[0] and was_since is not None:
                self._close(ACTION_TRACK, name, was_since, max(change[1], was_since))

        self._track_focus(t)
        return Moment(
            gaze=self._gaze or Gaze.ABSENT,
            gaze_since=self._gaze_since,
            actions=tuple(n for n, latch in self._latches.items() if latch.on),
            yaw=yaw,
            pitch=pitch,
            calibrated=(self.eye_baseline if face is not None else self.baseline).ready,
            focus_since=self._focus_since,
            movement=self._movement,
            action_since=tuple(
                latch.since or t for latch in self._latches.values() if latch.on
            ),
            eyes=face is not None,
            blinks=len(self._blinks) if face is not None else None,
        )

    # -- internals --------------------------------------------------------

    def _close(self, track: str, kind: str, start: float, end: float) -> None:
        if end > start:
            self._closed.append(Run(track, kind, start, end))

    def _read_face(self, t: float, face: FaceReading | None) -> tuple[bool, bool]:
        """Count blinks and watch the mouth. Returns (mouth moving, yawning)."""
        while self._blinks and self._blinks[0] < t - BLINK_WINDOW_S:
            self._blinks.popleft()
        if face is None:
            self._shut_since = None
            self._mouth.clear()
            return False, False
        if face.eyes_closed >= EYE_SHUT:
            if self._shut_since is None:
                self._shut_since = t
        elif self._shut_since is not None:
            if t - self._shut_since <= BLINK_MAX_S:
                self._blinks.append(t)
            self._shut_since = None
        self._mouth.append((t, face.mouth_open))
        while self._mouth[0][0] < t - MOUTH_WINDOW_S:
            self._mouth.popleft()
        opening = [v for _, v in self._mouth]
        moving = len(opening) >= 4 and max(opening) - min(opening) >= MOUTH_MOVING
        return moving, face.mouth_open >= MOUTH_YAWN

    def _read_gaze(
        self, body: Body, dt: float, t: float, face: FaceReading | None = None
    ) -> tuple[Gaze, float | None, float | None]:
        head = body.head
        if face is not None:
            # Keep the five-point instrument's own "usual direction" warm, so
            # it is ready the moment the face model loses the face.
            if head is not None and head.view == "front":
                self._direction(
                    self.baseline, self._recent_yaw, head.yaw, head.pitch, dt, t
                )
            if face.eyes_closed < EYE_SHUT:
                self._eye_turn = (face.eye_yaw, face.eye_pitch)
            # Shut eyes point nowhere: carry the last direction through a blink.
            eye_yaw, eye_pitch = self._eye_turn
            return self._direction(
                self.eye_baseline,
                self._recent_eye_yaw,
                face.yaw + eye_yaw,
                face.pitch + eye_pitch,
                dt,
                t,
            )
        if head is None:
            return Gaze.UNSEEN, None, None
        if head.view != "front":
            return Gaze.TURNED, None, None
        return self._direction(self.baseline, self._recent_yaw, head.yaw, head.pitch, dt, t)

    def _direction(
        self,
        base: Baseline,
        recent: deque[float],
        yaw_now: float,
        pitch_now: float | None,
        dt: float,
        t: float,
    ) -> tuple[Gaze, float | None, float | None]:
        """Name the direction one instrument reads, against its own baseline."""
        base.note(t, yaw_now, pitch_now)
        # A median of the last three turns: one wild frame cannot start a look.
        recent.append(yaw_now)
        steady_yaw = median(recent)
        if not base.ready:
            base.learn(yaw_now, pitch_now, dt)
            if not base.ready:
                # Still finding the usual direction. Call it the screen: someone
                # who has just sat down in front of a camera is facing it.
                return Gaze.SCREEN, None, None
        yaw = steady_yaw - base.yaw
        pitch = (
            pitch_now - base.pitch
            if pitch_now is not None and base.pitch is not None
            else None
        )
        current = self._gaze
        if abs(yaw) >= TURNED_YAW:
            return Gaze.TURNED, yaw, pitch

        def beyond(value: float | None, enter: float, leave: float, held: bool) -> bool:
            if value is None:
                return False
            return value >= (leave if held else enter)

        # Whichever axis is further out (as a share of its own limit) names the look.
        yaw_share = abs(yaw) / YAW_ENTER
        pitch_share = abs(pitch) / PITCH_ENTER if pitch is not None else 0.0
        if yaw_share >= pitch_share:
            if beyond(yaw, YAW_ENTER, YAW_EXIT, current is Gaze.LEFT):
                return Gaze.LEFT, yaw, pitch
            if beyond(-yaw, YAW_ENTER, YAW_EXIT, current is Gaze.RIGHT):
                return Gaze.RIGHT, yaw, pitch
        if beyond(pitch, PITCH_ENTER, PITCH_EXIT, current is Gaze.DOWN):
            return Gaze.DOWN, yaw, pitch
        if pitch is not None and beyond(-pitch, PITCH_ENTER, PITCH_EXIT, current is Gaze.UP):
            return Gaze.UP, yaw, pitch
        if beyond(yaw, YAW_ENTER, YAW_EXIT, current is Gaze.LEFT):
            return Gaze.LEFT, yaw, pitch
        if beyond(-yaw, YAW_ENTER, YAW_EXIT, current is Gaze.RIGHT):
            return Gaze.RIGHT, yaw, pitch

        base.learn(yaw_now, pitch_now, dt)
        return Gaze.SCREEN, yaw, pitch

    def _settle_gaze(self, t: float, raw: Gaze) -> None:
        if self._gaze is None:
            self._gaze, self._gaze_since = raw, t
            self._candidate = None
            return
        if raw is self._gaze:
            self._candidate = None
            return
        if self._candidate is not raw:
            self._candidate, self._candidate_since = raw, t
        # "Not in view" has already waited ABSENT_AFTER_S; do not wait twice.
        wait = 0.0 if raw is Gaze.ABSENT else GAZE_SETTLE_S
        if t - self._candidate_since >= wait:
            began = self._candidate_since
            if raw is Gaze.ABSENT and self._last_present is not None:
                began = max(self._gaze_since, self._last_present)
            self._close(GAZE_TRACK, self._gaze.value, self._gaze_since, began)
            self._gaze, self._gaze_since = raw, began
            self._candidate = None

    def _track_focus(self, t: float) -> None:
        phone = self._latches[PHONE].on
        if phone:
            self._phone_until = t
        if self._gaze is Gaze.SCREEN and not phone:
            self._off_screen_since = None
            if self._focus_since is None:
                # Focus began when they faced the screen -- or when the phone
                # went down, if that was later.
                self._focus_since = max(self._gaze_since, self._phone_until)
            return
        if self._focus_since is None:
            return
        if self._off_screen_since is None:
            self._off_screen_since = self._gaze_since
        gone = self._gaze in (Gaze.ABSENT, Gaze.TURNED)
        if phone or gone or t - self._off_screen_since >= GLANCE_S:
            self._focus_since = None

    def _track_movement(self, points: Sequence[tuple[float, float]], dt: float) -> None:
        pts = tuple(points)
        speed = 0.0
        if pts and self._prev_points and len(pts) == len(self._prev_points) and dt > 0:
            moved = [
                ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
                for (ax, ay), (bx, by) in zip(pts, self._prev_points, strict=True)
            ]
            speed = (sum(moved) / len(moved)) / dt  # shoulder widths per second
        self._prev_points = pts or None
        level = min(1.0, speed / 1.5)
        # Rises at once, falls gently: a gauge that is readable, not a twitch.
        rate = 1.0 if level > self._movement else min(1.0, dt / 0.6)
        self._movement += rate * (level - self._movement)


# ---------------------------------------------------------------------------
# Reading the runs back
# ---------------------------------------------------------------------------


#: Runs further apart than this have a hole between them: nothing was being
#: watched there, so nothing is assumed about it.
RECORD_GAP_S = 2.0


@dataclass(frozen=True)
class FocusStats:
    watched_s: float  # time someone was in view
    focused_s: float  # facing the screen, glances forgiven, no phone
    longest_focus_s: float
    look_aways: int  # looks away long enough to break focus
    phone_pickups: int
    phone_s: float

    @property
    def focus_share(self) -> float:
        return self.focused_s / self.watched_s if self.watched_s > 0 else 0.0


def focus_stats(runs: Sequence[Run], start: float, end: float) -> FocusStats:
    """Add up a span of stored runs. Runs that overlap the edges are clipped.

    The same rules as the live view: a stretch of focus is time facing the
    screen, carried across looks away shorter than GLANCE_S, and ended by a
    longer look, by turning right round, by leaving, or by a phone.
    """
    gaze: list[tuple[float, float, str]] = []
    phones: list[tuple[float, float]] = []
    for r in runs:
        a, b = max(r.start, start), min(r.end, end)
        if b <= a:
            continue
        if r.track == GAZE_TRACK:
            gaze.append((a, b, r.kind))
        elif r.track == ACTION_TRACK and r.kind == PHONE:
            phones.append((a, b))
    gaze.sort()
    phones.sort()

    watched = sum(b - a for a, b, kind in gaze if kind != Gaze.ABSENT.value)

    stretches: list[list[float]] = []
    look_aways = 0
    # The gap since the screen was last faced: how long the person spent
    # looking elsewhere in it, and whether it held something that ends focus
    # outright.
    gap_looking = 0.0
    gap_hard = True  # nothing before the first screen run to carry over
    counted = False
    watched_until: float | None = None
    for a, b, kind in gaze:
        # While someone is watched the runs follow one another without a break.
        # A hole in them is time nothing was watched at all -- paused, camera
        # off, DeskWatch not running -- and focus is never carried across that.
        if watched_until is not None and a - watched_until > RECORD_GAP_S:
            gap_hard = True
        watched_until = b if watched_until is None else max(watched_until, b)
        if kind == Gaze.SCREEN.value:
            if stretches and not gap_hard and gap_looking < GLANCE_S:
                stretches[-1][1] = b
            else:
                stretches.append([a, b])
            gap_looking, gap_hard, counted = 0.0, False, False
            continue
        if kind == Gaze.ABSENT.value:
            gap_hard = True
            continue
        gap_looking += b - a
        if kind == Gaze.TURNED.value:
            gap_hard = True
        if stretches and not counted and (gap_looking >= GLANCE_S or kind == Gaze.TURNED.value):
            look_aways += 1
            counted = True

    focused = 0.0
    longest = 0.0
    for a, b in stretches:
        cursor = a
        for pa, pb in phones:
            if pb <= cursor or pa >= b:
                continue
            piece = max(0.0, pa - cursor)
            focused += piece
            longest = max(longest, piece)
            cursor = max(cursor, pb)
        piece = max(0.0, b - cursor)
        focused += piece
        longest = max(longest, piece)

    return FocusStats(
        watched_s=watched,
        focused_s=focused,
        longest_focus_s=longest,
        look_aways=look_aways,
        phone_pickups=len(phones),
        phone_s=sum(b - a for a, b in phones),
    )

"""What one frame says about a body: where the head points, what the hands do.

Pure geometry on the 17 pose keypoints -- no model, no frame, no clock -- so it
can be tested exhaustively on made-up skeletons, like posture.py.

Everything here is *instant*: one frame in, one set of numbers out. Deciding
what those numbers mean over time ("looked left for three seconds") is
attention.py's job.

Directions are always the person's own: "left" is their left hand's side, the
way they would say it themselves. A camera facing someone sees that side on the
right of its picture.

NOT MEASURED AGAINST GROUND TRUTH. The head angles come from five face points
and a textbook head shape; they are good for "turned left / right / down /
away", and attention.py only ever compares them with the person's own usual
direction. They are not a substitute for an eye tracker.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .posture import (
    L_ELBOW,
    L_SHOULDER,
    L_WRIST,
    NOSE,
    R_ELBOW,
    R_SHOULDER,
    R_WRIST,
    Keypoint,
)

L_EYE, R_EYE = 1, 2
L_EAR, R_EAR = 3, 4

#: Face points are small and close together, so a guess that is only "probably
#: there" moves the angles a lot. Stricter than posture's 0.3.
MIN_FACE_SCORE = 0.35

# -- the head shape the angles assume (ratios of the distance between the eyes) --
#: How far the nose tip sits in front of the eyes. Turning the head slides the
#: nose sideways between the eyes by this much times the sine of the turn.
NOSE_DEPTH = 0.48
#: How far the eyes sit in front of the ears. Nodding moves the eyes up or down
#: against the ears by this much times the sine of the nod.
EYE_TO_EAR_DEPTH = 1.5
#: The ears sit a little below the eye line on a level head.
EAR_DROP = 0.25
#: With no ear in view, the nose tip hangs this far below the eye line.
NOSE_DROP = 0.60

#: A face seen from the side: one eye hidden behind the nose.
PROFILE_YAW = 75.0

#: A wrist this close to the nose (in shoulder widths) is a hand at the face:
#: chin on hand, a phone at the ear, something being eaten or drunk.
HAND_AT_FACE = 0.75
#: A wrist this far above the shoulder line (in shoulder widths) is raised.
HAND_RAISED = 0.15


def _iso(kp: Keypoint, aspect: float) -> tuple[float, float]:
    """Keypoints are 0-1 across and 0-1 down, which stretches a wide picture.
    Angles need square units: one unit is the picture's height."""
    return kp.x * aspect, kp.y


def _seen(kps: Sequence[Keypoint], i: int, floor: float) -> Keypoint | None:
    if i >= len(kps):
        return None
    kp = kps[i]
    return kp if kp.score >= floor else None


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


@dataclass(frozen=True)
class Head:
    #: Degrees. Positive = turned towards the person's own left.
    yaw: float
    #: Degrees. Positive = chin down. None when there is nothing to measure it on.
    pitch: float | None
    #: Degrees. Positive = tilted towards the person's own left shoulder.
    roll: float
    #: "front" (both eyes), "profile" (one eye) or "back" (no face at all).
    view: str
    confidence: float


def head_pose(kps: Sequence[Keypoint], aspect: float = 16 / 9) -> Head | None:
    """Head direction from nose, eyes and ears. None when no head is in view."""
    nose = _seen(kps, NOSE, MIN_FACE_SCORE)
    l_eye = _seen(kps, L_EYE, MIN_FACE_SCORE)
    r_eye = _seen(kps, R_EYE, MIN_FACE_SCORE)
    l_ear = _seen(kps, L_EAR, MIN_FACE_SCORE)
    r_ear = _seen(kps, R_EAR, MIN_FACE_SCORE)

    if l_eye is not None and r_eye is not None and nose is not None:
        lx, ly = _iso(l_eye, aspect)
        rx, ry = _iso(r_eye, aspect)
        nx, ny = _iso(nose, aspect)
        ex, ey = lx - rx, ly - ry
        eye_dist = math.hypot(ex, ey)
        if eye_dist < 1e-5:
            return None
        ex, ey = ex / eye_dist, ey / eye_dist
        # "Down the face": the eye line turned a quarter turn. With the eyes
        # level this is straight down the picture; it follows a tilted head.
        dx, dy = -ey, ex
        mx, my = (lx + rx) / 2, (ly + ry) / 2
        across = ((nx - mx) * ex + (ny - my) * ey) / eye_dist
        down = ((nx - mx) * dx + (ny - my) * dy) / eye_dist

        yaw = math.degrees(math.atan(across / NOSE_DEPTH))
        roll = math.degrees(math.atan2(ey, ex))
        # A turned head shows its eyes closer together, which would make every
        # up-and-down ratio below look bigger than it is. Undo that.
        turn = math.cos(math.radians(yaw))

        ears = [e for e in (l_ear, r_ear) if e is not None]
        if ears:
            ax = sum(_iso(e, aspect)[0] for e in ears) / len(ears)
            ay = sum(_iso(e, aspect)[1] for e in ears) / len(ears)
            eyes_below_ears = ((mx - ax) * dx + (my - ay) * dy) / eye_dist * turn
            pitch = math.degrees(
                math.asin(_clamp((eyes_below_ears + EAR_DROP) / EYE_TO_EAR_DEPTH, -1, 1))
            )
        else:
            pitch = _clamp((down * turn - NOSE_DROP) * 80.0, -35.0, 35.0)

        confidence = min(nose.score, l_eye.score, r_eye.score)
        return Head(yaw, pitch, roll, "front", confidence)

    if nose is not None and (l_eye is not None) != (r_eye is not None):
        # One eye only: the other is behind the nose. Whichever side of the
        # face the camera can still see, the head is turned the other way.
        seen = l_eye if l_eye is not None else r_eye
        yaw = -PROFILE_YAW if l_eye is not None else PROFILE_YAW
        return Head(yaw, None, 0.0, "profile", min(nose.score, seen.score))

    shoulders = (
        _seen(kps, L_SHOULDER, MIN_FACE_SCORE) is not None
        and _seen(kps, R_SHOULDER, MIN_FACE_SCORE) is not None
    )
    if nose is None and l_eye is None and r_eye is None and (
        l_ear is not None or r_ear is not None or shoulders
    ):
        # A head with no face on it is the back of a head.
        return Head(180.0, None, 0.0, "back", 0.5)
    return None


@dataclass(frozen=True)
class Hand:
    side: str  # "left" | "right", the person's own
    x: float
    y: float
    at_face: bool
    raised: bool


@dataclass(frozen=True)
class Body:
    """The numbers one frame gives about the person being followed."""

    head: Head | None
    hands: tuple[Hand, ...]
    #: Distance between the shoulders, in picture heights. Bigger = closer.
    shoulder_width: float | None
    #: Degrees the shoulder line is off level. Positive = the left shoulder is lower.
    shoulder_tilt: float | None
    #: Nose-to-shoulder-line distance in shoulder widths. Drops when you slump.
    neck: float | None

    @property
    def hand_at_face(self) -> bool:
        return any(h.at_face for h in self.hands)

    @property
    def hands_raised(self) -> int:
        return sum(1 for h in self.hands if h.raised)


def read_body(kps: Sequence[Keypoint], aspect: float = 16 / 9) -> Body:
    head = head_pose(kps, aspect)

    l_sh = _seen(kps, L_SHOULDER, 0.3)
    r_sh = _seen(kps, R_SHOULDER, 0.3)
    nose = _seen(kps, NOSE, MIN_FACE_SCORE)

    width = tilt = neck = None
    shoulder_y = None
    if l_sh is not None and r_sh is not None:
        lx, ly = _iso(l_sh, aspect)
        rx, ry = _iso(r_sh, aspect)
        width = math.hypot(lx - rx, ly - ry)
        if width > 1e-5:
            tilt = math.degrees(math.atan2(ly - ry, lx - rx))
            shoulder_y = (ly + ry) / 2
            if nose is not None:
                neck = (shoulder_y - nose.y) / width
        else:
            width = None

    hands: list[Hand] = []
    if width:
        for side, wrist_i, elbow_i in (
            ("left", L_WRIST, L_ELBOW),
            ("right", R_WRIST, R_ELBOW),
        ):
            wrist = _seen(kps, wrist_i, 0.3)
            if wrist is None:
                continue
            wx, wy = _iso(wrist, aspect)
            at_face = False
            if nose is not None:
                nx, ny = _iso(nose, aspect)
                at_face = math.hypot(wx - nx, wy - ny) <= HAND_AT_FACE * width
            # Raised means the wrist is up *and* so is the elbow's forearm: a
            # wrist resting high on a desk close to the camera is not a raised hand.
            elbow = _seen(kps, elbow_i, 0.3)
            above = shoulder_y is not None and (shoulder_y - wy) >= HAND_RAISED * width
            forearm_up = elbow is None or wy < elbow.y
            hands.append(Hand(side, wrist.x, wrist.y, at_face, above and forearm_up))

    return Body(head, tuple(hands), width, tilt, neck)


# ---------------------------------------------------------------------------
# Smoothing
# ---------------------------------------------------------------------------


class OneEuro:
    """The One Euro filter (Casiez, Roussel and Vogel, 2012).

    Keypoints shiver by a pixel or two on a body that is perfectly still, and a
    plain average that hides the shiver also makes a fast movement lag behind.
    This filter smooths hard when the value is barely moving and lets go as it
    speeds up: steady when you are still, prompt when you turn.
    """

    __slots__ = ("min_cutoff", "beta", "d_cutoff", "_x", "_dx", "_t")

    def __init__(self, min_cutoff: float = 1.5, beta: float = 0.05, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x: float | None = None
        self._dx = 0.0
        self._t: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self._x = None
        self._dx = 0.0
        self._t = None

    def __call__(self, x: float, t: float) -> float:
        if self._x is None or self._t is None or t <= self._t:
            self._x, self._t, self._dx = x, t, 0.0
            return x
        dt = t - self._t
        if dt > 1.0:
            # A gap this long is a new sighting, not the next sample.
            self._x, self._t, self._dx = x, t, 0.0
            return x
        dx = (x - self._x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self._dx += a_d * (dx - self._dx)
        cutoff = self.min_cutoff + self.beta * abs(self._dx)
        a = self._alpha(cutoff, dt)
        self._x += a * (x - self._x)
        self._t = t
        return self._x


class KeypointSmoother:
    """One Euro on every keypoint of the person being followed."""

    def __init__(self, min_cutoff: float = 1.7, beta: float = 9.0) -> None:
        # Coordinates are 0-1, so speeds are small numbers: beta is large here
        # for the same reason it is small on a filter fed degrees or pixels.
        self._min_cutoff = min_cutoff
        self._beta = beta
        self._filters: list[tuple[OneEuro, OneEuro]] = []

    def reset(self) -> None:
        self._filters = []

    def __call__(self, kps: Sequence[Keypoint], t: float) -> tuple[Keypoint, ...]:
        if len(self._filters) != len(kps):
            self._filters = [
                (OneEuro(self._min_cutoff, self._beta), OneEuro(self._min_cutoff, self._beta))
                for _ in kps
            ]
        out = []
        for kp, (fx, fy) in zip(kps, self._filters, strict=True):
            if kp.score < 0.2:
                # Not seen: do not drag the filter towards a made-up position.
                fx.reset()
                fy.reset()
                out.append(kp)
            else:
                out.append(Keypoint(fx(kp.x, t), fy(kp.y, t), kp.score))
        return tuple(out)

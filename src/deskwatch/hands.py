"""Hands: where each finger is, and a handful of signs read from them.

The pose model knows where a wrist is and nothing about the hand beyond it.
Google's hand-landmark model (the one inside `gesture_recognizer.task`) adds 21
points a hand. From those points a few signs are read with plain rules about
which fingers are straight and which are curled: thumbs up, thumbs down, an
open palm, a pointing finger, a peace sign, a rock sign.

The hand points go to the Live page so it can draw the hand, the same way the
body's keypoints do: numbers, over the loopback connection, kept nowhere. A
sign that is held becomes a stored moment ("thumbs up, 16:42:07, 2 s").

The model is run with OpenVINO, not with Google's MediaPipe library; face.py
says why. Optional, like the face model: no OpenVINO or no model file means no
hands, and everything else carries on.

NOT TUNED ON RECORDED FOOTAGE. The rules are deliberately strict: a hand has to
be held up, with every finger clearly straight or clearly curled, before a sign
is named. A hand resting on a mouse or a keyboard should be nothing at all.
"""

from __future__ import annotations

import io
import logging
import math
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .face import Region, settle
from .posture import (
    L_ELBOW,
    L_SHOULDER,
    L_WRIST,
    R_ELBOW,
    R_SHOULDER,
    R_WRIST,
    Keypoint,
)

log = logging.getLogger(__name__)

HAND_MODEL = "gesture_recognizer.task"
# The download is a bundle of bundles; the one model used sits two levels in.
INNER_BUNDLE = "hand_landmarker.task"
POINTS_MODEL = "hand_landmarks_detector.tflite"
#: The model looks at a square this many pixels a side.
INPUT_PX = 224
POINT_COUNT = 21

#: The signs that are named. A closed fist is left out on purpose: a hand
#: resting on a mouse is one, all day.
GESTURES = ("thumbs_up", "thumbs_down", "open_palm", "pointing_up", "peace_sign", "rock_sign")

# -- the 21 points ---------------------------------------------------------------
WRIST = 0
THUMB = (1, 2, 3, 4)
INDEX = (5, 6, 7, 8)
MIDDLE = (9, 10, 11, 12)
RING = (13, 14, 15, 16)
PINKY = (17, 18, 19, 20)
FINGERS = (INDEX, MIDDLE, RING, PINKY)
#: The palm and the first joint of each finger: the part of a hand that keeps
#: its shape whatever the fingers do. The next cut-out is placed around it.
PALM_POINTS = (0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18)

# -- reading a sign --------------------------------------------------------------
#: A finger bent less than this (degrees, knuckle to tip) is straight; bent
#: more than CURLED it is curled. In between it is neither, and no sign that
#: depends on it is named.
STRAIGHT_BELOW = 40.0
CURLED_ABOVE = 80.0
#: A thumb counts as stuck out when its tip is this far from the base of the
#: index finger, in palm lengths; tucked in when nearer than THUMB_IN.
THUMB_OUT = 0.75
THUMB_IN = 0.55
#: "Up" and "down" are within this many degrees of straight up or down.
UPRIGHT_WITHIN = 50.0

# -- finding the hand ------------------------------------------------------------
#: The model's own "this is a hand" score has to reach this.
MIN_PRESENCE = 0.6
#: Wrists and elbows this sure are used.
MIN_POINT_SCORE = 0.3
#: A hand is about this long, in shoulder widths (as the pose model sees them).
HAND_PER_SHOULDERS = 0.5
#: The first guess: a square this many hand lengths a side, its middle this
#: many hand lengths beyond the wrist, along the forearm.
GUESS_SIZE = 2.2
GUESS_REACH = 0.6
#: After that the square is this many times the palm, nudged towards the
#: fingers by this share of the palm.
FOLLOW_SIZE = 2.0
FOLLOW_NUDGE = 0.1
#: Too small a square (pixels) has no hand worth reading in it.
MIN_REGION_PX = 40
#: A hand that has wandered this many of its own sizes from its wrist is not
#: that wrist's hand any more.
MAX_FROM_WRIST = 1.2
#: Two readings whose middles are this close (shares of their size) are the
#: same hand, found from both wrists.
SAME_HAND = 0.35


@dataclass(frozen=True)
class SeenHand:
    #: "left" or "right", the person's own.
    side: str | None
    #: 21 points as fractions of the frame, wrist first.
    points: tuple[tuple[float, float], ...]
    #: One of GESTURES, or None.
    gesture: str | None
    #: How sure the model is that this is a hand at all, 0 to 1.
    score: float


def _angle(a, b) -> float:
    """Degrees between two directions."""
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, float(a @ b) / (na * nb)))))


def finger_bend(points, finger: tuple[int, int, int, int]) -> float:
    """How far a finger is bent, in degrees: 0 for one held straight, towards
    180 for one curled into the palm. `points` are the hand's points in space."""
    base, first, second, tip = (np.asarray(points[i], dtype=np.float64) for i in finger)
    return _angle(first - base, tip - second)


def finger_state(points, finger: tuple[int, int, int, int]) -> str | None:
    """"straight", "curled", or None when it is neither clearly."""
    bend = finger_bend(points, finger)
    if bend < STRAIGHT_BELOW:
        return "straight"
    if bend > CURLED_ABOVE:
        return "curled"
    return None


def thumb_state(points) -> str | None:
    """"out" for a thumb held away from the hand, "in" for one tucked against
    it, None when it is neither clearly."""
    p = np.asarray(points, dtype=np.float64)
    palm = float(np.linalg.norm(p[MIDDLE[0]] - p[WRIST]))
    if palm < 1e-9:
        return None
    reach = float(np.linalg.norm(p[THUMB[3]] - p[INDEX[0]])) / palm
    straight = _angle(p[THUMB[2]] - p[THUMB[1]], p[THUMB[3]] - p[THUMB[2]]) < STRAIGHT_BELOW
    if reach >= THUMB_OUT and straight:
        return "out"
    if reach <= THUMB_IN:
        return "in"
    return None


def _pointing(flat, start: int, end: int) -> str | None:
    """"up" or "down" for a line in the picture, None for one lying sideways.
    `flat` are points in the picture, y growing downwards."""
    dx = float(flat[end][0] - flat[start][0])
    dy = float(flat[end][1] - flat[start][1])
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return None
    lean = math.degrees(math.acos(max(-1.0, min(1.0, -dy / length))))  # 0 = straight up
    if lean <= UPRIGHT_WITHIN:
        return "up"
    if lean >= 180.0 - UPRIGHT_WITHIN:
        return "down"
    return None


def read_gesture(points, flat) -> str | None:
    """The sign a hand is making, or None.

    `points` are the hand's 21 points in space (any unit, the hand's own
    shape); `flat` are the same points as they lie in the picture (any unit,
    square, y growing downwards). The shape says which fingers are straight;
    the picture says which way they point.
    """
    if len(points) < POINT_COUNT or len(flat) < POINT_COUNT:
        return None
    index, middle, ring, pinky = (finger_state(points, f) for f in FINGERS)
    thumb = thumb_state(points)
    four = (index, middle, ring, pinky)

    if all(f == "curled" for f in four) and thumb == "out":
        way = _pointing(flat, THUMB[1], THUMB[3])
        if way == "up":
            return "thumbs_up"
        if way == "down":
            return "thumbs_down"
        return None

    # The other signs are all made with the hand held up.
    def up(finger) -> bool:
        return _pointing(flat, finger[0], finger[3]) == "up"

    if all(f == "straight" for f in four):
        if thumb != "in" and up(MIDDLE):
            return "open_palm"
        return None
    if index == "straight" and middle == "straight" and ring == "curled" and pinky == "curled":
        return "peace_sign" if up(INDEX) and up(MIDDLE) else None
    if index == "straight" and pinky == "straight" and middle == "curled" and ring == "curled":
        return "rock_sign" if up(INDEX) and up(PINKY) else None
    if index == "straight" and middle == "curled" and ring == "curled" and pinky == "curled":
        return "pointing_up" if up(INDEX) and thumb != "out" else None
    return None


def guess_region(kps: Sequence[Keypoint], side: str, frame_w: int, frame_h: int) -> Region | None:
    """Roughly where a hand is, from the pose model's wrist: a little beyond
    the wrist, along the forearm. Only the first look at a hand uses this."""
    wrist_i, elbow_i = (L_WRIST, L_ELBOW) if side == "left" else (R_WRIST, R_ELBOW)

    def seen(i: int) -> tuple[float, float] | None:
        if i >= len(kps) or kps[i].score < MIN_POINT_SCORE:
            return None
        return kps[i].x * frame_w, kps[i].y * frame_h

    wrist, elbow = seen(wrist_i), seen(elbow_i)
    l_sh, r_sh = seen(L_SHOULDER), seen(R_SHOULDER)
    if wrist is None:
        return None
    forearm = math.hypot(wrist[0] - elbow[0], wrist[1] - elbow[1]) if elbow else 0.0
    if l_sh and r_sh:
        hand = HAND_PER_SHOULDERS * math.hypot(l_sh[0] - r_sh[0], l_sh[1] - r_sh[1])
    else:
        hand = 0.7 * forearm  # a hand is about seven tenths of a forearm
    if forearm > 1e-6:
        dx, dy = (wrist[0] - elbow[0]) / forearm, (wrist[1] - elbow[1]) / forearm
    else:
        dx, dy = 0.0, -1.0  # no elbow to go by: a hand held up
    size = GUESS_SIZE * hand
    if size < MIN_REGION_PX:
        return None
    # Turned so the fingers point up the model's picture.
    return Region(
        wrist[0] + dx * GUESS_REACH * hand,
        wrist[1] + dy * GUESS_REACH * hand,
        size,
        math.atan2(dx, -dy),
    )


def region_from_hand(points) -> Region | None:
    """Where to look for this hand next: around its palm, turned so the
    fingers point up. `points` are the hand's points on the frame, in pixels."""
    p = np.asarray(points, dtype=np.float64)[:, :2]
    knuckles = ((p[INDEX[0]] + p[RING[0]]) / 2 + p[MIDDLE[0]]) / 2
    along = knuckles - p[WRIST]
    length = float(np.linalg.norm(along))
    if length < 1e-6:
        return None
    along /= length  # from the wrist towards the fingers
    across = np.array([-along[1], along[0]])  # the model picture's own "right"
    palm = p[list(PALM_POINTS)]
    a, b = palm @ across, palm @ along
    wide, tall = float(a.max() - a.min()), float(b.max() - b.min())
    centre = across * (a.max() + a.min()) / 2 + along * ((b.max() + b.min()) / 2 + FOLLOW_NUDGE * tall)
    size = FOLLOW_SIZE * max(wide, tall)
    if size < MIN_REGION_PX:
        return None
    return Region(float(centre[0]), float(centre[1]), size, math.atan2(along[0], -along[1]))


class HandReader:
    """Loads the hand model and reads the hands of one person a frame."""

    def __init__(self, model_path: Path, cache_dir: Path | None = None, threads: int = 2) -> None:
        self.model_path = Path(model_path)
        self.cache_dir = cache_dir
        self.threads = threads
        self._model = None
        self._outputs: dict[str, int] = {}
        self._regions: dict[str, Region | None] = {"left": None, "right": None}
        self._failed = False

    @property
    def ready(self) -> bool:
        return self._model is not None

    def load(self) -> bool:
        if self._model is not None:
            return True
        if self._failed or not self.model_path.is_file():
            return False
        try:
            self._model = self._compile()
        except Exception:
            self._failed = True
            self._model = None
            log.warning("the hand model could not be loaded; carrying on without it", exc_info=True)
            return False
        log.info("loaded hand model %s (OpenVINO on the processor)", self.model_path.name)
        return True

    def _compile(self):
        import openvino as ov
        from openvino.preprocess import ColorFormat, PrePostProcessor

        if self.cache_dir is None:
            raise RuntimeError("no folder to unpack the hand model into")
        folder = self.cache_dir / "hand"
        folder.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(self.model_path) as bundle:
            with zipfile.ZipFile(io.BytesIO(bundle.read(INNER_BUNDLE))) as inner:
                data = inner.read(POINTS_MODEL)
        target = folder / POINTS_MODEL
        if not target.is_file() or target.stat().st_size != len(data):
            target.write_bytes(data)

        core = ov.Core()
        core.set_property({"CACHE_DIR": str(self.cache_dir)})
        model = core.read_model(str(target))
        model.reshape([1, INPUT_PX, INPUT_PX, 3])
        pre = PrePostProcessor(model)
        pre.input().tensor().set_element_type(ov.Type.u8).set_color_format(ColorFormat.BGR)
        pre.input().preprocess().convert_color(ColorFormat.RGB).convert_element_type(
            ov.Type.f32
        ).scale(255.0)
        # The processor, always: see face.py.
        compiled = core.compile_model(
            pre.build(),
            "CPU",
            {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": self.threads},
        )
        # Four things come out: the points in the picture, "is this a hand",
        # "which hand", and the points in space. Two pairs have the same shape,
        # so they are told apart by the names the model gives them.
        names = {out.get_any_name(): i for i, out in enumerate(compiled.outputs)}
        self._outputs = {
            "points": names["Identity"],
            "presence": names["Identity_1"],
            "space": names["Identity_3"],
        }
        request = compiled.create_infer_request()
        request.infer({0: np.zeros((1, INPUT_PX, INPUT_PX, 3), np.uint8)})
        return request

    def reset(self) -> None:
        self._regions = {"left": None, "right": None}

    def close(self) -> None:
        self._model = None
        self.reset()

    def read(
        self,
        frame,
        kps: Sequence[Keypoint],
        box: tuple[float, float, float, float] | None = None,
    ) -> tuple[SeenHand, ...]:
        """The hands of the person whose pose points are `kps`."""
        if self._model is None:
            return ()
        h, w = frame.shape[:2]
        found: list[tuple[SeenHand, Region]] = []
        try:
            for side in ("left", "right"):
                hand = self._read_side(frame, kps, side, w, h)
                if hand is not None:
                    found.append(hand)
        except Exception:
            log.warning("the hand model failed on a frame; switching it off", exc_info=True)
            self._failed = True
            self.close()
            return ()
        if len(found) == 2:
            (a, ra), (b, rb) = found
            if math.hypot(ra.cx - rb.cx, ra.cy - rb.cy) < SAME_HAND * max(ra.size, rb.size):
                # One hand, reached from both wrists: keep the surer reading.
                loser = "right" if a.score >= b.score else "left"
                self._regions[loser] = None
                found = [found[0] if a.score >= b.score else found[1]]
        return tuple(hand for hand, _ in found)

    def _read_side(self, frame, kps, side: str, w: int, h: int) -> tuple[SeenHand, Region] | None:
        guess = guess_region(kps, side, w, h)
        region = self._regions[side]
        wrist_i = L_WRIST if side == "left" else R_WRIST
        if region is not None and wrist_i < len(kps) and kps[wrist_i].score >= MIN_POINT_SCORE:
            # The hand being followed has to stay at this person's wrist.
            away = math.hypot(region.cx - kps[wrist_i].x * w, region.cy - kps[wrist_i].y * h)
            if away > MAX_FROM_WRIST * region.size:
                region = None
        region = region or guess
        if region is None:
            self._regions[side] = None
            return None
        got = self._look(frame, region)
        if got is None and region is not guess and guess is not None:
            region = guess  # lost it: start again from the wrist
            got = self._look(frame, region)
        if got is not None and region is guess:
            # The wrist only says roughly where a hand is. The hand has to be
            # found again where its own points say it is: on something that is
            # not really a hand the points do not hold together, and that
            # second look comes back empty.
            better = region_from_hand(got[0])
            if better is None:
                got = None
            elif settle(region, better) is not region:
                region, got = better, self._look(frame, better)
        if got is None:
            self._regions[side] = None
            return None
        on_frame, space, presence = got
        self._regions[side] = settle(region, region_from_hand(on_frame))
        points = tuple((round(float(x) / w, 4), round(float(y) / h, 4)) for x, y, _ in on_frame)
        return (
            SeenHand(
                side=side,
                points=points,
                gesture=read_gesture(space, on_frame[:, :2]),
                score=round(presence, 3),
            ),
            region,
        )

    def _look(self, frame, region: Region):
        """Run the model on one region. Returns the hand's points on the frame
        (pixels), the same points in space, and how sure the model is -- or
        None when it sees no hand there."""
        import cv2

        # A copy of that part of the frame, turned so the fingers point up. It
        # is this function's own and is gone when the function returns.
        picture = cv2.warpAffine(
            frame,
            region.to_frame(INPUT_PX),
            (INPUT_PX, INPUT_PX),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
        )
        self._model.infer({0: picture[None]})
        presence = float(self._model.get_output_tensor(self._outputs["presence"]).data.reshape(-1)[0])
        if presence < MIN_PRESENCE:
            return None
        points = self._model.get_output_tensor(self._outputs["points"]).data
        points = points.reshape(POINT_COUNT, 3).astype(np.float64)
        space = self._model.get_output_tensor(self._outputs["space"]).data
        space = space.reshape(POINT_COUNT, 3).astype(np.float64)
        m = region.to_frame(INPUT_PX)
        xy = points[:, :2] @ m[:, :2].T + m[:, 2]
        on_frame = np.hstack([xy, points[:, 2:3] * (region.size / INPUT_PX)])
        return on_frame, space, presence

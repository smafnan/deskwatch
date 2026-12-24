"""What a face says in one frame: where the eyes point, whether they are open.

The pose model gives five points on a face, which is enough for "turned left"
and not for "glanced at the other screen without moving the head". This module
adds Google's face-landmark model (the one inside `face_landmarker.task`): 478
points and a few dozen learnt measures, from which a handful of numbers are
kept --

  * the head's angles, measured on the whole face instead of five points;
  * where the eyes point inside the head, left-right and up-down;
  * how closed each eye is, and how open the mouth is.

Those numbers are all that leaves this module. **The face points themselves are
never stored and never sent anywhere**, not even to the Live page: they are
read, turned into the numbers above, and dropped with the frame. Nothing here
recognises who a face belongs to, and nothing reads an expression or a mood.

The models are run with OpenVINO. Google's own MediaPipe library, the usual way
to run them, is deliberately not used. When it was tried here (version 1.5.0 on
Windows) it opened a connection to a Google address while running; its program
file contains a usage-logging client, and no setting was found that turns it
off. Nothing in DeskWatch is allowed to reach outside the computer, so the
library is not installed and only the model files are used.

The face model is optional. Without OpenVINO or without the model file the
reader simply never loads, and head direction falls back to the five points.

Directions are the person's own, as everywhere in DeskWatch: "left" is their
left hand's side.

NOT MEASURED AGAINST GROUND TRUTH. The eye angles are a share of how far an eye
can turn, scaled to degrees with a textbook eyeball. Good for "eyes left / right
/ down"; not an eye tracker that says which word you are reading.
"""

from __future__ import annotations

import logging
import math
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .posture import NOSE, Keypoint
from .signals import L_EAR, L_EYE, R_EAR, R_EYE, OneEuro

log = logging.getLogger(__name__)

FACE_MODEL = "face_landmarker.task"

# -- which of the 478 points are used ------------------------------------------
# Named for where they sit in the PICTURE, because that is what the geometry
# below works in. The eye on the picture's left is the person's right eye.
EYE_A = (33, 133, 468)  # outer corner, inner corner, iris centre: picture-left eye
EYE_B = (362, 263, 473)  # inner corner, outer corner, iris centre: picture-right eye
POINTS_NEEDED = 474
POINT_COUNT = 478

#: The iris slides about this share of the eye's width for a full sideways
#: look (eyeball radius over the width of the opening).
EYE_REACH = 0.40
#: Degrees the eyes are taken to have turned when the model's own "looking
#: sideways / up / down" measure reads fully on.
EYE_FULL_TURN = 30.0
EYE_FULL_TILT = 25.0

# -- the two models inside face_landmarker.task ---------------------------------
LANDMARK_MODEL = "face_landmarks_detector.tflite"
MEASURE_MODEL = "face_blendshapes.tflite"
#: The landmark model looks at a square this many pixels a side.
INPUT_PX = 256
#: Which of the 478 points the measures model is shown (Google's own list).
MEASURE_POINTS = (
    0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39, 40, 46, 52, 53, 54, 55, 58, 61,
    63, 65, 66, 67, 70, 78, 80, 81, 82, 84, 87, 88, 91, 93, 95, 103, 105, 107, 109, 127,
    132, 133, 136, 144, 145, 146, 148, 149, 150, 152, 153, 154, 155, 157, 158, 159, 160,
    161, 162, 163, 168, 172, 173, 176, 178, 181, 185, 191, 195, 197, 234, 246, 249, 251,
    263, 267, 269, 270, 276, 282, 283, 284, 285, 288, 291, 293, 295, 296, 297, 300, 308,
    310, 311, 312, 314, 317, 318, 321, 323, 324, 332, 334, 336, 338, 356, 361, 362, 365,
    373, 374, 375, 377, 378, 379, 380, 381, 382, 384, 385, 386, 387, 388, 389, 390, 397,
    398, 400, 402, 405, 409, 415, 454, 466, 468, 469, 470, 471, 472, 473, 474, 475, 476,
    477,
)  # fmt: skip
#: The measures the model returns, in its order. Only a few are used.
MEASURE_NAMES = (
    "_neutral", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft",
    "browOuterUpRight", "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft",
    "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft",
    "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft",
    "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight",
    "jawForward", "jawLeft", "jawOpen", "jawRight", "mouthClose", "mouthDimpleLeft",
    "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight", "mouthFunnel", "mouthLeft",
    "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight",
    "mouthPucker", "mouthRight", "mouthRollLower", "mouthRollUpper", "mouthShrugLower",
    "mouthShrugUpper", "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft",
    "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft",
    "noseSneerRight",
)  # fmt: skip
#: The measures that are kept; the rest are never looked at.
MEASURES_USED = (
    "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight", "jawOpen",
)  # fmt: skip

# -- where the model is shown the face -----------------------------------------
#: The landmark model wants the face to fill about two thirds of its picture.
#: From the pose model's points, a face is about as wide as the ears are apart,
#: or this many times the distance between the eyes.
FACE_PER_EYES = 2.4
REGION_PER_FACE = 1.5
#: A face whose region is smaller than this many pixels is too far away for
#: its eyes to be read (the face itself is then about 70 pixels wide).
MIN_REGION_PX = 110
#: A face turned further than this (degrees) is not read: its far eye is
#: hidden, and what the model draws there is a guess. The five points of the
#: pose model say "turned away" well enough on their own.
MAX_TURN = 38.0
#: After a look that found no face worth reading, wait this long before
#: looking for one again. A face that is being followed is read every time.
RETRY_AFTER_S = 0.25
#: The region is left exactly where it is while the face stays this close to
#: it (shares of its size, and radians). A still face is then read from the
#: very same cut-out every time, and its numbers do not shiver with the cut-out.
REGION_KEEP_SHIFT = 0.06
REGION_KEEP_SIZE = 0.10
REGION_KEEP_TURN = math.radians(4.0)
#: Face points this sure are used to find the head.
MIN_POINT_SCORE = 0.3
#: The model's own "this is a face" score has to reach this.
MIN_PRESENCE = 0.5
#: Points on the face used to measure the head's angles: the outer corner of
#: each eye, the top of the forehead and the point under the nose. Not the
#: chin: it drops when the mouth opens, and talking would read as nodding.
EYE_OUTER_A, EYE_OUTER_B, FOREHEAD, UNDER_NOSE = 33, 263, 10, 2
#: The point under the nose stands a little proud of the forehead, so the line
#: between them leans by about this many degrees on a face held level.
FACE_LEAN = 4.5


@dataclass(frozen=True)
class FaceReading:
    """The numbers one frame's face is boiled down to. All angles in degrees."""

    #: The head. Positive = turned to the person's own left / chin down /
    #: tilted towards their own left shoulder.
    yaw: float
    pitch: float
    roll: float
    #: The eyes, inside the head. Positive = towards their own left / down.
    eye_yaw: float
    eye_pitch: float
    #: 0 = wide open, 1 = shut. The person's own left and right eye.
    blink_left: float
    blink_right: float
    #: 0 = closed, 1 = wide open.
    mouth_open: float

    @property
    def eyes_closed(self) -> float:
        """How closed the more open eye is: 1 only when both are shut."""
        return min(self.blink_left, self.blink_right)

    @property
    def gaze_yaw(self) -> float:
        """Where the eyes point, head and eyes together."""
        return self.yaw + self.eye_yaw

    @property
    def gaze_pitch(self) -> float:
        return self.pitch + self.eye_pitch


def head_angles(matrix) -> tuple[float, float, float]:
    """Yaw, pitch and roll from a head's matrix.

    The matrix's columns are the head's own "left", "up" and "out of the face",
    in a space where x runs to the picture's right, y runs up and z comes out
    towards the camera. A face looking straight at the camera points along +z.
    """
    r = np.asarray(matrix, dtype=np.float64)[:3, :3]
    # Scale can ride along in the matrix; angles only need directions.
    forward = r[:, 2] / (np.linalg.norm(r[:, 2]) or 1.0)
    up = r[:, 1] / (np.linalg.norm(r[:, 1]) or 1.0)
    # The picture's right is the person's left, so +x is already "their left".
    yaw = math.degrees(math.atan2(forward[0], forward[2]))
    pitch = -math.degrees(math.asin(max(-1.0, min(1.0, forward[1]))))
    roll = math.degrees(math.atan2(up[0], up[1]))
    return yaw, pitch, roll


def head_matrix(points) -> np.ndarray | None:
    """The head's three axes from four points of the face, as a matrix whose
    columns are "their left", "up" and "out of the face" -- the same shape as
    the matrix head_angles() reads.

    `points` are x, y, z in pixels: x to the picture's right, y DOWN the
    picture, z growing away from the camera, as the landmark model gives them.
    """
    p = np.asarray(points, dtype=np.float64)
    if len(p) < POINTS_NEEDED or p.shape[1] < 3:
        return None
    # Into a space with y up and z towards the camera.
    flip = np.array([1.0, -1.0, -1.0])
    across = (p[EYE_OUTER_B] - p[EYE_OUTER_A]) * flip  # towards the person's left
    upward = (p[FOREHEAD] - p[UNDER_NOSE]) * flip
    forward = np.cross(across, upward)
    lengths = [float(np.linalg.norm(v)) for v in (across, upward, forward)]
    if min(lengths) < 1e-6:
        return None
    across, forward = across / lengths[0], forward / lengths[2]
    upward = np.cross(forward, across)
    # Take out the lean of the forehead-to-nose line, by turning about the
    # line through the eyes.
    lean = math.radians(FACE_LEAN)
    forward, upward = (
        forward * math.cos(lean) - upward * math.sin(lean),
        upward * math.cos(lean) + forward * math.sin(lean),
    )
    return np.column_stack([across, upward, forward])


def _iris_share(points: np.ndarray, corner_a: int, corner_b: int, iris: int) -> float | None:
    """Where the iris sits between two eye corners: 0 at the picture-left
    corner, 1 at the picture-right one."""
    a, b, c = points[corner_a], points[corner_b], points[iris]
    if a[0] > b[0]:
        a, b = b, a
    span = b - a
    length2 = float(span @ span)
    if length2 < 1e-9:
        return None
    return float((c - a) @ span) / length2


def eye_turn_from_points(points) -> float | None:
    """Degrees the eyes are turned sideways in the head, from where each iris
    sits between its eye's corners. Positive = towards the person's own left.

    `points` are the face points in square units (pixels), x to the right.
    """
    points = np.asarray(points, dtype=np.float64)
    if len(points) < POINTS_NEEDED:
        return None
    shares = [
        s
        for s in (_iris_share(points, *EYE_A), _iris_share(points, *EYE_B))
        if s is not None
    ]
    if not shares:
        return None
    # Past the middle towards the picture's right is towards the person's left.
    off = sum(shares) / len(shares) - 0.5
    return math.degrees(math.asin(max(-1.0, min(1.0, off / EYE_REACH))))


def eye_turn_from_measures(m: dict[str, float]) -> float:
    """The same angle from the model's learnt measures. In those names "Left"
    is the person's own left eye: it looks *out* and the right eye looks *in*
    when both turn to the person's left."""
    to_left = (m.get("eyeLookOutLeft", 0.0) + m.get("eyeLookInRight", 0.0)) / 2
    to_right = (m.get("eyeLookInLeft", 0.0) + m.get("eyeLookOutRight", 0.0)) / 2
    return (to_left - to_right) * EYE_FULL_TURN


def eye_tilt_from_measures(m: dict[str, float]) -> float:
    """Degrees the eyes point down (positive) or up inside the head."""
    down = (m.get("eyeLookDownLeft", 0.0) + m.get("eyeLookDownRight", 0.0)) / 2
    up = (m.get("eyeLookUpLeft", 0.0) + m.get("eyeLookUpRight", 0.0)) / 2
    return (down - up) * EYE_FULL_TILT


def build_reading(matrix, points, measures: dict[str, float]) -> FaceReading:
    """One FaceReading from the three things the face model returns."""
    yaw, pitch, roll = head_angles(matrix)
    learnt = eye_turn_from_measures(measures)
    drawn = eye_turn_from_points(points)
    # Two estimates of the same angle, one from geometry and one learnt. They
    # err in different ways, so their average is steadier than either.
    eye_yaw = learnt if drawn is None else (learnt + drawn) / 2
    return FaceReading(
        yaw=yaw,
        pitch=pitch,
        roll=roll,
        eye_yaw=eye_yaw,
        eye_pitch=eye_tilt_from_measures(measures),
        blink_left=float(measures.get("eyeBlinkLeft", 0.0)),
        blink_right=float(measures.get("eyeBlinkRight", 0.0)),
        mouth_open=float(measures.get("jawOpen", 0.0)),
    )


@dataclass(frozen=True)
class Region:
    """The square of the frame the landmark model is shown: where its centre
    is, how big it is (pixels) and how far it is turned (radians, so that the
    eyes come out level)."""

    cx: float
    cy: float
    size: float
    angle: float

    def to_frame(self, px: int = INPUT_PX) -> np.ndarray:
        """The 2x3 matrix that carries a point of the model's picture (0 to
        `px` each way) onto the frame."""
        k = self.size / px
        a, b = k * math.cos(self.angle), k * math.sin(self.angle)
        half = px / 2
        return np.array(
            [
                [a, -b, self.cx - half * a + half * b],
                [b, a, self.cy - half * b - half * a],
            ]
        )


def region_from_pose(kps: Sequence[Keypoint], frame_w: int, frame_h: int) -> Region | None:
    """Where the face is, from the pose model's five face points.

    Used for the first look at a face, and whenever it has been lost: after
    that the face model's own points say where to look next.
    """

    def seen(i: int) -> tuple[float, float] | None:
        if i >= len(kps) or kps[i].score < MIN_POINT_SCORE:
            return None
        return kps[i].x * frame_w, kps[i].y * frame_h

    nose, l_eye, r_eye = seen(NOSE), seen(L_EYE), seen(R_EYE)
    if nose is None or l_eye is None or r_eye is None:
        return None  # a profile or the back of a head: nothing to read eyes on
    eyes = math.hypot(l_eye[0] - r_eye[0], l_eye[1] - r_eye[1])
    l_ear, r_ear = seen(L_EAR), seen(R_EAR)
    ears = (
        math.hypot(l_ear[0] - r_ear[0], l_ear[1] - r_ear[1])
        if l_ear is not None and r_ear is not None
        else 0.0
    )
    size = REGION_PER_FACE * max(ears, FACE_PER_EYES * eyes)
    if size < MIN_REGION_PX:
        return None
    # Half way between the eye line and the nose tip is the middle of a face.
    cx = ((l_eye[0] + r_eye[0]) / 2 + nose[0]) / 2
    cy = ((l_eye[1] + r_eye[1]) / 2 + nose[1]) / 2
    # The person's left eye is on the picture's right: this is the eye line.
    angle = math.atan2(l_eye[1] - r_eye[1], l_eye[0] - r_eye[0])
    return Region(cx, cy, size, angle)


def region_from_points(points: np.ndarray) -> Region | None:
    """Where the face will be in the next frame: around where it is in this
    one. `points` are the face points on the frame, in pixels."""
    p = np.asarray(points, dtype=np.float64)[:, :2]
    low, high = p.min(axis=0), p.max(axis=0)
    size = REGION_PER_FACE * float(max(high - low))
    if size < MIN_REGION_PX:
        return None
    eye_line = p[EYE_OUTER_B] - p[EYE_OUTER_A]
    centre = (low + high) / 2
    return Region(
        float(centre[0]), float(centre[1]), size, math.atan2(eye_line[1], eye_line[0])
    )


def settle(old: Region | None, new: Region | None) -> Region | None:
    """The region to use next: the old one for as long as the face has not
    really moved, otherwise the new one."""
    if old is None or new is None:
        return new
    turn = (new.angle - old.angle + math.pi) % (2 * math.pi) - math.pi
    still = (
        abs(new.cx - old.cx) <= REGION_KEEP_SHIFT * old.size
        and abs(new.cy - old.cy) <= REGION_KEEP_SHIFT * old.size
        and abs(new.size / old.size - 1.0) <= REGION_KEEP_SIZE
        and abs(turn) <= REGION_KEEP_TURN
    )
    return old if still else new


def to_frame(points: np.ndarray, region: Region) -> np.ndarray:
    """The landmark model's points (in its own picture) placed on the frame.
    Depth is scaled the same as width, so the points keep their shape."""
    m = region.to_frame()
    xy = points[:, :2] @ m[:, :2].T + m[:, 2]
    z = points[:, 2:3] * (region.size / INPUT_PX)
    return np.hstack([xy, z])


def _sigmoid(v: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, v))))


class FaceReader:
    """Loads the two face models and reads one face a frame."""

    def __init__(self, model_path: Path, cache_dir: Path | None = None, threads: int = 2) -> None:
        self.model_path = Path(model_path)
        self.cache_dir = cache_dir
        self.threads = threads
        self._landmarks = None
        self._measures = None
        self._region: Region | None = None
        self._tried_at = float("-inf")
        self._filters = [OneEuro(1.2, 0.08) for _ in range(5)]
        self._failed = False

    @property
    def ready(self) -> bool:
        return self._landmarks is not None

    def load(self) -> bool:
        """True when the face models are ready. False (and a line in the log)
        when they are not: the tracker carries on without them."""
        if self._landmarks is not None:
            return True
        if self._failed or not self.model_path.is_file():
            return False
        try:
            self._landmarks, self._measures = self._compile()
        except Exception:
            self._failed = True
            self._landmarks = self._measures = None
            log.warning("the face model could not be loaded; carrying on without it", exc_info=True)
            return False
        log.info("loaded face model %s (OpenVINO on the processor)", self.model_path.name)
        return True

    def _compile(self):
        import openvino as ov
        from openvino.preprocess import ColorFormat, PrePostProcessor

        if self.cache_dir is None:
            raise RuntimeError("no folder to unpack the face model into")
        # The .task file is a zip holding the models. OpenVINO reads them from
        # disk, so the two that are needed are unpacked next to its cache.
        folder = self.cache_dir / "face"
        folder.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(self.model_path) as bundle:
            for name in (LANDMARK_MODEL, MEASURE_MODEL):
                data = bundle.read(name)
                target = folder / name
                if not target.is_file() or target.stat().st_size != len(data):
                    target.write_bytes(data)

        core = ov.Core()
        core.set_property({"CACHE_DIR": str(self.cache_dir)})
        # The processor, always. These models are small (a millisecond or two),
        # and the AI chip's compiler cannot take them.
        config = {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": self.threads}

        model = core.read_model(str(folder / LANDMARK_MODEL))
        model.reshape([1, INPUT_PX, INPUT_PX, 3])
        pre = PrePostProcessor(model)
        pre.input().tensor().set_element_type(ov.Type.u8).set_color_format(ColorFormat.BGR)
        pre.input().preprocess().convert_color(ColorFormat.RGB).convert_element_type(
            ov.Type.f32
        ).scale(255.0)
        landmarks = core.compile_model(pre.build(), "CPU", config).create_infer_request()
        measures = core.compile_model(
            core.read_model(str(folder / MEASURE_MODEL)), "CPU", config
        ).create_infer_request()
        # Run each once: the first run is the slow one, and a model that is
        # going to fail should fail here.
        landmarks.infer({0: np.zeros((1, INPUT_PX, INPUT_PX, 3), np.uint8)})
        measures.infer({0: np.zeros((1, len(MEASURE_POINTS), 2), np.float32)})
        return landmarks, measures

    def reset(self) -> None:
        self._region = None
        self._tried_at = float("-inf")
        for f in self._filters:
            f.reset()

    def _nothing(self, t: float) -> None:
        """No face worth reading this time: forget it, and do not look again
        straight away."""
        self.reset()
        self._tried_at = t

    def close(self) -> None:
        self._landmarks = self._measures = None
        self._region = None

    def read(self, frame, kps: Sequence[Keypoint], t: float) -> FaceReading | None:
        """The face of the person whose pose points are `kps`, or None."""
        if self._landmarks is None:
            return None
        h, w = frame.shape[:2]
        from_pose = region_from_pose(kps, w, h)
        region = self._region
        if region is not None and from_pose is not None:
            # The region carried over must still be on this person's face: if
            # someone else is being followed now, start again from the pose.
            if math.hypot(region.cx - from_pose.cx, region.cy - from_pose.cy) > from_pose.size:
                region = None
        if region is None:
            if from_pose is None:
                self.reset()
                return None
            if 0 <= t - self._tried_at < RETRY_AFTER_S:
                return None  # looked a moment ago and found nothing
            region = from_pose
        try:
            found = self._look(frame, region)
            if found is None and region is not from_pose and from_pose is not None:
                region = from_pose  # lost it: start again from the pose
                found = self._look(frame, region)
            if found is not None and region is from_pose:
                # The pose model's five points only say roughly where a face
                # is. The face has to be found again where its own points say
                # it is: on a face the model cannot really read (turned too
                # far, half hidden) the points do not hold together, and that
                # second look comes back empty.
                better = region_from_points(found[0])
                if better is None:
                    found = None
                elif settle(region, better) is not region:
                    region, found = better, self._look(frame, better)
        except Exception:
            log.warning("the face model failed on a frame; switching it off", exc_info=True)
            self._failed = True
            self.close()
            return None
        if found is None:
            self._nothing(t)
            return None
        points, measures = found
        matrix = head_matrix(points)
        raw = None if matrix is None else build_reading(matrix, points[:, :2], measures)
        if raw is None or abs(raw.yaw) > MAX_TURN:
            self._nothing(t)
            return None
        self._region = settle(region, region_from_points(points))
        # Angles shiver a degree or two on a still face. The same filter the
        # keypoints get: steady when still, prompt when something moves.
        yaw, pitch, roll, eye_yaw, eye_pitch = (
            f(v, t)
            for f, v in zip(
                self._filters,
                (raw.yaw, raw.pitch, raw.roll, raw.eye_yaw, raw.eye_pitch),
                strict=True,
            )
        )
        return FaceReading(
            yaw, pitch, roll, eye_yaw, eye_pitch, raw.blink_left, raw.blink_right, raw.mouth_open
        )

    def _look(self, frame, region: Region):
        """Run both models on one region. Returns the face points on the frame
        (pixels) and the measures, or None when the model sees no face there."""
        import cv2

        # A copy of that part of the frame, turned so the eyes are level. It is
        # this function's own and is gone when the function returns.
        picture = cv2.warpAffine(
            frame,
            region.to_frame(),
            (INPUT_PX, INPUT_PX),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
        )
        self._landmarks.infer({0: picture[None]})
        points = presence = None
        for i in range(3):
            out = self._landmarks.get_output_tensor(i).data
            if out.size == POINT_COUNT * 3:
                points = out.reshape(POINT_COUNT, 3)
            elif out.ndim == 4:
                presence = _sigmoid(float(out.reshape(-1)[0]))
        if points is None or presence is None or presence < MIN_PRESENCE:
            return None
        on_frame = to_frame(points.astype(np.float64), region)
        chosen = on_frame[list(MEASURE_POINTS), :2].astype(np.float32)
        self._measures.infer({0: chosen[None]})
        scores = self._measures.get_output_tensor(0).data.reshape(-1)
        wanted = {name: float(scores[MEASURE_NAMES.index(name)]) for name in MEASURES_USED}
        return on_frame, wanted

"""Body posture from COCO pose keypoints.

Pure geometry: it takes 17 keypoints and returns a posture and a confidence.
No frames, no model, no clock -- so it can be tested exhaustively on synthetic
skeletons.

Posture is the backbone of activity detection. A camera cannot see what is on
your screen, but it can see very reliably whether you are sitting, standing,
lying down or kneeling -- and that, combined with *where* you are, is what makes
"asleep in bed" and "praying on the mat" honestly detectable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Sequence

# COCO-17 keypoint order, as emitted by YOLO pose models.
NOSE = 0
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16

#: A keypoint below this score is treated as not seen at all.
MIN_KEYPOINT_SCORE = 0.3


class Posture(str, Enum):
    STANDING = "standing"
    SITTING = "sitting"
    LYING = "lying"
    #: Kneeling, crouching, or prostrate. The prayer posture, among others.
    KNEELING = "kneeling"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Keypoint:
    x: float  # normalised 0-1
    y: float  # normalised 0-1, increasing downwards
    score: float = 1.0

    @property
    def seen(self) -> bool:
        return self.score >= MIN_KEYPOINT_SCORE


@dataclass(frozen=True)
class PostureResult:
    posture: Posture
    confidence: float
    #: Angle of the torso away from vertical, in degrees. 0 = upright.
    torso_angle: float = 0.0


def _mid(a: Keypoint | None, b: Keypoint | None) -> Keypoint | None:
    """Midpoint of a left/right pair, tolerating one side being occluded."""
    if a is not None and a.seen and b is not None and b.seen:
        return Keypoint((a.x + b.x) / 2, (a.y + b.y) / 2, min(a.score, b.score))
    if a is not None and a.seen:
        return a
    if b is not None and b.seen:
        return b
    return None


def _get(kps: Sequence[Keypoint], i: int) -> Keypoint | None:
    if i >= len(kps):
        return None
    kp = kps[i]
    return kp if kp.seen else None


def classify_posture(
    keypoints: Sequence[Keypoint], bbox_aspect: float | None = None
) -> PostureResult:
    """Posture from keypoint geometry.

    `bbox_aspect` is height/width of the person box; it is only used as a
    tiebreaker, because it is unreliable on its own (a seated person and a
    standing person can share an aspect ratio depending on the crop).
    """
    shoulder = _mid(_get(keypoints, L_SHOULDER), _get(keypoints, R_SHOULDER))
    hip = _mid(_get(keypoints, L_HIP), _get(keypoints, R_HIP))
    knee = _mid(_get(keypoints, L_KNEE), _get(keypoints, R_KNEE))
    ankle = _mid(_get(keypoints, L_ANKLE), _get(keypoints, R_ANKLE))

    if shoulder is None:
        # No torso at all. Refuse to guess.
        return PostureResult(Posture.UNKNOWN, 0.0)

    if hip is None:
        # Shoulders but no hips: the classic desk-webcam view, where you are
        # close to the lens and cropped at the chest. There is no torso vector to
        # measure, so posture cannot be computed -- but a truncated upper body
        # filling the frame is overwhelmingly someone seated in front of it.
        # Say SITTING, and say it with low confidence, because we are inferring
        # from the framing rather than from the body.
        upper_body_only = bbox_aspect is not None and bbox_aspect < 1.8
        return PostureResult(
            Posture.SITTING if upper_body_only else Posture.UNKNOWN,
            0.4 if upper_body_only else 0.15,
        )

    dx = hip.x - shoulder.x
    dy = hip.y - shoulder.y
    torso_len = math.hypot(dx, dy)
    if torso_len < 1e-4:
        return PostureResult(Posture.UNKNOWN, 0.0)

    # Angle of the torso away from the vertical axis.
    torso_angle = math.degrees(math.atan2(abs(dx), abs(dy)))

    # --- Lying down: the torso is closer to horizontal than to vertical. ------
    if torso_angle >= 55.0:
        conf = min(1.0, 0.6 + (torso_angle - 55.0) / 35.0 * 0.4)
        return PostureResult(Posture.LYING, conf, torso_angle)

    # The torso is upright-ish. The legs decide between standing, sitting and
    # kneeling. Everything is measured relative to torso length, so it is
    # invariant to how far away from the camera the person is.
    if knee is None:
        # Legs not visible -- very common at a desk, where the desk occludes
        # them. An upright torso with hidden legs is most likely seated, but say
        # so with low confidence rather than pretending.
        return PostureResult(Posture.SITTING, 0.45, torso_angle)

    hip_to_knee = (knee.y - hip.y) / torso_len

    if ankle is not None:
        knee_to_ankle = (ankle.y - knee.y) / torso_len
    else:
        knee_to_ankle = None

    # Standing: the knees hang well below the hips, and the ankles well below
    # the knees. The body is extended.
    if hip_to_knee > 0.55 and (knee_to_ankle is None or knee_to_ankle > 0.35):
        return PostureResult(Posture.STANDING, 0.85, torso_angle)

    # Kneeling / crouching / prostrate: the shins are folded, so the ankles sit
    # at roughly the same height as the knees instead of below them. This is
    # what separates a kneeling body from a standing one when both have an
    # upright torso.
    if knee_to_ankle is not None and knee_to_ankle < 0.15:
        return PostureResult(Posture.KNEELING, 0.7, torso_angle)

    # Sitting: thighs roughly horizontal, so the knees are near hip height.
    if hip_to_knee < 0.35:
        return PostureResult(Posture.SITTING, 0.8, torso_angle)

    # In between. Use the box shape as a weak tiebreaker.
    if bbox_aspect is not None and bbox_aspect > 2.2:
        return PostureResult(Posture.STANDING, 0.5, torso_angle)
    return PostureResult(Posture.SITTING, 0.5, torso_angle)


def wrists(keypoints: Sequence[Keypoint]) -> list[Keypoint]:
    return [
        kp
        for kp in (_get(keypoints, L_WRIST), _get(keypoints, R_WRIST))
        if kp is not None
    ]


def shoulder_width(keypoints: Sequence[Keypoint]) -> float | None:
    left = _get(keypoints, L_SHOULDER)
    right = _get(keypoints, R_SHOULDER)
    if left is None or right is None:
        return None
    return math.hypot(left.x - right.x, left.y - right.y)


def head_point(keypoints: Sequence[Keypoint]) -> Keypoint | None:
    return _get(keypoints, NOSE)

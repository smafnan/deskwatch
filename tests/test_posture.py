"""Posture from keypoint geometry. Pure geometry, synthetic skeletons."""

from __future__ import annotations

import pytest

from deskwatch.posture import (
    Keypoint as K,
)
from deskwatch.posture import (
    Posture,
    classify_posture,
    shoulder_width,
    wrists,
)


def skeleton(
    shoulder_y=0.30, hip_y=0.55, knee_y=0.75, ankle_y=0.95,
    shoulder_x=0.50, hip_x=0.50, knee_x=0.50, ankle_x=0.50,
    with_legs=True, score=0.9,
):
    """Build a COCO-17 skeleton. Only the joints the classifier reads matter."""
    kps = [K(0.5, 0.2, score)] * 5  # nose + eyes + ears
    kps += [K(shoulder_x - 0.05, shoulder_y, score), K(shoulder_x + 0.05, shoulder_y, score)]
    kps += [K(0.4, 0.45, score), K(0.6, 0.45, score)]        # elbows
    kps += [K(0.4, 0.55, score), K(0.6, 0.55, score)]        # wrists
    kps += [K(hip_x - 0.04, hip_y, score), K(hip_x + 0.04, hip_y, score)]
    if with_legs:
        kps += [K(knee_x - 0.04, knee_y, score), K(knee_x + 0.04, knee_y, score)]
        kps += [K(ankle_x - 0.04, ankle_y, score), K(ankle_x + 0.04, ankle_y, score)]
    else:
        kps += [K(0, 0, 0.0)] * 4  # legs occluded, e.g. under a desk
    return kps


def test_standing():
    # Legs extended: knees well below hips, ankles well below knees.
    r = classify_posture(skeleton(shoulder_y=0.20, hip_y=0.45, knee_y=0.70, ankle_y=0.95))
    assert r.posture is Posture.STANDING
    assert r.confidence > 0.7


def test_sitting():
    # Thighs roughly horizontal: knees at about hip height.
    r = classify_posture(skeleton(shoulder_y=0.30, hip_y=0.55, knee_y=0.60, ankle_y=0.85))
    assert r.posture is Posture.SITTING


def test_lying_down():
    # Torso is horizontal: shoulders and hips at the same height, far apart in x.
    r = classify_posture(skeleton(shoulder_x=0.30, hip_x=0.65, shoulder_y=0.60, hip_y=0.62))
    assert r.posture is Posture.LYING
    assert r.torso_angle > 55


def test_kneeling_is_not_standing():
    # The tell: shins folded, so ankles sit at roughly knee height rather than
    # below them. This is what makes prayer posture detectable.
    r = classify_posture(skeleton(shoulder_y=0.35, hip_y=0.60, knee_y=0.78, ankle_y=0.80))
    assert r.posture is Posture.KNEELING


def test_legs_hidden_under_a_desk_reads_as_sitting_but_says_it_is_unsure():
    r = classify_posture(skeleton(with_legs=False))
    assert r.posture is Posture.SITTING
    assert r.confidence < 0.6, "must not claim certainty it does not have"


def test_no_torso_is_unknown_not_a_guess():
    blank = [K(0, 0, 0.0)] * 17
    r = classify_posture(blank)
    assert r.posture is Posture.UNKNOWN
    assert r.confidence == 0.0


def test_low_scoring_keypoints_are_ignored():
    weak = skeleton(score=0.1)
    assert classify_posture(weak).posture is Posture.UNKNOWN


@pytest.mark.parametrize("angle_y,expected", [
    (0.62, Posture.LYING),      # near-horizontal torso
    (0.95, Posture.STANDING),   # near-vertical torso, legs extended
])
def test_torso_angle_drives_lying_vs_upright(angle_y, expected):
    if expected is Posture.LYING:
        kps = skeleton(shoulder_x=0.3, hip_x=0.65, shoulder_y=0.60, hip_y=angle_y - 0.0)
    else:
        kps = skeleton(shoulder_y=0.20, hip_y=0.45, knee_y=0.70, ankle_y=angle_y)
    assert classify_posture(kps).posture is expected


def test_helpers():
    kps = skeleton()
    assert len(wrists(kps)) == 2
    assert shoulder_width(kps) == pytest.approx(0.10, abs=0.01)


# --------------------------------------------------------------------------
# The desk-webcam case: you are cropped at the chest, so there are no hips.
# Found by running against a real laptop camera, where EVERY frame lacked hips
# and the classifier returned UNKNOWN for all of them.
# --------------------------------------------------------------------------


def upper_body_only(score=0.9):
    """Head and shoulders only -- hips, knees and ankles out of frame."""
    kps = [K(0.5, 0.25, score)] * 5            # nose + eyes + ears
    kps += [K(0.42, 0.45, score), K(0.58, 0.45, score)]  # shoulders
    kps += [K(0.38, 0.65, score), K(0.62, 0.65, score)]  # elbows
    kps += [K(0.40, 0.80, score), K(0.60, 0.80, score)]  # wrists
    kps += [K(0, 0, 0.0)] * 6                  # hips, knees, ankles: not visible
    return kps


def test_head_and_shoulders_at_a_webcam_reads_as_sitting():
    # A wide (low-aspect) box means the body is cropped: a close-up upper body.
    r = classify_posture(upper_body_only(), bbox_aspect=1.2)
    assert r.posture is Posture.SITTING


def test_but_it_admits_it_is_inferring_from_the_framing():
    r = classify_posture(upper_body_only(), bbox_aspect=1.2)
    assert r.confidence < 0.5, "this is a guess from the crop, not a measured posture"


def test_a_tall_distant_body_with_no_hips_stays_unknown():
    # Tall, narrow box = a full-length person whose hips were simply missed.
    # That is a detection failure, not a webcam crop, so do not invent a posture.
    r = classify_posture(upper_body_only(), bbox_aspect=3.0)
    assert r.posture is Posture.UNKNOWN

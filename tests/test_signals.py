"""Head direction and hands from keypoints, checked on a made-up head."""

from __future__ import annotations

import math

import pytest

from deskwatch.posture import Keypoint
from deskwatch.signals import KeypointSmoother, OneEuro, head_pose, read_body

ASPECT = 16 / 9


def skeleton(
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    *,
    scale: float = 0.06,
    centre: tuple[float, float] = (0.9, 0.35),
    wrists: dict[str, tuple[float, float]] | None = None,
    hide: tuple[int, ...] = (),
) -> list[Keypoint]:
    """17 keypoints of someone facing the camera with their head turned.

    The head is a rigid shape measured in eye-distances (x to the person's own
    left, y down, z towards the camera), turned and then flattened onto the
    picture. `scale` is the eye distance in picture heights.
    """
    head = {
        0: (0.0, 0.60, 0.48),  # nose tip
        1: (0.5, 0.0, 0.0),  # left eye
        2: (-0.5, 0.0, 0.0),  # right eye
        3: (1.1, 0.25, -1.5),  # left ear
        4: (-1.1, 0.25, -1.5),  # right ear
    }
    t, p, r = (math.radians(v) for v in (yaw, pitch, roll))
    cx, cy = centre
    pts: dict[int, tuple[float, float, float]] = {}
    for i, (x, y, z) in head.items():
        y, z = y * math.cos(p) + z * math.sin(p), -y * math.sin(p) + z * math.cos(p)
        x, z = x * math.cos(t) + z * math.sin(t), -x * math.sin(t) + z * math.cos(t)
        x, y = x * math.cos(r) - y * math.sin(r), x * math.sin(r) + y * math.cos(r)
        pts[i] = (cx + x * scale, cy + y * scale, 1.0)

    shoulder_y = cy + 4.2 * scale
    half = 3.0 * scale  # half the shoulder width
    body = {
        5: (cx + half, shoulder_y),
        6: (cx - half, shoulder_y),
        7: (cx + half * 1.15, shoulder_y + 3.5 * scale),
        8: (cx - half * 1.15, shoulder_y + 3.5 * scale),
        9: (cx + half * 0.9, shoulder_y + 6.5 * scale),
        10: (cx - half * 0.9, shoulder_y + 6.5 * scale),
    }
    for side, index in (("left", 9), ("right", 10)):
        if wrists and side in wrists:
            body[index] = wrists[side]
    for i, (x, y) in body.items():
        pts[i] = (x, y, 1.0)

    out = []
    for i in range(17):
        if i in pts and i not in hide:
            x, y, s = pts[i]
            out.append(Keypoint(x / ASPECT, y, s))
        else:
            out.append(Keypoint(0.0, 0.0, 0.0))
    return out


def test_a_level_head_reads_as_straight_ahead():
    head = head_pose(skeleton(), ASPECT)
    assert head.view == "front"
    assert abs(head.yaw) < 1
    assert abs(head.pitch) < 1
    assert abs(head.roll) < 1


@pytest.mark.parametrize("yaw", [-50, -35, -20, -10, 10, 20, 35, 50])
def test_a_turn_is_measured_in_the_right_direction_and_size(yaw):
    head = head_pose(skeleton(yaw=yaw), ASPECT)
    assert head.yaw == pytest.approx(yaw, abs=3)


@pytest.mark.parametrize("pitch", [-30, -15, 15, 30])
def test_a_nod_is_measured_from_the_ears(pitch):
    head = head_pose(skeleton(pitch=pitch), ASPECT)
    assert head.pitch == pytest.approx(pitch, abs=4)
    assert abs(head.yaw) < 3


def test_a_nod_is_still_measured_with_the_head_turned():
    straight = head_pose(skeleton(pitch=20), ASPECT).pitch
    turned = head_pose(skeleton(yaw=30, pitch=20), ASPECT).pitch
    assert turned == pytest.approx(straight, abs=8)


def test_without_ears_the_nose_still_says_up_or_down():
    level = head_pose(skeleton(hide=(3, 4)), ASPECT).pitch
    down = head_pose(skeleton(pitch=25, hide=(3, 4)), ASPECT).pitch
    up = head_pose(skeleton(pitch=-25, hide=(3, 4)), ASPECT).pitch
    assert up < level < down


def test_left_means_the_persons_own_left():
    # Their left eye is on the right of the picture; turning to their left
    # slides the nose further right.
    kps = skeleton(yaw=30)
    assert kps[1].x > kps[2].x
    assert kps[0].x > (kps[1].x + kps[2].x) / 2
    assert head_pose(kps, ASPECT).yaw > 20


def test_a_tilted_head_is_roll_not_a_turn():
    head = head_pose(skeleton(roll=20), ASPECT)
    assert head.roll == pytest.approx(20, abs=2)
    assert abs(head.yaw) < 3
    assert abs(head.pitch) < 4


def test_the_picture_shape_does_not_change_the_angle():
    # The same head in a square picture and a wide one.
    wide = head_pose(skeleton(yaw=30), ASPECT).yaw
    kps = [Keypoint(k.x * ASPECT, k.y, k.score) for k in skeleton(yaw=30)]
    square = head_pose(kps, 1.0).yaw
    assert wide == pytest.approx(square, abs=0.01)


def test_one_eye_hidden_is_a_profile_towards_the_hidden_side():
    head = head_pose(skeleton(hide=(1, 3)), ASPECT)  # left eye and ear gone
    assert head.view == "profile"
    assert head.yaw > 60
    head = head_pose(skeleton(hide=(2, 4)), ASPECT)
    assert head.yaw < -60


def test_no_face_but_shoulders_is_the_back_of_a_head():
    head = head_pose(skeleton(hide=(0, 1, 2)), ASPECT)
    assert head.view == "back"


def test_no_head_at_all_is_none():
    assert head_pose(skeleton(hide=(0, 1, 2, 3, 4, 5, 6)), ASPECT) is None
    assert head_pose([], ASPECT) is None


def test_a_face_the_model_is_only_guessing_at_is_not_measured():
    kps = skeleton(yaw=30)
    kps[1] = Keypoint(kps[1].x, kps[1].y, 0.2)
    kps[2] = Keypoint(kps[2].x, kps[2].y, 0.2)
    head = head_pose(kps, ASPECT)
    assert head is None or head.view != "front"


# -- hands and shoulders --------------------------------------------------------


def test_hands_resting_low_are_neither_raised_nor_at_the_face():
    body = read_body(skeleton(), ASPECT)
    assert len(body.hands) == 2
    assert not body.hand_at_face
    assert body.hands_raised == 0


def test_a_wrist_by_the_chin_is_a_hand_at_the_face():
    body = read_body(skeleton(wrists={"right": (0.86, 0.42)}), ASPECT)
    right = next(h for h in body.hands if h.side == "right")
    assert right.at_face
    assert body.hand_at_face


def test_both_wrists_above_the_shoulders_are_arms_up():
    body = read_body(
        skeleton(wrists={"left": (1.15, 0.2), "right": (0.65, 0.2)}), ASPECT
    )
    assert body.hands_raised == 2
    assert not body.hand_at_face


def test_shoulder_width_grows_as_you_come_closer():
    far = read_body(skeleton(scale=0.04), ASPECT).shoulder_width
    near = read_body(skeleton(scale=0.08), ASPECT).shoulder_width
    assert near == pytest.approx(2 * far, rel=0.01)


def test_shoulders_missing_means_no_hands_and_no_width():
    body = read_body(skeleton(hide=(5, 6)), ASPECT)
    assert body.shoulder_width is None
    assert body.hands == ()


# -- smoothing ------------------------------------------------------------------


def test_one_euro_holds_a_shivering_value_steady():
    f = OneEuro(min_cutoff=1.0, beta=0.0)
    values = [f(10 + (0.5 if i % 2 else -0.5), i / 15) for i in range(60)]
    spread = max(values[30:]) - min(values[30:])
    assert spread < 0.35  # the input swings by 1.0


def test_one_euro_follows_a_fast_move_promptly():
    f = OneEuro(min_cutoff=1.0, beta=0.5)
    for i in range(15):
        f(0.0, i / 15)
    out = 0.0
    for i in range(15, 20):  # a jump of 100, a third of a second to catch up
        out = f(100.0, i / 15)
    assert out > 85


def test_one_euro_starts_over_after_a_gap():
    f = OneEuro()
    f(0.0, 0.0)
    assert f(50.0, 10.0) == 50.0


def test_the_smoother_does_not_drag_an_unseen_point_into_view():
    smooth = KeypointSmoother()
    first = smooth(skeleton(), 0.0)
    hidden = skeleton(hide=(9,))
    out = smooth(hidden, 0.1)
    assert out[9].score == 0.0
    back = smooth(skeleton(), 0.2)
    assert back[9].x == pytest.approx(first[9].x)

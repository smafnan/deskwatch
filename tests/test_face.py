"""The numbers a face is boiled down to, checked on made-up faces.

The face model itself is never loaded here: these tests build the points and
the measures it would return, and check what face.py makes of them.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from deskwatch import face
from deskwatch.face import (
    FaceReader,
    FaceReading,
    Region,
    build_reading,
    head_angles,
    head_matrix,
    region_from_points,
    region_from_pose,
    settle,
)
from deskwatch.signals import head_pose

from .test_signals import ASPECT, skeleton

# -- head angles ---------------------------------------------------------------


def turned(yaw=0.0, pitch=0.0, roll=0.0, scale=1.0):
    """The matrix of a head turned by these angles, in
    DeskWatch's own senses: yaw to the person's left, chin down, tilt to their
    left shoulder. Camera space: x to the picture's right, y up, z towards the
    camera."""
    t, p, r = (math.radians(v) for v in (yaw, pitch, roll))
    # Yaw about the up axis: +z (towards the camera) swings to +x.
    about_y = np.array(
        [[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]]
    )
    # Chin down: +z swings to -y.
    about_x = np.array(
        [[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]]
    )
    # Tilt to the person's left shoulder: +y (up) swings to +x.
    about_z = np.array(
        [[math.cos(r), math.sin(r), 0], [-math.sin(r), math.cos(r), 0], [0, 0, 1]]
    )
    m = np.eye(4)
    m[:3, :3] = about_z @ about_y @ about_x * scale
    m[:3, 3] = (1.0, 2.0, -50.0)  # where the head is; must not matter
    return m


def test_a_face_square_to_the_camera_has_no_angles():
    assert head_angles(np.eye(4)) == pytest.approx((0.0, 0.0, 0.0))


@pytest.mark.parametrize("angle", [-40.0, -10.0, 15.0, 35.0])
def test_each_angle_is_read_back_on_its_own(angle):
    assert head_angles(turned(yaw=angle))[0] == pytest.approx(angle)
    assert head_angles(turned(pitch=angle))[1] == pytest.approx(angle)
    assert head_angles(turned(roll=angle))[2] == pytest.approx(angle)


def test_distance_and_size_do_not_change_the_angles():
    near, far = turned(yaw=20, pitch=10, scale=1.0), turned(yaw=20, pitch=10, scale=7.5)
    assert head_angles(near) == pytest.approx(head_angles(far))


@pytest.mark.parametrize("yaw", [-35.0, 25.0])
def test_left_and_right_mean_the_same_as_in_the_five_point_reading(yaw):
    """The mistake a user would see first: the two instruments disagreeing
    about which way is left. A head turned to the person's own left has its
    nose towards the picture's right; both must call that positive."""
    from_points = head_pose(skeleton(yaw=yaw), ASPECT).yaw
    from_matrix = head_angles(turned(yaw=yaw))[0]
    assert math.copysign(1, from_points) == math.copysign(1, from_matrix) == math.copysign(1, yaw)


def test_chin_down_is_positive_in_both_readings():
    assert head_pose(skeleton(pitch=20), ASPECT).pitch > 0
    assert head_angles(turned(pitch=20))[1] > 0


# -- eyes ----------------------------------------------------------------------


def face_points(iris_a=0.5, iris_b=0.5):
    """478 points with only the eyes placed. `iris_a` and `iris_b` say where
    each iris sits between its corners: 0 = picture-left corner, 1 = right."""
    pts = np.zeros((478, 2))
    pts[33], pts[133] = (100, 100), (130, 102)  # the eye on the picture's left
    pts[362], pts[263] = (170, 102), (200, 100)  # the eye on the picture's right
    pts[468] = pts[33] + iris_a * (pts[133] - pts[33])
    pts[473] = pts[362] + iris_b * (pts[263] - pts[362])
    return pts


def test_eyes_looking_straight_read_as_zero():
    assert face.eye_turn_from_points(face_points()) == pytest.approx(0.0, abs=1e-6)


def test_irises_towards_the_pictures_right_are_eyes_to_the_persons_left():
    assert face.eye_turn_from_points(face_points(0.62, 0.62)) > 10
    assert face.eye_turn_from_points(face_points(0.38, 0.38)) < -10


def test_the_two_eyes_are_averaged():
    both = face.eye_turn_from_points(face_points(0.6, 0.6))
    one = face.eye_turn_from_points(face_points(0.6, 0.5))
    assert 0 < one < both


def test_an_impossible_iris_position_cannot_break_the_arithmetic():
    assert face.eye_turn_from_points(face_points(3.0, 3.0)) == pytest.approx(90.0)
    assert face.eye_turn_from_points(np.zeros((478, 2))) is None  # no eyes at all
    assert face.eye_turn_from_points(np.zeros((100, 2))) is None  # not a full face


def test_the_learnt_measures_use_the_persons_own_left_and_right():
    to_their_left = {"eyeLookOutLeft": 0.8, "eyeLookInRight": 0.6}
    to_their_right = {"eyeLookInLeft": 0.8, "eyeLookOutRight": 0.6}
    assert face.eye_turn_from_measures(to_their_left) == pytest.approx(0.7 * face.EYE_FULL_TURN)
    assert face.eye_turn_from_measures(to_their_right) == pytest.approx(-0.7 * face.EYE_FULL_TURN)
    assert face.eye_turn_from_measures({}) == 0.0


def test_eyes_down_are_positive_like_a_chin_down():
    assert face.eye_tilt_from_measures({"eyeLookDownLeft": 1.0, "eyeLookDownRight": 1.0}) > 0
    assert face.eye_tilt_from_measures({"eyeLookUpLeft": 1.0, "eyeLookUpRight": 1.0}) < 0


def test_a_reading_puts_the_pieces_together():
    measures = {
        "eyeLookOutLeft": 0.5,
        "eyeLookInRight": 0.5,
        "eyeBlinkLeft": 0.9,
        "eyeBlinkRight": 0.2,
        "jawOpen": 0.4,
    }
    r = build_reading(turned(yaw=10, pitch=5), face_points(0.6, 0.6), measures)
    assert r.yaw == pytest.approx(10) and r.pitch == pytest.approx(5)
    drawn = face.eye_turn_from_points(face_points(0.6, 0.6))
    assert r.eye_yaw == pytest.approx((0.5 * face.EYE_FULL_TURN + drawn) / 2)
    assert r.gaze_yaw == pytest.approx(r.yaw + r.eye_yaw)
    assert (r.blink_left, r.blink_right, r.mouth_open) == pytest.approx((0.9, 0.2, 0.4))
    # A wink is not closed eyes: the more open eye decides.
    assert r.eyes_closed == pytest.approx(0.2)


def test_a_reading_is_eight_numbers_and_holds_no_face_points():
    """What leaves face.py is this and nothing else: no list of points that a
    face could be redrawn or recognised from."""
    fields = dataclasses.fields(FaceReading)
    assert [f.name for f in fields] == [
        "yaw",
        "pitch",
        "roll",
        "eye_yaw",
        "eye_pitch",
        "blink_left",
        "blink_right",
        "mouth_open",
    ]
    r = build_reading(np.eye(4), face_points(), {})
    assert all(isinstance(getattr(r, f.name), float) for f in fields)


# -- head angles from the face's own points --------------------------------------


def head_points(yaw=0.0, pitch=0.0, roll=0.0, size=12.0, at=(640.0, 300.0), jaw_drop=0.0):
    """478 points as the landmark model gives them (x to the picture's right, y
    DOWN, z away from the camera), with only the ones head_matrix reads placed:
    a head turned by these angles."""
    lean = math.radians(face.FACE_LEAN)
    # The head's own space: x to its left, y up, z out of the face.
    own = {
        face.EYE_OUTER_A: (-4.5, 3.0, 3.0),  # picture-left eye = the person's right
        face.EYE_OUTER_B: (4.5, 3.0, 3.0),
        face.FOREHEAD: (0.0, 8.0, 4.5),
        # Under the nose, standing proud of the forehead by the lean.
        face.UNDER_NOSE: (0.0, 8.0 - 10.0 * math.cos(lean), 4.5 + 10.0 * math.sin(lean)),
        152: (0.0, -9.5 - jaw_drop, 4.3),  # the chin: must not matter
    }
    turn = turned(yaw, pitch, roll)[:3, :3]
    pts = np.zeros((478, 3))
    for i, v in own.items():
        x, y, z = turn @ np.array(v)
        pts[i] = (at[0] + size * x, at[1] - size * y, -size * z)
    return pts


def test_a_level_face_reads_as_level():
    assert head_angles(head_matrix(head_points())) == pytest.approx((0, 0, 0), abs=1e-6)


@pytest.mark.parametrize(
    "angles", [(25.0, 0.0, 0.0), (-30.0, 0.0, 0.0), (0.0, 18.0, 0.0), (0.0, -15.0, 0.0),
               (0.0, 0.0, 12.0), (20.0, 10.0, -8.0)]
)  # fmt: skip
def test_the_points_give_back_the_angles_the_head_was_turned_by(angles):
    """Exactly what the head's own matrix would have given."""
    from_points = head_angles(head_matrix(head_points(*angles)))
    assert from_points == pytest.approx(head_angles(turned(*angles)), abs=1e-6)
    if sum(1 for a in angles if a) == 1:  # one angle on its own comes back as it went in
        assert from_points == pytest.approx(angles, abs=1e-6)


def test_where_the_face_is_and_how_big_do_not_change_its_angles():
    near = head_points(20, 10, 5, size=30.0, at=(200.0, 500.0))
    far = head_points(20, 10, 5, size=4.0, at=(1100.0, 90.0))
    assert head_angles(head_matrix(near)) == pytest.approx(head_angles(head_matrix(far)))


def test_an_open_mouth_does_not_nod_the_head():
    """The chin drops when someone talks or yawns. The head has not moved."""
    shut, open_ = head_points(5, 8, 0), head_points(5, 8, 0, jaw_drop=3.0)
    assert head_angles(head_matrix(open_)) == pytest.approx(head_angles(head_matrix(shut)))


def test_points_that_are_not_a_face_give_no_matrix():
    assert head_matrix(np.zeros((478, 3))) is None  # everything in one place
    assert head_matrix(np.zeros((100, 3))) is None  # not a full face
    assert head_matrix(np.zeros((478, 2))) is None  # no depth


# -- where the model is shown the face ------------------------------------------

W, H = 1280, 720


def test_the_region_is_a_square_around_the_face():
    kps = skeleton(centre=(0.9, 0.35), scale=0.06)
    region = region_from_pose(kps, W, H)
    half = region.size / 2
    for i in range(5):  # nose, eyes, ears are all inside
        assert abs(kps[i].x * W - region.cx) < half and abs(kps[i].y * H - region.cy) < half
    # Sized on the face itself: its width is the gap between the ears.
    ears = math.hypot((kps[3].x - kps[4].x) * W, (kps[3].y - kps[4].y) * H)
    assert region.size >= face.REGION_PER_FACE * ears - 1
    assert region.size < 3 * ears


def test_the_region_turns_with_a_tilted_head():
    level = region_from_pose(skeleton(), W, H)
    tilted = region_from_pose(skeleton(roll=20), W, H)
    assert level.angle == pytest.approx(0.0, abs=math.radians(2))
    assert abs(tilted.angle) > math.radians(10)


def test_a_face_too_far_away_or_not_there_gets_no_region():
    assert region_from_pose(skeleton(scale=0.004), W, H) is None  # a speck in the distance
    assert region_from_pose(skeleton(hide=(1, 2)), W, H) is None  # no eyes: a back or a profile
    assert region_from_pose(skeleton(hide=(0,)), W, H) is None
    assert region_from_pose([], W, H) is None


def test_the_region_carries_the_models_picture_onto_the_frame():
    region = Region(cx=700.0, cy=300.0, size=256.0, angle=0.0)
    m = region.to_frame()
    assert m @ np.array([128.0, 128.0, 1.0]) == pytest.approx((700.0, 300.0))
    assert m @ np.array([0.0, 0.0, 1.0]) == pytest.approx((572.0, 172.0))
    # Twice the size, turned a quarter: the picture's "right" runs down the frame.
    turned_region = Region(cx=700.0, cy=300.0, size=512.0, angle=math.pi / 2)
    m = turned_region.to_frame()
    assert m @ np.array([128.0, 128.0, 1.0]) == pytest.approx((700.0, 300.0))
    assert m @ np.array([256.0, 128.0, 1.0]) == pytest.approx((700.0, 556.0))
    # Points come back the same way, depth scaled like width.
    placed = face.to_frame(np.array([[128.0, 128.0, 10.0], [256.0, 128.0, -5.0]]), turned_region)
    assert placed == pytest.approx(np.array([[700.0, 300.0, 20.0], [700.0, 556.0, -10.0]]))


def test_the_next_region_is_around_the_face_that_was_found():
    pts = head_points(size=12.0, at=(640.0, 300.0))
    pts[face.FOREHEAD, :2] = (640.0, 200.0)
    pts[152, :2] = (640.0, 420.0)
    filled = pts.copy()
    filled[np.all(filled == 0, axis=1)] = (640.0, 300.0, 0.0)  # the unplaced points
    region = region_from_points(filled)
    assert region.cx == pytest.approx(640.0, abs=1) and region.cy == pytest.approx(310.0, abs=1)
    assert region.size == pytest.approx(face.REGION_PER_FACE * 220.0)
    assert region.angle == pytest.approx(0.0, abs=1e-6)


def test_a_still_face_keeps_exactly_the_same_region():
    """Recomputing the cut-out every frame makes a still face's numbers shiver.
    The cut-out stays put until the face has really moved."""
    old = Region(600.0, 300.0, 200.0, 0.0)
    assert settle(old, Region(604.0, 297.0, 206.0, math.radians(2))) is old
    moved = Region(640.0, 300.0, 200.0, 0.0)
    assert settle(old, moved) is moved
    grown = Region(600.0, 300.0, 240.0, 0.0)
    assert settle(old, grown) is grown
    tipped = Region(600.0, 300.0, 200.0, math.radians(10))
    assert settle(old, tipped) is tipped
    assert settle(None, moved) is moved and settle(old, None) is None


# -- the reader, without its model ---------------------------------------------


def test_without_the_model_file_the_reader_stays_off_and_says_nothing(tmp_path):
    reader = FaceReader(tmp_path / "face_landmarker.task", tmp_path)
    assert reader.load() is False
    assert not reader.ready
    frame = np.zeros((H, W, 3), np.uint8)
    assert reader.read(frame, skeleton(), 1.0) is None
    reader.close()  # nothing to close; must not raise


def test_a_model_that_will_not_load_is_not_tried_again(tmp_path):
    model = tmp_path / "face_landmarker.task"
    model.write_bytes(b"not a model")
    reader = FaceReader(model, tmp_path)
    assert reader.load() is False  # no OpenVINO, or the file is not what it should be
    model.unlink()
    assert reader.load() is False and reader._failed


class FakeLooks:
    """Stands in for the two models: says what `_look` found, and remembers
    which regions it was asked about."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.asked: list[Region] = []

    def __call__(self, frame, region):
        self.asked.append(region)
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer


def a_found_face(at=(640.0, 252.0), yaw=12):
    pts = head_points(yaw=yaw, pitch=4, size=10.0, at=at)
    pts[np.all(pts == 0, axis=1)] = (at[0], at[1], 0.0)
    # The inner eye corners and the irises, along the line between the outer
    # corners: eyes looking straight ahead.
    a, b = pts[33, :2].copy(), pts[263, :2].copy()
    pts[133, :2], pts[362, :2] = a + (b - a) / 3, a + (b - a) * 2 / 3
    pts[468, :2], pts[473, :2] = a + (b - a) / 6, a + (b - a) * 5 / 6
    return pts, {"eyeBlinkLeft": 0.1, "eyeBlinkRight": 0.2, "jawOpen": 0.3}


def reader_with(looks, tmp_path):
    reader = FaceReader(tmp_path / "face_landmarker.task", tmp_path)
    reader._landmarks = reader._measures = object()  # "loaded"
    reader._look = looks
    return reader


def test_the_reader_turns_what_the_models_found_into_a_reading(tmp_path):
    looks = FakeLooks(a_found_face())
    reader = reader_with(looks, tmp_path)
    frame = np.zeros((H, W, 3), np.uint8)
    r = reader.read(frame, skeleton(), 1.0)
    assert isinstance(r, FaceReading)
    assert r.yaw == pytest.approx(12, abs=0.5) and r.pitch == pytest.approx(4, abs=0.5)
    assert (r.blink_left, r.blink_right, r.mouth_open) == pytest.approx((0.1, 0.2, 0.3))


def test_after_the_first_look_the_face_is_followed_from_its_own_points(tmp_path):
    looks = FakeLooks(a_found_face())
    reader = reader_with(looks, tmp_path)
    frame = np.zeros((H, W, 3), np.uint8)
    reader.read(frame, skeleton(), 1.0)
    first_looks = len(looks.asked)
    reader.read(frame, skeleton(), 1.03)
    reader.read(frame, skeleton(), 1.06)
    # One look a frame once the face is being followed, and from the same place.
    assert len(looks.asked) == first_looks + 2
    assert looks.asked[-1] is looks.asked[-2]


def test_a_lost_face_is_looked_for_again_where_the_pose_says(tmp_path):
    looks = FakeLooks(a_found_face(), a_found_face(), None, None)
    reader = reader_with(looks, tmp_path)
    frame = np.zeros((H, W, 3), np.uint8)
    assert reader.read(frame, skeleton(), 1.0) is not None
    assert reader.read(frame, skeleton(), 1.03) is None  # gone from both places
    assert reader._region is None  # and nothing is carried over


def test_someone_elses_face_is_not_followed_by_mistake(tmp_path):
    """The live view can change whom it follows. The region carried over from
    the last person must not be used on the next."""
    looks = FakeLooks(a_found_face())
    reader = reader_with(looks, tmp_path)
    frame = np.zeros((H, W, 3), np.uint8)
    reader.read(frame, skeleton(), 1.0)
    elsewhere = skeleton(centre=(0.3, 0.6))
    reader.read(frame, elsewhere, 1.03)
    expected = region_from_pose(elsewhere, W, H)
    asked = looks.asked[-2] if len(looks.asked) >= 2 else looks.asked[-1]
    assert any(
        abs(r.cx - expected.cx) < 1 and abs(r.cy - expected.cy) < 1 for r in (asked, looks.asked[-1])
    )


def test_a_model_that_breaks_mid_run_switches_itself_off(tmp_path):
    reader = reader_with(FakeLooks(RuntimeError("boom")), tmp_path)
    frame = np.zeros((H, W, 3), np.uint8)
    assert reader.read(frame, skeleton(), 1.0) is None
    assert not reader.ready and reader._failed
    assert reader.read(frame, skeleton(), 1.03) is None  # and stays off


def test_no_face_points_from_the_pose_means_nothing_to_read(tmp_path):
    looks = FakeLooks(a_found_face())
    reader = reader_with(looks, tmp_path)
    frame = np.zeros((H, W, 3), np.uint8)
    assert reader.read(frame, skeleton(hide=(0, 1, 2, 3, 4)), 1.0) is None
    assert looks.asked == []


def test_a_face_has_to_be_found_again_where_its_own_points_say_it_is(tmp_path):
    """On a face the model cannot really read, the points it draws do not hold
    together: looking again around them finds nothing. That is no reading, not
    a shaky one."""
    looks = FakeLooks(a_found_face(), None)
    reader = reader_with(looks, tmp_path)
    frame = np.zeros((H, W, 3), np.uint8)
    assert reader.read(frame, skeleton(), 1.0) is None
    assert len(looks.asked) == 2 and reader._region is None


def test_a_face_turned_too_far_is_left_to_the_five_points(tmp_path):
    frame = np.zeros((H, W, 3), np.uint8)
    for yaw in (face.MAX_TURN + 6, -face.MAX_TURN - 6):
        reader = reader_with(FakeLooks(a_found_face(yaw=yaw)), tmp_path)
        assert reader.read(frame, skeleton(), 1.0) is None
        assert reader._region is None
    reader = reader_with(FakeLooks(a_found_face(yaw=face.MAX_TURN - 6)), tmp_path)
    assert reader.read(frame, skeleton(), 1.0) is not None


def test_after_finding_nothing_the_reader_waits_before_looking_again(tmp_path):
    """Someone turned away from the camera for a minute must not cost two
    looks a frame for that whole minute."""
    looks = FakeLooks(None)
    reader = reader_with(looks, tmp_path)
    frame = np.zeros((H, W, 3), np.uint8)
    t = 10.0
    while t < 11.0:  # thirty looks in a second
        assert reader.read(frame, skeleton(), t) is None
        t += 1 / 30
    assert 3 <= len(looks.asked) <= 5  # about four tries, not thirty
    # A clock set back must not leave the reader waiting for ever.
    before = len(looks.asked)
    reader.read(frame, skeleton(), 2.0)
    assert len(looks.asked) == before + 1


def test_a_face_that_comes_back_is_picked_up_within_the_wait(tmp_path):
    looks = FakeLooks(None, None, a_found_face())
    reader = reader_with(looks, tmp_path)
    frame = np.zeros((H, W, 3), np.uint8)
    assert reader.read(frame, skeleton(), 5.0) is None
    assert reader.read(frame, skeleton(), 5.0 + face.RETRY_AFTER_S / 2) is None  # still waiting
    assert reader.read(frame, skeleton(), 5.0 + face.RETRY_AFTER_S) is None  # tried, still nothing
    assert reader.read(frame, skeleton(), 5.0 + 2 * face.RETRY_AFTER_S) is not None

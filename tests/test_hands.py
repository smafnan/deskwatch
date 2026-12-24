"""Hands: which sign a hand is making, and where the model is shown the hand.
Checked on made-up hands; the hand model itself is never loaded here."""

from __future__ import annotations

import math

import numpy as np
import pytest

from deskwatch import hands
from deskwatch.face import Region
from deskwatch.hands import (
    HandReader,
    finger_bend,
    finger_state,
    guess_region,
    read_gesture,
    region_from_hand,
    thumb_state,
)

from .test_signals import ASPECT, skeleton

W, H = 1280, 720

# -- a made-up hand --------------------------------------------------------------
# Built with the fingers pointing up: x across the palm, y UP, z out of the
# palm towards the camera. One unit is about the length of the palm.

FINGER_X = {"index": -0.2, "middle": 0.0, "ring": 0.2, "pinky": 0.4}
FINGER_AT = {"index": hands.INDEX, "middle": hands.MIDDLE, "ring": hands.RING, "pinky": hands.PINKY}
FIST = {"index": "curled", "middle": "curled", "ring": "curled", "pinky": "curled"}


def finger_points(x: float, state: str):
    base = (x, 1.0, 0.0)
    if state == "straight":
        return base, (x, 1.35, 0.0), (x, 1.6, 0.0), (x, 1.85, 0.0)
    if state == "curled":
        return base, (x, 1.35, 0.05), (x, 1.35, 0.35), (x, 1.05, 0.4)
    if state == "half":  # the loose curve of a hand at rest
        return base, (x, 1.35, 0.0), (x, 1.6, 0.2), (x, 1.7, 0.45)
    raise ValueError(state)


def make_hand(
    index="straight", middle="straight", ring="straight", pinky="straight", thumb="out", turn=0.0
):
    """21 points in space and the same hand as it lies in a picture.

    `turn` turns the whole hand in the picture, in degrees: 0 leaves the
    fingers pointing up, -90 lays them over to the picture's right, 180 points
    them down.
    """
    pts = np.zeros((21, 3))
    if thumb == "out":
        pts[1:5] = [(-0.25, 0.2, 0.0), (-0.55, 0.35, 0.0), (-0.85, 0.4, 0.0), (-1.15, 0.45, 0.0)]
    elif thumb == "in":
        pts[1:5] = [(-0.25, 0.2, 0.0), (-0.4, 0.45, 0.1), (-0.3, 0.65, 0.25), (-0.1, 0.75, 0.3)]
    elif thumb == "between":
        pts[1:5] = [(-0.25, 0.2, 0.0), (-0.5, 0.4, 0.0), (-0.7, 0.6, 0.0), (-0.85, 0.75, 0.0)]
    else:
        raise ValueError(thumb)
    states = {"index": index, "middle": middle, "ring": ring, "pinky": pinky}
    for name, state in states.items():
        pts[list(FINGER_AT[name])] = finger_points(FINGER_X[name], state)
    a = math.radians(turn)
    spin = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    pts = pts @ spin.T
    flat = np.column_stack([pts[:, 0], -pts[:, 1]]) * 100 + (640, 400)  # y grows downwards
    return pts, flat


def sign(**how) -> str | None:
    return read_gesture(*make_hand(**how))


# -- fingers ---------------------------------------------------------------------


def test_a_straight_finger_and_a_curled_one_are_told_apart():
    pts, _ = make_hand(index="straight", middle="curled", ring="half")
    assert finger_bend(pts, hands.INDEX) == pytest.approx(0.0, abs=1e-6)
    assert finger_bend(pts, hands.MIDDLE) > 150
    assert finger_state(pts, hands.INDEX) == "straight"
    assert finger_state(pts, hands.MIDDLE) == "curled"
    assert finger_state(pts, hands.RING) is None  # neither clearly


def test_a_thumb_is_out_in_or_neither():
    assert thumb_state(make_hand(thumb="out")[0]) == "out"
    assert thumb_state(make_hand(thumb="in")[0]) == "in"
    assert thumb_state(make_hand(thumb="between")[0]) is None
    assert thumb_state(np.zeros((21, 3))) is None  # no hand at all


def test_how_big_the_hand_is_makes_no_difference():
    pts, flat = make_hand(ring="curled", pinky="curled")
    assert read_gesture(pts * 0.01, flat * 5) == read_gesture(pts, flat) == "peace_sign"


# -- signs -----------------------------------------------------------------------


def test_each_sign_is_named():
    assert sign() == "open_palm"
    assert sign(ring="curled", pinky="curled") == "peace_sign"
    assert sign(middle="curled", ring="curled") == "rock_sign"
    assert sign(middle="curled", ring="curled", pinky="curled", thumb="in") == "pointing_up"
    # A fist with the thumb stuck out: which way the thumb points decides.
    assert sign(**FIST, turn=-90) == "thumbs_up"
    assert sign(**FIST, turn=90) == "thumbs_down"


def test_every_sign_can_be_made_and_has_a_label_to_show():
    from deskwatch.attention import ACTION_LABELS, GESTURE_LABELS, PAST_LABELS

    made = {
        sign(),
        sign(ring="curled", pinky="curled"),
        sign(middle="curled", ring="curled"),
        sign(middle="curled", ring="curled", pinky="curled", thumb="in"),
        sign(**FIST, turn=-90),
        sign(**FIST, turn=90),
    }
    assert made == set(hands.GESTURES) == set(GESTURE_LABELS)
    for name in hands.GESTURES:
        assert name in ACTION_LABELS and name in PAST_LABELS


def test_a_fist_is_nothing():
    """A hand resting on a mouse is one, all day."""
    assert sign(**FIST, thumb="in") is None
    assert sign(**FIST, thumb="between") is None
    assert sign(**FIST, thumb="in", turn=-90) is None


def test_a_thumb_pointing_sideways_is_neither_up_nor_down():
    assert sign(**FIST, turn=0) is None  # the thumb lies to the picture's left
    assert sign(**FIST, turn=180) is None


def test_a_hand_at_rest_is_nothing():
    """Fingers neither straight nor curled: typing, holding a cup, a mouse."""
    rest = {"index": "half", "middle": "half", "ring": "half", "pinky": "half"}
    for thumb in ("out", "in", "between"):
        for turn in (0, 90, 180, -90):
            assert sign(**rest, thumb=thumb, turn=turn) is None
    assert sign(index="half", ring="curled", pinky="curled") is None  # not quite a peace sign


@pytest.mark.parametrize("turn", [90, 180, -90, 120])
def test_signs_are_only_named_on_a_hand_held_up(turn):
    """Flat hands on a desk have straight fingers too. They point along the
    desk or down the picture, not up."""
    assert sign(turn=turn) is None
    assert sign(ring="curled", pinky="curled", turn=turn) is None
    assert sign(middle="curled", ring="curled", turn=turn) is None
    assert sign(middle="curled", ring="curled", pinky="curled", thumb="in", turn=turn) is None


@pytest.mark.parametrize("turn", [-30, 0, 25])
def test_a_hand_held_up_a_little_askew_still_counts(turn):
    assert sign(turn=turn) == "open_palm"
    assert sign(ring="curled", pinky="curled", turn=turn) == "peace_sign"


def test_an_open_hand_with_the_thumb_folded_in_is_not_an_open_palm():
    assert sign(thumb="in") is None
    assert sign(thumb="between") == "open_palm"  # a relaxed thumb is fine


def test_too_few_points_are_no_sign():
    pts, flat = make_hand()
    assert read_gesture(pts[:10], flat) is None
    assert read_gesture(pts, flat[:10]) is None


# -- where the model is shown the hand --------------------------------------------


def px(kp) -> tuple[float, float]:
    return kp.x * W, kp.y * H


def test_the_first_guess_is_beyond_the_wrist_along_the_forearm():
    kps = skeleton()
    region = guess_region(kps, "left", W, H)
    wrist, elbow = px(kps[9]), px(kps[7])
    # Further from the elbow than the wrist is: the hand is past the wrist.
    assert math.hypot(region.cx - elbow[0], region.cy - elbow[1]) > math.hypot(
        wrist[0] - elbow[0], wrist[1] - elbow[1]
    )
    # And the wrist itself is inside the square.
    assert abs(wrist[0] - region.cx) < region.size / 2
    assert abs(wrist[1] - region.cy) < region.size / 2
    shoulders = math.hypot(px(kps[5])[0] - px(kps[6])[0], px(kps[5])[1] - px(kps[6])[1])
    assert region.size == pytest.approx(hands.GUESS_SIZE * hands.HAND_PER_SHOULDERS * shoulders)


def test_each_wrist_gets_its_own_guess():
    kps = skeleton()
    left, right = guess_region(kps, "left", W, H), guess_region(kps, "right", W, H)
    # The left wrist of someone facing the camera is on the picture's right.
    assert left.cx > right.cx


def test_a_hand_held_up_is_looked_for_above_its_wrist():
    """With the elbow below the wrist the forearm points up, and so do the
    fingers: the model's picture is hardly turned."""
    kps = skeleton()
    elbow = kps[7]
    raised = skeleton(wrists={"left": (elbow.x * ASPECT, elbow.y - 0.2)})
    region = guess_region(raised, "left", W, H)
    assert region.cy < raised[9].y * H
    assert region.angle == pytest.approx(0.0, abs=math.radians(2))


def test_without_an_elbow_the_hand_is_taken_to_be_held_up():
    kps = skeleton(hide=(7,))
    region = guess_region(kps, "left", W, H)
    assert region.angle == pytest.approx(0.0) and region.cy < kps[9].y * H


def test_no_wrist_no_guess():
    assert guess_region(skeleton(hide=(9,)), "left", W, H) is None
    assert guess_region(skeleton(hide=(9,)), "right", W, H) is not None
    assert guess_region([], "left", W, H) is None
    assert guess_region(skeleton(scale=0.002), "left", W, H) is None  # a speck in the distance


def test_a_found_hand_is_followed_around_its_palm():
    _, flat = make_hand()
    region = region_from_hand(flat)
    assert region.angle == pytest.approx(0.0, abs=1e-6)  # fingers already point up
    palm = flat[list(hands.PALM_POINTS)]
    assert abs(region.cx - (palm[:, 0].max() + palm[:, 0].min()) / 2) < 1
    for x, y in flat:  # the whole hand, fingertips included, is inside
        assert abs(x - region.cx) < region.size / 2 and abs(y - region.cy) < region.size / 2


@pytest.mark.parametrize("turn", [-90, 45, 180])
def test_the_region_turns_with_the_hand(turn):
    """Whichever way the hand lies in the frame, the model is shown it with
    the fingers pointing up."""
    _, flat = make_hand(turn=turn)
    region = region_from_hand(flat)
    m = region.to_frame(hands.INPUT_PX)
    back = np.linalg.inv(np.vstack([m, [0, 0, 1]]))
    wrist = back @ np.array([*flat[0], 1.0])
    middle_tip = back @ np.array([*flat[12], 1.0])
    assert middle_tip[1] < wrist[1] - 40  # above the wrist in the model's picture
    assert abs(middle_tip[0] - wrist[0]) < 30  # and straight above it


def test_points_all_in_one_place_are_no_hand_to_follow():
    assert region_from_hand(np.zeros((21, 2))) is None


# -- the reader, without its model -------------------------------------------------


def test_without_the_model_file_the_reader_stays_off(tmp_path):
    reader = HandReader(tmp_path / "gesture_recognizer.task", tmp_path)
    assert reader.load() is False and not reader.ready
    frame = np.zeros((H, W, 3), np.uint8)
    assert reader.read(frame, skeleton(), (0.2, 0.1, 0.8, 0.9)) == ()
    reader.close()


def test_a_model_that_will_not_load_is_not_tried_again(tmp_path):
    model = tmp_path / "gesture_recognizer.task"
    model.write_bytes(b"not a model")
    reader = HandReader(model, tmp_path)
    assert reader.load() is False  # no OpenVINO, or the file is not what it should be
    model.unlink()
    assert reader.load() is False and reader._failed


class FakeLooks:
    """Stands in for the model: there is a hand wherever it is first asked to
    look, and that hand then stays where it is."""

    def __init__(self, found=True, **how):
        self.found = found
        self.how = how
        self.asked: list[Region] = []
        self.hands_at: list[tuple[float, float]] = []

    def __call__(self, frame, region):
        self.asked.append(region)
        if isinstance(self.found, Exception):
            raise self.found
        if not self.found:
            return None
        near = [
            at for at in self.hands_at
            if math.hypot(at[0] - region.cx, at[1] - region.cy) < 0.4 * region.size
        ]  # fmt: skip
        if not near:
            self.hands_at.append((region.cx, region.cy))
        at = near[0] if near else self.hands_at[-1]
        space, flat = make_hand(**self.how)
        placed = flat - flat.mean(axis=0) + at
        return np.column_stack([placed, np.zeros(21)]), space, 0.97


def reader_with(looks, tmp_path):
    reader = HandReader(tmp_path / "gesture_recognizer.task", tmp_path)
    reader._model = object()  # "loaded"
    reader._look = looks
    return reader


FRAME = np.zeros((H, W, 3), np.uint8)


def test_both_hands_are_read_and_each_knows_its_side(tmp_path):
    reader = reader_with(FakeLooks(ring="curled", pinky="curled"), tmp_path)
    found = reader.read(FRAME, skeleton())
    assert [h.side for h in found] == ["left", "right"]
    assert all(h.gesture == "peace_sign" and h.score == 0.97 for h in found)
    assert all(len(h.points) == 21 for h in found)
    # Fractions of the frame, and each on its own side of the picture.
    assert found[0].points[0][0] > found[1].points[0][0]
    assert all(0 <= x <= 1 for h in found for x, _ in h.points)


def test_a_wrist_out_of_view_has_no_hand_looked_for(tmp_path):
    looks = FakeLooks()
    reader = reader_with(looks, tmp_path)
    found = reader.read(FRAME, skeleton(hide=(10,)))
    assert [h.side for h in found] == ["left"]
    # A hand already being followed is kept while the model still sees it...
    assert [h.side for h in reader.read(FRAME, skeleton(hide=(9, 10)))] == ["left"]
    # ...but with nothing being followed and no wrist, there is nowhere to look.
    reader.reset()
    assert reader.read(FRAME, skeleton(hide=(9, 10))) == ()


def test_after_the_first_look_a_hand_is_followed_from_its_own_points(tmp_path):
    looks = FakeLooks()
    reader = reader_with(looks, tmp_path)
    kps = skeleton(hide=(10,))
    reader.read(FRAME, kps)
    first = len(looks.asked)
    reader.read(FRAME, kps)
    reader.read(FRAME, kps)
    assert len(looks.asked) == first + 2  # one look a frame once it is followed
    assert looks.asked[-1] is looks.asked[-2]  # and from exactly the same place


def test_no_hand_there_is_no_hand_reported(tmp_path):
    reader = reader_with(FakeLooks(found=False), tmp_path)
    assert reader.read(FRAME, skeleton()) == ()
    assert reader._regions == {"left": None, "right": None}


def test_one_hand_reached_from_both_wrists_is_reported_once(tmp_path):
    """Hands held together: both wrists lead to the same place."""
    together = skeleton(wrists={"left": (0.92, 0.6), "right": (0.9, 0.6)})
    reader = reader_with(FakeLooks(), tmp_path)
    assert len(reader.read(FRAME, together)) == 1


def test_a_followed_hand_far_from_its_wrist_is_let_go(tmp_path):
    looks = FakeLooks()
    reader = reader_with(looks, tmp_path)
    reader.read(FRAME, skeleton(hide=(10,)))
    carried = reader._regions["left"]
    # The wrist is now somewhere else entirely: start again from there.
    moved = skeleton(hide=(10,), wrists={"left": (0.3, 0.2)})
    reader.read(FRAME, moved)
    assert reader._regions["left"] is not carried
    assert abs(reader._regions["left"].cx - 0.3 / ASPECT * W) < 250


def test_a_model_that_breaks_mid_run_switches_itself_off(tmp_path):
    reader = reader_with(FakeLooks(found=RuntimeError("boom")), tmp_path)
    assert reader.read(FRAME, skeleton()) == ()
    assert not reader.ready and reader._failed
    assert reader.read(FRAME, skeleton()) == ()

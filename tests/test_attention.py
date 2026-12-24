"""Looks, actions and focus over time, driven frame by frame."""

from __future__ import annotations

import pytest

from deskwatch.attention import (
    ABSENT_AFTER_S,
    ACTION_TRACK,
    EYES_CLOSED,
    GAZE_SETTLE_S,
    GAZE_TRACK,
    GLANCE_S,
    HAND_AT_FACE,
    PHONE,
    TALKING,
    YAWNING,
    Attention,
    Gaze,
    Run,
    focus_stats,
)
from deskwatch.face import FaceReading
from deskwatch.signals import Body, Hand, Head

FPS = 10
DT = 1 / FPS


def body(yaw=0.0, pitch=0.0, *, view="front", width=0.3, at_face=False, raised=0):
    hands = []
    if at_face:
        hands.append(Hand("right", 0.5, 0.4, True, False))
    hands += [Hand("left", 0.5, 0.1, False, True)] * raised
    head = Head(yaw, pitch if view == "front" else None, 0.0, view, 0.9)
    return Body(head, tuple(hands), width, 0.0, 0.8)


class Clock:
    """Feeds an Attention at ten frames a second."""

    def __init__(self):
        self.att = Attention()
        self.t = 1000.0
        self.last = None

    def run(self, seconds, body_=None, **kw):
        for _ in range(round(seconds * FPS)):
            self.last = self.att.update(self.t, body_, **kw)
            self.t += DT
        return self.last

    def settle(self):
        """Sit facing the camera long enough for the usual direction to be learnt,
        and for a few seconds of looking elsewhere not to be taken for it."""
        return self.run(20, body())


def kinds(runs, track=GAZE_TRACK):
    return [r.kind for r in runs if r.track == track]


# -- looking --------------------------------------------------------------------


def test_someone_facing_the_camera_is_on_the_screen():
    c = Clock()
    m = c.settle()
    assert m.gaze is Gaze.SCREEN
    assert m.calibrated
    assert m.yaw == pytest.approx(0, abs=0.5)


def test_the_usual_direction_is_learnt_not_assumed():
    # A camera off to one side: this person's "straight ahead" reads as 25 degrees.
    c = Clock()
    m = c.run(2, body(yaw=25, pitch=10))
    assert m.gaze is Gaze.SCREEN
    assert m.yaw == pytest.approx(0, abs=1)
    m = c.run(1, body(yaw=0, pitch=10))  # 25 degrees to their right of usual
    assert m.gaze is Gaze.RIGHT


@pytest.mark.parametrize(
    "yaw,pitch,expected",
    [
        (30, 0, Gaze.LEFT),
        (-30, 0, Gaze.RIGHT),
        (0, 25, Gaze.DOWN),
        (0, -25, Gaze.UP),
        (70, 0, Gaze.TURNED),
    ],
)
def test_each_direction_is_named(yaw, pitch, expected):
    c = Clock()
    c.settle()
    assert c.run(1, body(yaw, pitch)).gaze is expected


def test_a_look_has_to_hold_before_it_is_believed():
    c = Clock()
    c.settle()
    assert c.run(GAZE_SETTLE_S - 0.1, body(yaw=30)).gaze is Gaze.SCREEN
    assert c.run(0.3, body(yaw=30)).gaze is Gaze.LEFT


def test_one_wild_frame_is_not_a_look():
    c = Clock()
    c.settle()
    c.run(DT, body(yaw=45))
    assert c.run(1, body()).gaze is Gaze.SCREEN
    assert c.att.drain() == []


def test_a_look_starts_when_the_head_turned_not_when_it_was_believed():
    c = Clock()
    c.settle()
    turned_at = c.t
    c.run(2, body(yaw=30))
    c.run(1, body())
    looks = [r for r in c.att.drain() if r.kind == "left"]
    assert len(looks) == 1
    # A frame or two late at most: the three-frame median has to agree first.
    assert looks[0].start == pytest.approx(turned_at, abs=2 * DT + 0.01)
    assert looks[0].duration == pytest.approx(2.0, abs=0.35)


def test_a_head_at_the_edge_does_not_flip_back_and_forth():
    c = Clock()
    c.settle()
    c.run(1, body(yaw=22))  # past the edge: a look
    m = c.run(1, body(yaw=16))  # back inside the edge but not past the way out
    assert m.gaze is Gaze.LEFT
    assert c.run(1, body(yaw=8)).gaze is Gaze.SCREEN


def test_a_profile_or_the_back_of_a_head_is_turned_away():
    c = Clock()
    c.settle()
    assert c.run(1, body(view="profile")).gaze is Gaze.TURNED
    assert c.run(1, body(view="back")).gaze is Gaze.TURNED


def test_a_person_with_no_readable_head_is_unseen_not_absent():
    c = Clock()
    c.settle()
    assert c.run(1, Body(None, (), 0.3, 0.0, None)).gaze is Gaze.UNSEEN


def test_a_long_look_away_does_not_move_the_usual_direction():
    c = Clock()
    c.run(600, body())  # ten minutes of work
    c.run(300, body(yaw=40))  # five minutes looking out of the window
    assert c.last.gaze is Gaze.LEFT, "it was a look away to the end"
    assert c.run(1, body()).gaze is Gaze.SCREEN
    assert c.att.baseline.yaw == pytest.approx(0, abs=0.5)


def test_sitting_down_while_glancing_aside_does_not_fix_that_as_the_screen():
    """The first second sets the usual direction. Someone who sits down looking
    at the door must not be "looking right" at their own screen all day."""
    c = Clock()
    c.run(1, body(yaw=35))  # still looking at the door
    m = c.run(5, body())  # and now at the screen, where they stay
    assert m.gaze is Gaze.SCREEN
    assert m.yaw == pytest.approx(0, abs=2)
    assert c.run(1, body(yaw=35)).gaze is Gaze.LEFT, "the door is the look away"


def test_early_on_whichever_way_you_face_for_longest_is_the_screen():
    c = Clock()
    c.run(5, body())
    m = c.run(60, body(yaw=40))  # turned to the second monitor and stayed
    assert m.gaze is Gaze.SCREEN
    assert c.att.baseline.yaw == pytest.approx(40, abs=1)


def test_an_equal_look_away_early_on_changes_nothing():
    c = Clock()
    c.run(5, body())
    assert c.run(5, body(yaw=40)).gaze is Gaze.LEFT
    assert c.run(2, body()).gaze is Gaze.SCREEN
    assert c.att.baseline.yaw == pytest.approx(0, abs=0.5)


def test_coming_back_after_stepping_out_keeps_the_usual_direction():
    c = Clock()
    c.run(30, body(yaw=25))  # a camera off to one side
    c.run(60, None)  # out of the room
    assert c.run(1, body(yaw=25)).gaze is Gaze.SCREEN
    assert c.run(1, body(yaw=-5)).gaze is Gaze.RIGHT


def test_the_usual_direction_follows_a_slow_drift():
    c = Clock()
    c.settle()
    for step in range(60):  # ten degrees over ten minutes
        c.run(10, body(yaw=step / 6))
    assert c.last.gaze is Gaze.SCREEN
    assert c.att.baseline.yaw > 7


def test_recentre_learns_the_direction_again():
    c = Clock()
    c.settle()
    assert c.run(1, body(yaw=30)).gaze is Gaze.LEFT
    c.att.recentre()
    assert c.run(2, body(yaw=30)).gaze is Gaze.SCREEN


# -- presence -------------------------------------------------------------------


def test_a_missed_frame_is_not_someone_leaving():
    c = Clock()
    c.settle()
    assert c.run(ABSENT_AFTER_S - 0.3, None).gaze is Gaze.SCREEN
    assert c.run(1, body()).gaze is Gaze.SCREEN
    assert c.att.drain() == []


def test_leaving_is_timed_from_the_last_frame_they_were_in():
    c = Clock()
    c.settle()
    last_seen = c.t - DT
    c.run(5, None)
    assert c.last.gaze is Gaze.ABSENT
    runs = c.att.drain()
    assert kinds(runs) == ["screen"]
    assert runs[0].end == pytest.approx(last_seen, abs=0.01)
    assert c.last.gaze_since == pytest.approx(last_seen, abs=0.01)


def test_nobody_from_the_start_is_absent():
    c = Clock()
    assert c.run(1, None).gaze is Gaze.ABSENT


# -- every second belongs to one run ---------------------------------------------


def test_the_looking_runs_tile_the_time_with_no_gaps_or_overlaps():
    c = Clock()
    began = c.t
    c.settle()
    c.run(3, body(yaw=30))
    c.run(2, body())
    c.run(4, None)
    c.run(2, body(pitch=25))
    c.run(1, body())
    c.att.stop(c.t)
    runs = sorted((r for r in c.att.drain() if r.track == GAZE_TRACK), key=lambda r: r.start)
    assert runs[0].start == pytest.approx(began)
    assert runs[-1].end == pytest.approx(c.t)
    for a, b in zip(runs, runs[1:], strict=False):
        assert a.end == pytest.approx(b.start)
    assert kinds(runs) == ["screen", "left", "screen", "absent", "down", "screen"]


def test_stopping_closes_what_was_in_progress():
    c = Clock()
    c.settle()
    c.run(1, body(), held=("phone",))
    c.att.stop(c.t)
    runs = c.att.drain()
    assert kinds(runs) == ["screen"]
    assert kinds(runs, ACTION_TRACK) == [PHONE]
    assert all(r.end == pytest.approx(c.t) for r in runs)
    # and nothing is carried into the next start
    assert c.run(1, None).gaze is Gaze.ABSENT
    assert c.last.actions == ()


# -- actions --------------------------------------------------------------------


def test_a_phone_in_hand_is_on_at_once_and_survives_a_missed_look():
    c = Clock()
    c.settle()
    assert PHONE in c.run(DT, body(), held=("phone",)).actions
    assert PHONE in c.run(2.0, body()).actions  # the object model missed it twice
    assert PHONE not in c.run(1.0, body()).actions


def test_a_phone_run_ends_when_the_phone_was_last_seen():
    c = Clock()
    c.settle()
    start = c.t
    c.run(4, body(), held=("phone",))
    last_seen = c.t - DT
    c.run(5, body())
    phone = [r for r in c.att.drain() if r.kind == PHONE]
    assert len(phone) == 1
    assert phone[0].start == pytest.approx(start)
    assert phone[0].end == pytest.approx(last_seen)


def test_a_hand_at_the_face_needs_a_moment():
    c = Clock()
    c.settle()
    assert HAND_AT_FACE not in c.run(0.3, body(at_face=True)).actions
    assert HAND_AT_FACE in c.run(0.5, body(at_face=True)).actions


def test_a_phone_at_the_ear_is_a_phone_not_a_hand_at_the_face():
    c = Clock()
    c.settle()
    m = c.run(2, body(at_face=True), held=("phone",))
    assert m.actions == (PHONE,)


def test_arms_up_standing_drinking_and_leaning_in():
    c = Clock()
    c.settle()
    assert "arms_up" in c.run(1, body(raised=2)).actions
    assert "standing" in c.run(1.5, body(), posture="standing").actions
    assert "drinking" in c.run(DT, body(), at_face=("cup",)).actions
    assert "leaning_in" in c.run(2, body(width=0.3 * 1.3)).actions


def test_actions_stop_when_the_person_leaves():
    c = Clock()
    c.settle()
    c.run(2, body(raised=2))
    assert c.run(3, None).actions == ()


def test_movement_rises_when_the_body_moves_and_settles_when_it_stops():
    c = Clock()
    still = [(0.5, 0.5), (0.6, 0.5)]
    c.run(1, body(), points=still)
    assert c.last.movement < 0.05
    for i in range(10):
        c.run(DT, body(), points=[(0.5 + 0.1 * (i % 2), 0.5), (0.6 + 0.1 * (i % 2), 0.5)])
    assert c.last.movement > 0.5
    assert c.run(3, body(), points=still).movement < 0.05


# -- focus ----------------------------------------------------------------------


def test_focus_runs_from_when_they_faced_the_screen():
    c = Clock()
    start = c.t
    m = c.run(10, body())
    assert m.focus_since == pytest.approx(start)


def test_a_glance_does_not_break_focus_but_a_long_look_does():
    c = Clock()
    start = c.t
    c.settle()
    c.run(GLANCE_S - 1, body(yaw=30))
    assert c.run(1, body()).focus_since == pytest.approx(start)
    c.run(GLANCE_S + 1, body(yaw=30))
    assert c.last.focus_since is None
    back = c.t
    assert c.run(1, body()).focus_since == pytest.approx(back, abs=GAZE_SETTLE_S + 0.2)


def test_a_phone_breaks_focus_at_once_and_focus_restarts_when_it_goes_down():
    c = Clock()
    c.settle()
    assert c.run(DT, body(), held=("phone",)).focus_since is None
    c.run(5, body())  # the phone latch lets go after 2.5 s
    assert c.last.focus_since is not None
    assert c.last.focus_since > c.t - 3.5


def test_leaving_breaks_focus():
    c = Clock()
    c.settle()
    assert c.run(2, None).focus_since is None


# -- deleting -------------------------------------------------------------------


def test_forget_drops_finished_runs_inside_the_span_and_restarts_what_is_open():
    c = Clock()
    c.settle()
    c.run(2, body(yaw=30))
    c.run(2, body())  # the screen run that is still open began here
    cut_from, now = c.t - 3, c.t
    c.att.forget(cut_from, now + 60, now)
    assert c.att.drain() == [] or all(r.end <= cut_from for r in c.att.drain())
    c.att.stop(now + 1)
    after = c.att.drain()
    assert all(r.start >= now for r in after)


# -- adding it up -----------------------------------------------------------------


def g(kind, a, b):
    return Run(GAZE_TRACK, kind, a, b)


def test_focus_stats_join_across_a_glance():
    runs = [g("screen", 0, 100), g("left", 100, 102), g("screen", 102, 200)]
    s = focus_stats(runs, 0, 200)
    assert s.watched_s == 200
    # One stretch, glance and all: a forgiven glance is part of the focus.
    assert s.focused_s == 200
    assert s.longest_focus_s == 200
    assert s.look_aways == 0


def test_focus_stats_break_on_a_long_look():
    runs = [g("screen", 0, 100), g("down", 100, 110), g("screen", 110, 150)]
    s = focus_stats(runs, 0, 150)
    assert s.focused_s == 140
    assert s.longest_focus_s == 100
    assert s.look_aways == 1


def test_two_short_looks_in_a_row_add_up_to_a_long_one():
    runs = [g("screen", 0, 50), g("left", 50, 52), g("down", 52, 54), g("screen", 54, 80)]
    s = focus_stats(runs, 0, 80)
    assert s.longest_focus_s == 50
    assert s.look_aways == 1


def test_leaving_breaks_focus_but_is_not_a_look_away():
    runs = [g("screen", 0, 60), g("absent", 60, 61), g("screen", 61, 100)]
    s = focus_stats(runs, 0, 100)
    assert s.watched_s == 99
    assert s.longest_focus_s == 60
    assert s.look_aways == 0


def test_a_phone_is_cut_out_of_focus_and_counted():
    runs = [g("screen", 0, 100), Run(ACTION_TRACK, PHONE, 40, 50)]
    s = focus_stats(runs, 0, 100)
    assert s.focused_s == 90
    assert s.longest_focus_s == 50
    assert s.phone_pickups == 1
    assert s.phone_s == 10


def test_runs_are_clipped_to_the_span_asked_for():
    runs = [g("screen", 0, 1000), Run(ACTION_TRACK, PHONE, 0, 1000)]
    s = focus_stats(runs, 100, 200)
    assert s.watched_s == 100
    assert s.phone_s == 100
    assert s.focused_s == 0


def test_no_runs_is_all_zeros():
    s = focus_stats([], 0, 100)
    assert (s.watched_s, s.focused_s, s.look_aways, s.focus_share) == (0, 0, 0, 0.0)


def test_focus_is_never_carried_across_time_nothing_was_watched():
    """Found on a real day: two sittings an hour apart read as one long stretch
    of focus, and "focused" came out longer than the time anyone was in view."""
    runs = [
        Run(GAZE_TRACK, "screen", 0, 100),
        # DeskWatch paused or not running from 100 to 3700: no runs at all.
        Run(GAZE_TRACK, "screen", 3700, 3760),
    ]
    s = focus_stats(runs, 0, 4000)
    assert s.watched_s == 160
    assert s.focused_s == 160
    assert s.longest_focus_s == 100
    assert s.look_aways == 0
    assert s.focus_share <= 1.0


def test_a_hole_in_the_record_is_not_a_forgiven_glance():
    runs = [
        Run(GAZE_TRACK, "screen", 0, 50),
        Run(GAZE_TRACK, "left", 50, 51),
        # A hole of 30 s, then back facing the screen.
        Run(GAZE_TRACK, "screen", 81, 131),
    ]
    s = focus_stats(runs, 0, 200)
    assert s.focused_s == 100
    assert s.longest_focus_s == 50



# -- with the face model: eyes, blinks, mouth, gestures -------------------------


def face(yaw=0.0, pitch=0.0, eye_yaw=0.0, eye_pitch=0.0, blink=0.05, mouth=0.02):
    return FaceReading(yaw, pitch, 0.0, eye_yaw, eye_pitch, blink, blink, mouth)


def test_eyes_alone_can_look_away_while_the_head_stays_still():
    c = Clock()
    c.run(20, body(), face=face())
    assert c.last.gaze is Gaze.SCREEN and c.last.eyes and c.last.calibrated
    # The head has not moved a degree; the eyes have gone to the other screen.
    m = c.run(1, body(), face=face(eye_yaw=28))
    assert m.gaze is Gaze.LEFT
    assert m.yaw == pytest.approx(28, abs=2)
    assert c.run(1, body(), face=face(eye_yaw=-28)).gaze is Gaze.RIGHT
    assert c.run(1, body(), face=face(eye_pitch=22)).gaze is Gaze.DOWN


def test_head_and_eyes_add_up_and_can_cancel():
    c = Clock()
    c.run(20, body(), face=face())
    # Head turned left, eyes still on the screen: not a look away.
    assert c.run(1, body(yaw=25), face=face(yaw=25, eye_yaw=-22)).gaze is Gaze.SCREEN
    # A little of each, the same way: together they are.
    assert c.run(1, body(yaw=12), face=face(yaw=12, eye_yaw=12)).gaze is Gaze.LEFT


@pytest.mark.parametrize("yaw,expected", [(30, Gaze.LEFT), (-30, Gaze.RIGHT)])
def test_left_is_left_whichever_instrument_measured_it(yaw, expected):
    with_points, with_face = Clock(), Clock()
    with_points.settle()
    with_face.run(20, body(), face=face())
    assert with_points.run(1, body(yaw)).gaze is expected
    assert with_face.run(1, body(yaw), face=face(yaw=yaw)).gaze is expected


def test_each_instrument_is_compared_with_its_own_usual_direction():
    """The face model and the five points do not agree to the degree. Here the
    face model reads everything 15 degrees further left than the points do;
    neither is a look away, and neither becomes one when the other drops out."""
    c = Clock()
    c.run(20, body(yaw=0), face=face(yaw=15))
    assert c.last.gaze is Gaze.SCREEN
    m = c.run(2, body(yaw=0))  # the face model loses the face
    assert m.gaze is Gaze.SCREEN and not m.eyes and m.calibrated
    assert m.yaw == pytest.approx(0, abs=1)
    m = c.run(2, body(yaw=0), face=face(yaw=15))  # and finds it again
    assert m.gaze is Gaze.SCREEN and m.eyes
    assert kinds(c.att.drain()) == [], "the screen run was never interrupted"


def test_setting_the_direction_by_hand_resets_both_instruments():
    c = Clock()
    c.run(20, body(), face=face())
    c.att.recentre()
    m = c.run(2, body(yaw=30), face=face(yaw=30))
    assert m.gaze is Gaze.SCREEN, "where they face now is the screen"


def test_blinks_are_counted_and_do_not_move_the_gaze():
    c = Clock()
    c.run(20, body(), face=face(eye_yaw=5))
    for _ in range(4):
        c.run(0.2, body(), face=face(eye_yaw=-40, blink=0.9))  # shut: direction is noise
        m = c.run(2, body(), face=face(eye_yaw=5))
    assert m.blinks == 4
    assert m.gaze is Gaze.SCREEN
    assert EYES_CLOSED not in m.actions
    assert kinds(c.att.drain()) == []


def test_blinks_are_forgotten_after_a_minute_and_unknown_without_a_face():
    c = Clock()
    c.run(5, body(), face=face())
    c.run(0.2, body(), face=face(blink=0.9))
    assert c.run(1, body(), face=face()).blinks == 1
    assert c.run(61, body(), face=face()).blinks == 0
    assert c.run(1, body()).blinks is None


def test_eyes_shut_for_longer_than_a_blink_are_eyes_closed():
    c = Clock()
    c.run(20, body(), face=face())
    m = c.run(3, body(), face=face(blink=0.95))
    assert EYES_CLOSED in m.actions
    m = c.run(1, body(), face=face())
    assert EYES_CLOSED not in m.actions and m.blinks == 0, "that was not a blink"
    runs = [r for r in c.att.drain() if r.kind == EYES_CLOSED]
    assert len(runs) == 1 and runs[0].duration == pytest.approx(3, abs=0.4)


def test_a_wink_is_not_eyes_closed():
    c = Clock()
    c.run(20, body(), face=face())
    wink = FaceReading(0, 0, 0, 0, 0, 0.95, 0.05, 0.02)
    assert EYES_CLOSED not in c.run(3, body(), face=wink).actions


def test_lowered_lids_while_looking_down_are_not_eyes_closed():
    c = Clock()
    c.run(20, body(), face=face())
    m = c.run(4, body(pitch=25), face=face(pitch=25, blink=0.8))
    assert m.gaze is Gaze.DOWN
    assert EYES_CLOSED not in m.actions


def test_a_moving_mouth_is_talking_and_a_still_one_is_not():
    c = Clock()
    c.run(20, body(), face=face())
    for i in range(40):  # four seconds of speech
        m = c.run(DT, body(), face=face(mouth=0.05 + 0.18 * (i % 3 == 0)))
    assert TALKING in m.actions and YAWNING not in m.actions
    m = c.run(4, body(), face=face(mouth=0.03))
    assert TALKING not in m.actions
    talked = [r for r in c.att.drain() if r.kind == TALKING]
    assert len(talked) == 1, "pauses between words do not make a dozen runs"


def test_a_mouth_held_wide_open_is_a_yawn_not_talk():
    c = Clock()
    c.run(20, body(), face=face())
    c.run(0.5, body(), face=face(mouth=0.4))
    m = c.run(2.5, body(), face=face(mouth=0.8))
    assert YAWNING in m.actions and TALKING not in m.actions
    c.run(2, body(), face=face())
    assert [r.kind for r in c.att.drain() if r.kind in (YAWNING, TALKING)] == [YAWNING]


def test_a_gesture_held_for_a_moment_is_recorded():
    c = Clock()
    c.settle()
    assert "thumbs_up" not in c.run(0.2, body(), gestures=("thumbs_up",)).actions
    m = c.run(2, body(), gestures=("thumbs_up",))
    assert "thumbs_up" in m.actions
    c.run(2, body())
    runs = [r for r in c.att.drain() if r.kind == "thumbs_up"]
    assert len(runs) == 1 and runs[0].track == ACTION_TRACK
    assert runs[0].duration == pytest.approx(2.2, abs=0.4)


def test_nothing_from_the_face_outlives_the_person_leaving():
    c = Clock()
    c.run(20, body(), face=face())
    c.run(3, body(), face=face(blink=0.95), gestures=("open_palm",))
    m = c.run(3, None, face=face(blink=0.95), gestures=("open_palm",))
    assert m.gaze is Gaze.ABSENT
    assert m.actions == () and m.blinks is None and not m.eyes


def test_every_action_has_a_wait_and_two_labels():
    from deskwatch.attention import ACTION_LABELS, ACTION_WAITS, PAST_LABELS

    assert set(ACTION_WAITS) == set(ACTION_LABELS)
    assert set(ACTION_LABELS) <= set(PAST_LABELS)

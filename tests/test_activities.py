"""The activity fusion rules: zone + posture + objects + motion -> activity."""

from __future__ import annotations

from deskwatch.activities import (
    Activity,
    DetectedObject,
    Person,
    ZoneKind,
    apply_confidence_floor,
    classify_activity,
    objects_in_hand,
)
from deskwatch.posture import Keypoint as K
from deskwatch.posture import Posture

SLEEP_STILL_S = 300


def person(cx=0.5, cy=0.5, hand=(0.55, 0.55)) -> Person:
    """A person whose wrists are at `hand`, with a known shoulder width."""
    kps = [K(cx, cy - 0.2, 0.9)] * 5
    kps += [K(cx - 0.05, cy - 0.15, 0.9), K(cx + 0.05, cy - 0.15, 0.9)]  # shoulders
    kps += [K(cx - 0.06, cy, 0.9), K(cx + 0.06, cy, 0.9)]                # elbows
    kps += [K(hand[0], hand[1], 0.9), K(hand[0], hand[1], 0.9)]          # wrists
    kps += [K(cx, cy + 0.1, 0.9)] * 6
    return Person(cx - 0.1, cy - 0.25, cx + 0.1, cy + 0.25, 0.9, tuple(kps))


def obj(name, x, y, size=0.03) -> DetectedObject:
    return DetectedObject(name, x - size, y - size, x + size, y + size, 0.6)


def classify(
    zones=(), posture=Posture.SITTING, objects=(), motion=0.0, still=0.0, p=None,
    tv_zone_drawn=False, no_zones_drawn=False,
):
    return apply_confidence_floor(
        classify_activity(
            person=p if p is not None else person(),
            posture=posture,
            posture_confidence=0.8,
            zones=list(zones),
            objects=list(objects),
            motion=motion,
            still_seconds=still,
            tv_zone_drawn=tv_zone_drawn,
            no_zones_drawn=no_zones_drawn,
        )
    )


# --------------------------------------------------------------------------
# The reliable ones
# --------------------------------------------------------------------------


def test_nobody_visible_is_away():
    v = apply_confidence_floor(
        classify_activity(None, Posture.UNKNOWN, 0, [], [], 0, 0)
    )
    assert v.activity is Activity.AWAY


def test_lying_still_in_bed_for_five_minutes_is_sleeping():
    v = classify(zones=[ZoneKind.BED.value], posture=Posture.LYING, still=SLEEP_STILL_S)
    assert v.activity is Activity.SLEEPING
    assert v.confidence >= 0.85


def test_lying_in_bed_but_moving_is_awake_not_asleep():
    v = classify(
        zones=[ZoneKind.BED.value], posture=Posture.LYING, motion=0.1, still=0.0
    )
    assert v.activity is Activity.IN_BED_AWAKE


def test_lying_in_bed_briefly_is_not_yet_sleeping():
    # Two minutes of stillness is a lie-down, not sleep.
    v = classify(zones=[ZoneKind.BED.value], posture=Posture.LYING, still=120)
    assert v.activity is Activity.IN_BED_AWAKE


def test_phone_in_bed_beats_sleeping():
    v = classify(
        zones=[ZoneKind.BED.value],
        posture=Posture.LYING,
        objects=[obj("cell_phone", 0.55, 0.55)],
        still=SLEEP_STILL_S,
    )
    assert v.activity is Activity.ON_PHONE


def test_sitting_at_the_desk_is_at_desk():
    v = classify(zones=[ZoneKind.DESK.value], posture=Posture.SITTING)
    assert v.activity is Activity.AT_DESK


def test_a_visible_keyboard_makes_desk_more_certain():
    bare = classify(zones=[ZoneKind.DESK.value], posture=Posture.SITTING)
    with_kb = classify(
        zones=[ZoneKind.DESK.value],
        posture=Posture.SITTING,
        objects=[obj("keyboard", 0.2, 0.9)],
    )
    assert with_kb.activity is Activity.AT_DESK
    assert with_kb.confidence > bare.confidence


def test_kneeling_on_the_prayer_mat_is_praying():
    v = classify(zones=[ZoneKind.PRAYER.value], posture=Posture.KNEELING)
    assert v.activity is Activity.PRAYING
    assert v.confidence >= 0.8


def test_standing_on_the_prayer_mat_is_still_praying():
    # Prayer cycles through standing, bowing and prostration. All of it counts.
    v = classify(zones=[ZoneKind.PRAYER.value], posture=Posture.STANDING)
    assert v.activity is Activity.PRAYING


def test_standing_in_the_kitchen_is_cooking():
    v = classify(zones=[ZoneKind.KITCHEN.value], posture=Posture.STANDING)
    assert v.activity is Activity.COOKING


# --------------------------------------------------------------------------
# Phone, and the hand-proximity rule
# --------------------------------------------------------------------------


def test_phone_near_the_wrist_counts_as_in_hand():
    p = person(hand=(0.55, 0.55))
    held = objects_in_hand(p, [obj("cell_phone", 0.56, 0.56)])
    assert [o.name for o in held] == ["cell_phone"]


def test_a_phone_across_the_room_is_not_in_your_hand():
    p = person(hand=(0.55, 0.55))
    held = objects_in_hand(p, [obj("cell_phone", 0.95, 0.1)])
    assert held == []


def test_a_phone_on_the_desk_does_not_make_you_on_phone():
    # The phone is visible but nowhere near a hand: you are still at the desk.
    v = classify(
        zones=[ZoneKind.DESK.value],
        posture=Posture.SITTING,
        objects=[obj("cell_phone", 0.95, 0.05)],
    )
    assert v.activity is Activity.AT_DESK


def test_phone_in_hand_beats_being_at_the_desk():
    v = classify(
        zones=[ZoneKind.DESK.value],
        posture=Posture.SITTING,
        objects=[obj("cell_phone", 0.55, 0.55)],
    )
    assert v.activity is Activity.ON_PHONE


# --------------------------------------------------------------------------
# The shakier ones -- they must report low confidence, not fake certainty
# --------------------------------------------------------------------------


def test_couch_without_a_tv_zone_is_a_low_confidence_guess():
    v = classify(zones=[ZoneKind.COUCH.value], posture=Posture.SITTING)
    assert v.activity is Activity.WATCHING_TV
    assert v.confidence <= 0.6, "must admit this is a guess"


def test_eating_is_more_certain_with_crockery_on_the_table():
    bare = classify(zones=[ZoneKind.DINING.value], posture=Posture.SITTING)
    with_bowl = classify(
        zones=[ZoneKind.DINING.value],
        posture=Posture.SITTING,
        objects=[obj("bowl", 0.5, 0.7)],
    )
    assert bare.activity is with_bowl.activity is Activity.EATING
    assert with_bowl.confidence > bare.confidence


def test_moving_hard_in_the_exercise_zone_is_confident_exercise():
    v = classify(
        zones=[ZoneKind.EXERCISE.value], posture=Posture.STANDING, motion=0.2
    )
    assert v.activity is Activity.EXERCISING
    assert v.confidence >= 0.7


def test_moving_hard_with_no_zone_is_a_weak_exercise_guess():
    v = classify(posture=Posture.STANDING, motion=0.2)
    assert v.activity is Activity.EXERCISING
    assert v.confidence < 0.6


def test_standing_around_outside_any_zone_is_moving_about():
    v = classify(posture=Posture.STANDING, motion=0.0)
    assert v.activity is Activity.MOVING_ABOUT


# --------------------------------------------------------------------------
# The confidence floor: never fill a gap with a guess
# --------------------------------------------------------------------------


def test_below_the_floor_becomes_unknown():
    v = classify(posture=Posture.UNKNOWN)
    assert v.activity is Activity.UNKNOWN


def test_away_is_never_downgraded_to_unknown():
    v = apply_confidence_floor(
        classify_activity(None, Posture.UNKNOWN, 0, [], [], 0, 0)
    )
    assert v.activity is Activity.AWAY


def test_every_verdict_explains_itself():
    """The UI shows this. A system that cannot say why is not auditable."""
    for zones, posture in [
        ([ZoneKind.BED.value], Posture.LYING),
        ([ZoneKind.DESK.value], Posture.SITTING),
        ([ZoneKind.PRAYER.value], Posture.KNEELING),
        ([ZoneKind.KITCHEN.value], Posture.STANDING),
        ([], Posture.STANDING),
    ]:
        v = classify(zones=zones, posture=posture)
        assert v.reason and len(v.reason) > 5, (zones, posture)
        assert 0.0 <= v.confidence <= 1.0


# --------------------------------------------------------------------------
# Situations that used to fall through to "moving about" or a guess
# --------------------------------------------------------------------------


def test_standing_still_at_the_desk_is_at_the_desk():
    """A standing desk. It used to be "moving about" for as long as you stood."""
    v = classify([ZoneKind.DESK.value], Posture.STANDING, motion=0.01)
    assert v.activity is Activity.AT_DESK
    assert "standing" in v.reason
    sure = classify(
        [ZoneKind.DESK.value], Posture.STANDING, [obj("laptop", 0.5, 0.6)], motion=0.01
    )
    assert sure.confidence > v.confidence, "a laptop in view makes it surer"


def test_walking_through_the_desk_zone_is_not_at_the_desk():
    v = classify([ZoneKind.DESK.value], Posture.STANDING, motion=0.2)
    assert v.activity is not Activity.AT_DESK


def test_sitting_on_the_bed_is_in_bed_not_moving_about():
    v = classify([ZoneKind.BED.value], Posture.SITTING)
    assert v.activity is Activity.IN_BED_AWAKE
    assert v.reason == "sitting on the bed"


def test_sitting_on_the_bed_with_a_phone_is_still_on_the_phone():
    v = classify([ZoneKind.BED.value], Posture.SITTING, [obj("cell_phone", 0.55, 0.55)])
    assert v.activity is Activity.ON_PHONE


def test_the_couch_without_any_sign_of_a_tv_is_called_a_guess():
    v = classify([ZoneKind.COUCH.value], Posture.SITTING)
    assert v.activity is Activity.WATCHING_TV
    assert v.confidence < 0.5
    assert "guess" in v.reason


def test_a_tv_in_view_or_a_drawn_tv_zone_makes_the_couch_surer():
    guess = classify([ZoneKind.COUCH.value], Posture.SITTING)
    zone = classify([ZoneKind.COUCH.value], Posture.SITTING, tv_zone_drawn=True)
    seen = classify([ZoneKind.COUCH.value], Posture.SITTING, [obj("tv", 0.9, 0.2)])
    assert guess.confidence < zone.confidence < seen.confidence
    assert seen.activity is zone.activity is Activity.WATCHING_TV


def test_lying_still_on_the_couch_for_five_minutes_is_a_nap():
    v = classify([ZoneKind.COUCH.value], Posture.LYING, motion=0.0, still=SLEEP_STILL_S + 1)
    assert v.activity is Activity.SLEEPING
    assert "couch" in v.reason
    awake = classify([ZoneKind.COUCH.value], Posture.LYING, motion=0.0, still=60)
    assert awake.activity is Activity.WATCHING_TV


def test_lying_in_the_exercise_zone_is_exercise():
    v = classify([ZoneKind.EXERCISE.value], Posture.LYING, motion=0.02)
    assert v.activity is Activity.EXERCISING


def test_lying_on_the_floor_elsewhere_is_unknown_and_says_why():
    v = classify([], Posture.LYING)
    assert v.activity is Activity.UNKNOWN
    assert "lying" in v.reason


# --------------------------------------------------------------------------
# No zones drawn at all: a webcam on a desk
# --------------------------------------------------------------------------


def test_sitting_at_a_camera_nobody_drew_zones_for_is_taken_as_the_desk():
    v = classify(no_zones_drawn=True)
    assert v.activity is Activity.AT_DESK
    assert "no zones are drawn" in v.reason, "it says why it assumed a desk"
    with_laptop = classify(no_zones_drawn=True, objects=[obj("laptop", 0.5, 0.8)])
    assert with_laptop.confidence > v.confidence
    drawn = classify(zones=[ZoneKind.DESK.value])
    assert v.confidence < drawn.confidence, "a drawn desk zone is still surer"


def test_the_no_zones_rule_is_off_once_any_zone_is_drawn():
    v = classify(zones=[], no_zones_drawn=False)
    assert v.activity is Activity.MOVING_ABOUT
    assert v.reason == "seated, outside any known zone"


def test_with_no_zones_a_phone_or_standing_up_is_still_what_it_is():
    phone = classify(no_zones_drawn=True, objects=[obj("cell_phone", 0.55, 0.55)])
    assert phone.activity is Activity.ON_PHONE
    standing = classify(no_zones_drawn=True, posture=Posture.STANDING)
    assert standing.activity is Activity.MOVING_ABOUT
    assert classify(no_zones_drawn=True, p=None, posture=Posture.LYING).activity is Activity.UNKNOWN

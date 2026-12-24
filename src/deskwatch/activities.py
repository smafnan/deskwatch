"""Activity taxonomy and the fusion rules that produce one.

The rules are deliberately explainable: every activity is a short, readable
combination of *where you are* (zone), *what your body is doing* (posture),
*what is in your hands* (objects) and *how much you are moving*. When you ask
"why did it say cooking at 19:04?", there is a one-line answer.

Each activity carries a confidence. Anything below the floor becomes UNKNOWN and
lands in its own bucket -- the system never fills a gap with a guess.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

from .posture import Keypoint, Posture, shoulder_width, wrists


class Activity(str, Enum):
    # -- reliably detectable ------------------------------------------------
    AT_DESK = "at_desk"
    SLEEPING = "sleeping"
    IN_BED_AWAKE = "in_bed_awake"
    PRAYING = "praying"
    COOKING = "cooking"
    AWAY = "away"
    # -- detectable, but expect to correct it sometimes ---------------------
    ON_PHONE = "on_phone"
    WATCHING_TV = "watching_tv"
    EATING = "eating"
    EXERCISING = "exercising"
    MOVING_ABOUT = "moving_about"
    # -- honest non-answers -------------------------------------------------
    UNKNOWN = "unknown"
    # -- states of the camera, not of you -----------------------------------
    #: You paused it, or you covered the lens. Never counted against you.
    PAUSED = "paused"
    #: Too dark to see. Not "asleep", not "away" -- just unobserved.
    UNOBSERVED = "unobserved"


#: Human-readable names for the dashboard.
ACTIVITY_LABELS: dict[str, str] = {
    Activity.AT_DESK.value: "At desk",
    Activity.ON_PHONE.value: "On phone",
    Activity.SLEEPING.value: "Sleeping",
    Activity.IN_BED_AWAKE.value: "In bed (awake)",
    Activity.WATCHING_TV.value: "Watching TV",
    Activity.EATING.value: "Eating",
    Activity.PRAYING.value: "Praying",
    Activity.COOKING.value: "Cooking",
    Activity.EXERCISING.value: "Exercising",
    Activity.MOVING_ABOUT.value: "Moving about",
    Activity.AWAY.value: "Away",
    Activity.UNKNOWN.value: "Unknown",
    Activity.PAUSED.value: "Paused",
    Activity.UNOBSERVED.value: "Unobserved (dark)",
}

#: How each activity counts towards your day. THESE ARE DEFAULTS, NOT TRUTHS --
#: they are editable in Settings, and the mapping is applied when a page is
#: drawn, so changing one recolours your whole history.
#:
#: Two deliberate choices worth arguing with:
#:   * SLEEPING is neutral. Sleep is not wasted time.
#:   * AT_DESK is neutral, not productive. The camera CANNOT tell working from
#:     browsing -- they are pixel-identical. Calling desk time "productive"
#:     would be the system's one real lie. Label desk sessions yourself, or turn
#:     on screen tracking, and it becomes productive/wasted honestly.
DEFAULT_MAPPING: dict[str, str] = {
    Activity.AT_DESK.value: "neutral",
    Activity.PRAYING.value: "productive",
    Activity.EXERCISING.value: "productive",
    Activity.COOKING.value: "neutral",
    Activity.EATING.value: "neutral",
    Activity.SLEEPING.value: "neutral",
    Activity.IN_BED_AWAKE.value: "neutral",
    Activity.MOVING_ABOUT.value: "neutral",
    Activity.AWAY.value: "neutral",
    Activity.ON_PHONE.value: "wasted",
    Activity.WATCHING_TV.value: "wasted",
    Activity.UNKNOWN.value: "unknown",
    Activity.PAUSED.value: "unknown",
    Activity.UNOBSERVED.value: "unknown",
}

#: Activities the camera detects well enough to report without hedging. The rest
#: are shown with a "check this" hint in the UI until you have corrected a few.
HIGH_CONFIDENCE_ACTIVITIES = {
    Activity.AWAY.value,
    Activity.SLEEPING.value,
    Activity.AT_DESK.value,
    Activity.PRAYING.value,
    Activity.COOKING.value,
    Activity.IN_BED_AWAKE.value,
}


class ZoneKind(str, Enum):
    """What a drawn polygon means. The user picks this when drawing it."""

    DESK = "desk"
    BED = "bed"
    COUCH = "couch"
    TV = "tv"           # where the television screen is, not where you sit
    KITCHEN = "kitchen"
    PRAYER = "prayer"
    DINING = "dining"
    EXERCISE = "exercise"
    OTHER = "other"


ZONE_LABELS: dict[str, str] = {
    ZoneKind.DESK.value: "Desk",
    ZoneKind.BED.value: "Bed",
    ZoneKind.COUCH.value: "Couch / sofa",
    ZoneKind.TV.value: "TV screen",
    ZoneKind.KITCHEN.value: "Kitchen / counter",
    ZoneKind.PRAYER.value: "Prayer mat",
    ZoneKind.DINING.value: "Dining table",
    ZoneKind.EXERCISE.value: "Exercise area",
    ZoneKind.OTHER.value: "Other",
}

#: COCO classes worth looking for. Everything else is ignored.
OBJECT_CLASSES: dict[int, str] = {
    39: "bottle",
    41: "cup",
    44: "spoon",
    45: "bowl",
    60: "dining_table",
    62: "tv",
    63: "laptop",
    64: "mouse",
    66: "keyboard",
    67: "cell_phone",
    73: "book",
}

HAND_OBJECTS = {"cell_phone", "book", "cup", "bottle", "spoon"}
FOOD_OBJECTS = {"bowl", "spoon", "cup", "bottle"}
DESK_OBJECTS = {"laptop", "keyboard", "mouse"}

#: An object counts as "in your hand" if it is within this multiple of your
#: shoulder width from a wrist. Scale-free, so it works near and far.
HAND_REACH = 1.6

#: Below this, the activity is reported as UNKNOWN rather than guessed.
CONFIDENCE_FLOOR = 0.35

#: Motion energy (0-1) above which the body counts as actively moving.
MOTION_ACTIVE = 0.06
MOTION_STILL = 0.015

#: How long you must lie still in bed before "in bed" becomes "asleep".
SLEEP_STILL_S = 300

# Staying asleep is judged more leniently than falling asleep. Sleeping people
# move: they roll over, pull the blanket up, twitch. If any one of those ended
# "sleeping", every shift would cost a five-minute "in bed (awake)" segment and
# a night would be recorded as dozens of awakenings. So once you are asleep,
# only movement that looks like being awake counts as waking up:
#: ...one stretch of movement longer than this (a roll-over is shorter),
WAKE_SUSTAINED_S = 15
#: ...or this many separate movements
WAKE_EPISODES = 4
#: ...within this long (reading, scrolling, tossing: little and often).
WAKE_WINDOW_S = 300
#: The leniency is for the sleeper's own movement. It applies only while a
#: lying person was seen this recently; movement in a room with nobody lying
#: in it (someone walking in) is never mistaken for a sleeper stirring.
SLEEPER_MEMORY_S = 30
#: The pose model loses people who are lying down under a blanket, sometimes
#: for a long while. Someone who was asleep and can no longer be seen is still
#: asleep as long as nothing moves where they lay -- but only for this long
#: without a single sighting, so that a hold that is wrong (they left unseen)
#: costs half an hour and not a day. NOT TUNED ON REAL FOOTAGE.
SLEEPER_HOLD_MAX_S = 30 * 60
#: Seen up (not lying where they slept) on this many ticks in a row, the
#: sleeper is up, and leaving the frame after that is leaving.
SLEEPER_UP_TICKS = 3


@dataclass(frozen=True)
class DetectedObject:
    name: str
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)


@dataclass(frozen=True)
class Person:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    keypoints: tuple[Keypoint, ...] = ()

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    @property
    def aspect(self) -> float:
        w = max(self.x2 - self.x1, 1e-6)
        return (self.y2 - self.y1) / w


@dataclass(frozen=True)
class Verdict:
    activity: Activity
    confidence: float
    #: Plain-English justification, shown in the UI. This is why the system is
    #: auditable rather than an oracle.
    reason: str


def objects_in_hand(
    person: Person, objects: Sequence[DetectedObject]
) -> list[DetectedObject]:
    """Objects close enough to a wrist to count as held."""
    hands = wrists(person.keypoints)
    if not hands:
        return []
    width = shoulder_width(person.keypoints)
    if not width or width < 1e-4:
        return []
    reach = width * HAND_REACH

    held: list[DetectedObject] = []
    for obj in objects:
        if obj.name not in HAND_OBJECTS:
            continue
        ox, oy = obj.center
        for hand in hands:
            if ((ox - hand.x) ** 2 + (oy - hand.y) ** 2) ** 0.5 <= reach:
                held.append(obj)
                break
    return held


def classify_activity(
    person: Person | None,
    posture: Posture,
    posture_confidence: float,
    zones: Sequence[str],
    objects: Sequence[DetectedObject],
    motion: float,
    still_seconds: float,
    tv_zone_drawn: bool = False,
    no_zones_drawn: bool = False,
) -> Verdict:
    """Fuse the signals into one activity.

    `zones` are the kinds of the zones the person's bbox centre falls inside
    (a point can be in more than one). `motion` is 0-1 frame-difference energy
    measured inside this person's box (see Observer.observe; whole-frame is the
    fallback on the first tick). `still_seconds` is how long they have been
    under MOTION_STILL. `tv_zone_drawn` says a TV zone exists in the room at
    all (it marks the screen, so nobody ever sits inside it). `no_zones_drawn`
    says the user drew no zones whatsoever.
    """
    if person is None:
        return Verdict(Activity.AWAY, 0.95, "nobody visible in frame")

    held = {o.name for o in objects_in_hand(person, objects)}
    visible = {o.name for o in objects}
    zoneset = set(zones)

    # --- Bed: the strongest signal in the whole system. ---------------------
    # Lying down in the bed zone is unambiguous, and stillness separates sleep
    # from lying awake. We never call it sleep just because the lights are off.
    if ZoneKind.BED.value in zoneset and posture is Posture.LYING:
        if "cell_phone" in held:
            return Verdict(Activity.ON_PHONE, 0.8, "lying in bed with a phone in hand")
        if still_seconds >= SLEEP_STILL_S and motion < MOTION_STILL:
            return Verdict(
                Activity.SLEEPING,
                0.9,
                f"lying still in bed for {int(still_seconds // 60)} min",
            )
        return Verdict(Activity.IN_BED_AWAKE, 0.8, "lying in bed, still moving")

    # --- Prayer: zone plus a distinctive posture. --------------------------
    if ZoneKind.PRAYER.value in zoneset:
        if posture in (Posture.KNEELING, Posture.STANDING, Posture.LYING):
            return Verdict(
                Activity.PRAYING,
                0.85 if posture is Posture.KNEELING else 0.7,
                f"on the prayer mat, {posture.value}",
            )
        return Verdict(Activity.PRAYING, 0.55, "on the prayer mat")

    # --- Phone in hand beats almost everything else. -----------------------
    # Wherever you are, if you are holding a phone, that is what you are doing.
    if "cell_phone" in held:
        where = next(iter(zoneset), None)
        return Verdict(
            Activity.ON_PHONE,
            0.7,
            "phone detected in your hand" + (f" ({where})" if where else ""),
        )

    # --- Desk ---------------------------------------------------------------
    if ZoneKind.DESK.value in zoneset and posture in (Posture.SITTING, Posture.UNKNOWN):
        conf = 0.9 if visible & DESK_OBJECTS else 0.75
        return Verdict(
            Activity.AT_DESK,
            conf,
            "seated in the desk zone"
            + (" with a laptop/keyboard visible" if visible & DESK_OBJECTS else ""),
        )
    # A standing desk. Standing still is the point: walking through the desk
    # zone is on its way somewhere else, and falls through to the rules below.
    if (
        ZoneKind.DESK.value in zoneset
        and posture is Posture.STANDING
        and motion < MOTION_ACTIVE
    ):
        conf = 0.75 if visible & DESK_OBJECTS else 0.55
        return Verdict(
            Activity.AT_DESK,
            conf,
            "standing at the desk"
            + (" with a laptop/keyboard visible" if visible & DESK_OBJECTS else ""),
        )

    # --- Kitchen ------------------------------------------------------------
    if ZoneKind.KITCHEN.value in zoneset and posture is Posture.STANDING:
        return Verdict(Activity.COOKING, 0.75, "standing in the kitchen zone")

    # --- Eating -------------------------------------------------------------
    if ZoneKind.DINING.value in zoneset and posture is Posture.SITTING:
        conf = 0.8 if visible & FOOD_OBJECTS else 0.6
        return Verdict(
            Activity.EATING,
            conf,
            "seated at the dining table"
            + (" with food/crockery visible" if visible & FOOD_OBJECTS else ""),
        )
    if held & FOOD_OBJECTS:
        return Verdict(Activity.EATING, 0.55, "food or crockery in hand")

    # --- Couch --------------------------------------------------------------
    # "Sitting on the couch, not on your phone" is really all we can see. It is
    # called TV, and how sure depends on whether there is any sign of one.
    if ZoneKind.COUCH.value in zoneset and posture in (Posture.SITTING, Posture.LYING):
        if (
            posture is Posture.LYING
            and still_seconds >= SLEEP_STILL_S
            and motion < MOTION_STILL
        ):
            return Verdict(
                Activity.SLEEPING,
                0.7,
                f"lying still on the couch for {int(still_seconds // 60)} min",
            )
        if "tv" in visible:
            return Verdict(Activity.WATCHING_TV, 0.7, "settled on the couch, TV in view")
        if tv_zone_drawn:
            return Verdict(
                Activity.WATCHING_TV, 0.6, "settled on the couch (the room has a TV zone)"
            )
        return Verdict(
            Activity.WATCHING_TV,
            0.45,
            "settled on the couch; no TV in view, so this is a guess",
        )

    # --- Exercise -----------------------------------------------------------
    if motion >= MOTION_ACTIVE and posture in (Posture.STANDING, Posture.KNEELING):
        if ZoneKind.EXERCISE.value in zoneset:
            return Verdict(Activity.EXERCISING, 0.8, "moving hard in the exercise zone")
        return Verdict(Activity.EXERCISING, 0.45, "standing and moving a lot")

    if ZoneKind.EXERCISE.value in zoneset and posture is Posture.LYING:
        return Verdict(Activity.EXERCISING, 0.55, "on the floor in the exercise zone")

    # --- On the bed, but not lying down. ------------------------------------
    if ZoneKind.BED.value in zoneset and posture is Posture.SITTING:
        return Verdict(Activity.IN_BED_AWAKE, 0.6, "sitting on the bed")

    # --- No zones drawn at all. ---------------------------------------------
    # A camera nobody drew zones for is almost always a webcam on a desk, and
    # sitting in front of it is taken as being at that desk. It says so, and it
    # is less sure than a drawn desk zone would be. With even one zone drawn
    # this rule is off: then "seated somewhere unmarked" means just that.
    if no_zones_drawn and (
        posture is Posture.SITTING
        or (posture is Posture.UNKNOWN and visible & DESK_OBJECTS)
    ):
        return Verdict(
            Activity.AT_DESK,
            0.7 if visible & DESK_OBJECTS else 0.6,
            "seated in front of the camera"
            + (" with a laptop/keyboard visible" if visible & DESK_OBJECTS else "")
            + " (no zones are drawn, so this is taken as your desk)",
        )

    # --- Nothing specific, but you are here. --------------------------------
    if posture is Posture.STANDING:
        return Verdict(Activity.MOVING_ABOUT, 0.6, "standing or walking around")
    if posture is Posture.SITTING:
        where = next(iter(sorted(zoneset)), None)
        return Verdict(
            Activity.MOVING_ABOUT,
            0.4,
            f"seated in the {where} zone, doing nothing it can name"
            if where
            else "seated, outside any known zone",
        )
    if posture is Posture.LYING:
        return Verdict(
            Activity.UNKNOWN, 0.3, "lying down outside the bed and couch zones"
        )

    return Verdict(Activity.UNKNOWN, 0.2, "visible, but nothing recognisable")


def apply_confidence_floor(v: Verdict) -> Verdict:
    """Anything we are not reasonably sure of is UNKNOWN, not a guess."""
    if v.confidence < CONFIDENCE_FLOOR and v.activity is not Activity.AWAY:
        return Verdict(Activity.UNKNOWN, v.confidence, f"low confidence: {v.reason}")
    return v

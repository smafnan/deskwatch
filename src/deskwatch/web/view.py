"""View model: turns rows into something a template can draw."""

from __future__ import annotations

import json
import sqlite3
import time
from bisect import bisect_left
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from .. import db
from ..activities import ACTIVITY_LABELS, HIGH_CONFIDENCE_ACTIVITIES, Activity
from ..attention import Run, focus_stats
from ..camera import CAMERA_DISCONNECTED, CAMERA_OK, TRACKER_STOPPED
from ..config import NO_DATA_GAP_S
from ..fsm import Control
from ..rollups import (
    NO_DATA,
    DayRollup,
    format_clock,
    format_duration,
    format_span,
    local_day_bounds,
    rollup_day,
)

# There are no colours in this module, on purpose. The page says what a thing
# counts as (productive, neutral, wasted, or not counted) and the stylesheet
# holds the colour for it, once per theme. Activities are told apart by their
# names and by their own row on the timeline, never by a colour of their own:
# fourteen colours cannot be told apart, and three of them used to be the same
# green, amber and red that mean productive, neutral and wasted.

#: What "unknown" in the mapping table is called on the page.
COUNTS_AS = {
    "productive": "productive",
    "neutral": "neutral",
    "wasted": "wasted",
    "unknown": "not counted",
}

#: The rows of the timeline, top to bottom. Fixed, so a row is in the same
#: place every day and does not jump when the page refreshes.
LANE_ORDER = [*ACTIVITY_LABELS, NO_DATA]
LANE_LABELS = {**ACTIVITY_LABELS, NO_DATA: "Tracker off"}

#: How many of the least certain segments "Check these" shows at once.
CHECK_LIMIT = 8

#: The ranges the History page offers, in days.
HISTORY_RANGES = (7, 30, 90)

#: Activities the user can pick when correcting. Camera-state buckets are not
#: things you "did", so they are not offered.
CORRECTABLE = [
    a.value
    for a in Activity
    if a not in (Activity.PAUSED, Activity.UNOBSERVED)
]


#: A live tracker rewrites its status every second. One that has been silent
#: for this long is in no position to take a command: it has crashed, hung, or
#: has not finished starting.
RESPONSIVE_S = 10.0

#: What the camera can report that is not an activity, in words.
CONTROL_LABELS = {
    Control.COVERED.value: "Lens covered",
    Control.MANUAL_PAUSE.value: "Paused",
}
PAUSE_LABELS = {"manual": "Paused", "covered": "Paused (lens covered)"}


@dataclass
class Mark:
    """One stretch of time on a timeline row, as percentages of the day."""

    left: str
    width: str
    title: str


@dataclass
class Lane:
    """One row of the timeline: everything one activity did in the day."""

    activity: str
    label: str
    #: productive / neutral / wasted / unknown: what picks the colour.
    mapping: str
    counts_as: str
    human: str
    marks: list[Mark] = field(default_factory=list)


@dataclass
class Live:
    state: str | None
    label: str
    since: str | None
    duration: str
    raw: str | None
    raw_label: str
    confidence: float
    reason: str
    posture: str
    zones: str
    objects: str
    people: int
    confirming: bool
    camera: str
    fps: float
    paused: bool
    stale: bool
    calibrated: bool
    #: The tracker is alive and will act on a command within a second.
    responsive: bool = False

    @property
    def watching(self) -> bool:
        """The camera is in use right now. Drawn as a filled light; an empty
        one means it is not: paused, disconnected, or nothing running."""
        return not self.stale and not self.paused and self.camera == CAMERA_OK


def live_status(
    conn: sqlite3.Connection, calibrated: bool, now: float | None = None
) -> Live:
    now = now or time.time()
    row = db.read_status(conn)
    blank = Live(
        state=None, label="Tracker not running", since=None, duration="-", raw=None,
        raw_label="", confidence=0.0, reason="", posture="-", zones="", objects="",
        people=0, confirming=False, camera="unknown", fps=0.0, paused=False,
        stale=True, calibrated=calibrated,
    )
    if row is None or row["updated_utc"] is None:
        return blank

    # A tracker that shut down cleanly says so, and is "not running" from that
    # second. One that crashed just goes quiet, and is given the length of a
    # gap before the page gives up on it (the supervisor restarts it sooner).
    stopped = row["camera_status"] == TRACKER_STOPPED
    silent = abs(now - row["updated_utc"])
    stale = stopped or silent > NO_DATA_GAP_S
    state = None if stale else row["state"]
    raw = row["raw_observation"]
    since = None if stale else row["state_since_utc"]
    camera = row["camera_status"] or "unknown"

    if stale:
        label = "Not running"
    elif state == Activity.PAUSED.value:
        label = PAUSE_LABELS.get(row["paused_reason"], "Paused")
    elif state:
        label = ACTIVITY_LABELS.get(state, "Unknown")
    elif camera == CAMERA_DISCONNECTED:
        label = "No camera"
    else:
        label = "Starting up"

    # A pause is a state of the camera: "manual_pause" and "covered" both mean
    # the state is, or is about to be, paused. Compare like with like, so a
    # paused tracker is not forever "confirming" that it is paused.
    raw_state = Activity.PAUSED.value if raw in CONTROL_LABELS else raw

    return Live(
        state=state,
        label=label,
        since=format_clock(since) if since else None,
        duration=format_duration(now - since) if since else "-",
        raw=raw,
        # The committed state and what the camera sees right now can disagree for
        # a few seconds -- that is the dwell window doing its job. Say so out loud
        # rather than showing a state we have not actually committed to.
        raw_label=CONTROL_LABELS.get(raw) or ACTIVITY_LABELS.get(raw, raw or ""),
        confidence=row["raw_confidence"] or 0.0,
        reason=row["raw_reason"] or "",
        posture=row["posture"] or "-",
        zones=row["zones"] or "",
        objects=row["objects"] or "",
        people=row["people"] or 0,
        confirming=bool(raw and state and raw_state != state),
        camera=camera,
        fps=row["fps"] or 0.0,
        paused=bool(row["paused"]),
        stale=stale,
        calibrated=calibrated,
        responsive=not stopped and silent <= RESPONSIVE_S,
    )


def _open_and_pending(conn: sqlite3.Connection, now: float) -> list[dict[str, Any]]:
    """Segments the FSM is still holding, so the timeline has no hole at its live
    edge. They are not in the segments table yet, by design."""
    row = db.read_status(conn)
    if row is None or row["updated_utc"] is None:
        return []
    if (
        row["camera_status"] == TRACKER_STOPPED
        or abs(now - row["updated_utc"]) > NO_DATA_GAP_S
    ):
        return []

    out: list[dict[str, Any]] = []
    if row["pending_segment"]:
        p = json.loads(row["pending_segment"])
        out.append(
            {
                "id": None, "start_utc": p["start_utc"], "end_utc": p["end_utc"],
                "activity": p["activity"], "paused_reason": p["paused_reason"],
                "confidence": p.get("confidence", 1.0), "corrected": 0,
                "auto_activity": p["activity"], "unsaved": "just ended",
            }
        )
    if row["open_segment_start_utc"] and row["state"]:
        out.append(
            {
                "id": None, "start_utc": row["open_segment_start_utc"],
                "end_utc": row["updated_utc"], "activity": row["state"],
                "paused_reason": row["paused_reason"], "confidence": 1.0,
                "corrected": 0, "auto_activity": row["state"],
                "unsaved": "in progress",
            }
        )
    return out


def day_rollup(
    conn: sqlite3.Connection, day: date, mapping: dict[str, str], now: float
) -> DayRollup:
    """One day, including what the tracker is still holding in memory.

    Every page that totals a day goes through here -- Today, History and the
    CSV export -- so they can never disagree about the same day: the open
    segment is not in the segments table yet, and a total that skipped it would
    run behind by however long you have been doing the current thing.
    """
    start, end = local_day_bounds(day)
    rows = [dict(r) for r in db.segments_between(conn, start, end)]
    rows += [
        s
        for s in _open_and_pending(conn, now)
        if s["end_utc"] > start and s["start_utc"] < end
    ]
    beats = db.heartbeats_between(conn, start, end)
    return rollup_day(
        day,
        rows,
        beats,
        mapping,
        now=now,
        # Heartbeats older than the retention window have been pruned (see
        # db.prune), so "no heartbeat" stops meaning "tracker off" there.
        gaps_known_from=now - db.HEARTBEAT_RETENTION_S,
    )


def _pct(part: float, whole: float) -> str:
    return f"{100.0 * part / whole:.3f}" if whole else "0"


def _lanes(roll: DayRollup, mapping: dict[str, str]) -> list[Lane]:
    span = roll.end_utc - roll.start_utc
    spans: dict[str, list[tuple[float, float]]] = {}
    for seg in roll.segments:
        spans.setdefault(seg["activity"], []).append(
            (seg["start_utc"], seg["end_utc"])
        )
    if roll.gaps:
        spans[NO_DATA] = list(roll.gaps)

    lanes = []
    for activity in [*LANE_ORDER, *sorted(set(spans) - set(LANE_ORDER))]:
        if activity not in spans:
            continue
        label = LANE_LABELS.get(activity, activity)
        counts = "unknown" if activity == NO_DATA else mapping.get(activity, "unknown")
        lanes.append(
            Lane(
                activity=activity,
                label=label,
                mapping=counts,
                counts_as=COUNTS_AS[counts],
                human=format_duration(sum(e - s for s, e in spans[activity])),
                marks=[
                    Mark(
                        left=_pct(s - roll.start_utc, span),
                        width=_pct(e - s, span),
                        title=(
                            f"{label} · {format_clock(s)}-{format_clock(e)} · "
                            f"{format_duration(e - s)}"
                        ),
                    )
                    for s, e in spans[activity]
                ],
            )
        )
    return lanes


def _listed(roll: DayRollup) -> list[dict[str, Any]]:
    """The day as a list: every stretch the timeline draws, in order.

    This is the timeline for anyone who cannot use the drawing, so it leaves
    nothing out: what is still in progress and the spans the tracker was off
    are rows too, they just cannot be corrected.
    """
    rows: list[dict[str, Any]] = [dict(s) for s in roll.segments]
    rows += [
        {
            "id": None, "start_utc": gs, "end_utc": ge, "duration_s": ge - gs,
            "activity": NO_DATA, "confidence": 1.0, "corrected": 0, "off": True,
        }
        for gs, ge in roll.gaps
    ]
    rows.sort(key=lambda r: r["start_utc"])

    seen: dict[int, int] = {}
    for r in rows:
        r["label"] = LANE_LABELS.get(r["activity"], r["activity"])
        r["start_clock"] = format_clock(r["start_utc"])
        r["end_clock"] = format_clock(r["end_utc"])
        r["human"] = format_duration(r["duration_s"])
        # A segment the tracker was off in the middle of is drawn, and listed,
        # as two pieces of one stored row. Each piece needs its own element id.
        r["key"] = None
        if r["id"] is not None:
            n = seen[r["id"]] = seen.get(r["id"], 0) + 1
            r["key"] = str(r["id"]) if n == 1 else f"{r['id']}-{n}"
        # Paused and unobserved are states of the camera, not things you did, so
        # they are never something to "check" -- there is nothing to correct.
        r["shaky"] = bool(
            r["id"] is not None
            and not r["corrected"]
            and r["activity"] in CORRECTABLE
            and r["duration_s"] >= 60
            and (
                r["confidence"] < 0.65
                or r["activity"] not in HIGH_CONFIDENCE_ACTIVITIES
            )
        )
    return rows


def day_view(
    conn: sqlite3.Connection, day: date, now: float | None = None
) -> dict[str, Any]:
    now = now or time.time()
    start, end = local_day_bounds(day)
    mapping = db.activity_map(conn)
    roll = day_rollup(conn, day, mapping, now)
    span = roll.end_utc - roll.start_utc

    listed = _listed(roll)
    # The ones the detector was least sure about float to the top.
    uncertain = sorted(
        [s for s in listed if s["shaky"]], key=lambda s: s["confidence"]
    )

    corrected, total = db.correction_rate(conn, start, end)

    return {
        "day": day,
        "rollup": roll,
        "lanes": _lanes(roll, mapping),
        # Evenly spaced, as the old tick row was. On the two days a year that
        # are 23 or 25 hours long the marks are right and these are a little
        # off; the list below has the exact times.
        "ticks": [
            {"label": f"{h:02d}:00", "left": f"{100.0 * h / 24:.3f}"}
            for h in range(0, 25, 3)
        ],
        "now_pct": _pct(now - roll.start_utc, span) if start <= now < end else None,
        "segments": listed,
        "uncertain": uncertain[:CHECK_LIMIT],
        "uncertain_total": len(uncertain),
        "mapping": mapping,
        "correctable": CORRECTABLE,
        "activity_labels": ACTIVITY_LABELS,
        "corrected": corrected,
        "total": total,
        "buckets": [
            {
                "name": name,
                "seconds": roll.by_mapping.get(name, 0.0),
                "human": format_duration(roll.by_mapping.get(name, 0.0)),
                "pct": (
                    100.0 * roll.by_mapping.get(name, 0.0) / roll.accounted_s
                    if roll.accounted_s
                    else 0
                ),
            }
            for name in ("productive", "neutral", "wasted")
        ],
        "unknown_s": roll.by_mapping.get("unknown", 0.0),
        "unknown_human": format_duration(roll.by_mapping.get("unknown", 0.0)),
        "off_human": format_duration(roll.by_activity.get(NO_DATA, 0.0)),
    }


def history_table(
    conn: sqlite3.Connection,
    end_day: date,
    days: int = 30,
    now: float | None = None,
) -> list[dict]:
    """One row per day, newest first, for the `days` up to and including `end_day`.

    The whole range is read once -- one query for the segments, one for the
    heartbeats, one look at what the tracker is holding -- and then cut into
    days and given to the same rollup_day that draws a day page. So a longer
    range costs no more queries, and a row here cannot disagree with the page
    it links to.
    """
    now = now or time.time()
    mapping = db.activity_map(conn)
    day_list = [end_day - timedelta(days=i) for i in range(days)]
    first_start, _ = local_day_bounds(day_list[-1])
    _, last_end = local_day_bounds(day_list[0])

    rows = [dict(r) for r in db.segments_between(conn, first_start, last_end)]
    rows += _open_and_pending(conn, now)
    beats = db.heartbeats_between(conn, first_start, last_end)
    known_from = now - db.HEARTBEAT_RETENTION_S

    # Each segment goes to every local day it touches. rollup_day clips it to
    # the day, so being generous here costs nothing and cannot double-count.
    by_day: dict[date, list[dict]] = {}
    for r in rows:
        d = date.fromtimestamp(r["start_utc"])
        last = date.fromtimestamp(r["end_utc"])
        while d <= last:
            by_day.setdefault(d, []).append(r)
            d += timedelta(days=1)

    out = []
    for day in day_list:
        start, end = local_day_bounds(day)
        roll = rollup_day(
            day,
            by_day.get(day, []),
            beats[bisect_left(beats, start):bisect_left(beats, end)],
            mapping,
            now=now,
            gaps_known_from=known_from,
        )
        span = end - start
        row: dict[str, Any] = {
            "day": day,
            "empty": not any(s > 0 for a, s in roll.by_activity.items() if a != NO_DATA),
            "top": ", ".join(
                ACTIVITY_LABELS.get(a, a) for a, _ in roll.top_activities(3)
            ),
        }
        for name in ("productive", "neutral", "wasted"):
            seconds = roll.by_mapping.get(name, 0.0)
            row[name] = format_duration(seconds)
            row[f"{name}_s"] = seconds
            # Share of the whole day, so the little bar also shows how much of
            # the day was recorded at all.
            row[f"{name}_pct"] = _pct(seconds, span)
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# Live: the fine detail
# ---------------------------------------------------------------------------


def _runs(rows) -> list[Run]:
    return [Run(r["track"], r["kind"], r["start_utc"], r["end_utc"]) for r in rows]


def focus_day(conn, day: date, now: float | None = None) -> dict:
    """Focus numbers for one local day, from the stored moments."""
    now = time.time() if now is None else now
    start, end = local_day_bounds(day)
    end = min(end, now)
    stats = focus_stats(_runs(db.moments_between(conn, start, end)), start, end)
    return {
        "watched_s": stats.watched_s,
        "focused_s": stats.focused_s,
        "longest_s": stats.longest_focus_s,
        "look_aways": stats.look_aways,
        "phone_pickups": stats.phone_pickups,
        "phone_s": stats.phone_s,
        "share": stats.focus_share,
        "watched": format_span(stats.watched_s),
        "focused": format_span(stats.focused_s),
        "longest": format_span(stats.longest_focus_s),
        "phone": format_span(stats.phone_s),
        "share_pct": round(stats.focus_share * 100),
    }


def recent_moments(conn, now: float, seconds: float) -> list[dict]:
    """Finished runs that touch the last `seconds`, oldest first, for the Live
    page to draw its tape and its list from when it opens."""
    return [
        {
            "track": r["track"],
            "kind": r["kind"],
            "start": int(r["start_utc"] * 1000),
            "end": int(r["end_utc"] * 1000),
        }
        for r in db.moments_between(conn, now - seconds, now + 1)
    ]


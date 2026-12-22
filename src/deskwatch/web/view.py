"""View model: turns rows into something a template can draw."""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from .. import db
from ..activities import ACTIVITY_LABELS, HIGH_CONFIDENCE_ACTIVITIES, Activity
from ..config import NO_DATA_GAP_S
from ..rollups import (
    NO_DATA,
    DayRollup,
    format_clock,
    format_duration,
    local_day_bounds,
    rollup_day,
)

#: One colour per activity.
COLORS: dict[str, str] = {
    Activity.AT_DESK.value: "#58a6ff",
    Activity.ON_PHONE.value: "#f85149",
    Activity.WATCHING_TV.value: "#db6d28",
    Activity.SLEEPING.value: "#6e40c9",
    Activity.IN_BED_AWAKE.value: "#8957e5",
    Activity.EATING.value: "#d29922",
    Activity.PRAYING.value: "#3fb950",
    Activity.COOKING.value: "#39c5cf",
    Activity.EXERCISING.value: "#2ea043",
    Activity.MOVING_ABOUT.value: "#768390",
    Activity.AWAY.value: "#30363d",
    Activity.UNKNOWN.value: "#484f58",
    Activity.PAUSED.value: "#a371f7",
    Activity.UNOBSERVED.value: "#1f2933",
    NO_DATA: "#161b22",
}

MAPPING_COLORS = {
    "productive": "#3fb950",
    "neutral": "#d29922",
    "wasted": "#f85149",
    "unknown": "#8b949e",
}

#: Activities the user can pick when correcting. Camera-state buckets are not
#: things you "did", so they are not offered.
CORRECTABLE = [
    a.value
    for a in Activity
    if a not in (Activity.PAUSED, Activity.UNOBSERVED)
]


@dataclass
class Bar:
    left: float
    width: float
    color: str
    title: str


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

    @property
    def color(self) -> str:
        if self.stale or self.state is None:
            return COLORS[NO_DATA]
        return COLORS.get(self.state, "#768390")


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

    stale = now - row["updated_utc"] > NO_DATA_GAP_S
    state = row["state"]
    raw = row["raw_observation"]
    since = row["state_since_utc"]

    label = ACTIVITY_LABELS.get(state, "Unknown") if state else "Starting up"
    if state == Activity.PAUSED.value and row["paused_reason"]:
        label = f"Paused ({row['paused_reason']})"

    return Live(
        state=state,
        label=label,
        since=format_clock(since) if since else None,
        duration=format_duration(now - since) if since else "-",
        raw=raw,
        # The committed state and what the camera sees right now can disagree for
        # a few seconds -- that is the dwell window doing its job. Say so out loud
        # rather than showing a state we have not actually committed to.
        raw_label=ACTIVITY_LABELS.get(raw, raw or ""),
        confidence=row["raw_confidence"] or 0.0,
        reason=row["raw_reason"] or "",
        posture=row["posture"] or "-",
        zones=row["zones"] or "",
        objects=row["objects"] or "",
        people=row["people"] or 0,
        confirming=bool(raw and state and raw != state and not stale),
        camera=row["camera_status"] or "unknown",
        fps=row["fps"] or 0.0,
        paused=bool(row["paused"]),
        stale=stale,
        calibrated=calibrated,
    )


def _open_and_pending(conn: sqlite3.Connection, now: float) -> list[dict[str, Any]]:
    """Segments the FSM is still holding, so the timeline has no hole at its live
    edge. They are not in the segments table yet, by design."""
    row = db.read_status(conn)
    if row is None or row["updated_utc"] is None:
        return []
    if now - row["updated_utc"] > NO_DATA_GAP_S:
        return []

    out: list[dict[str, Any]] = []
    if row["pending_segment"]:
        p = json.loads(row["pending_segment"])
        out.append(
            {
                "id": None, "start_utc": p["start_utc"], "end_utc": p["end_utc"],
                "activity": p["activity"], "paused_reason": p["paused_reason"],
                "confidence": p.get("confidence", 1.0), "corrected": 0,
                "auto_activity": p["activity"],
            }
        )
    if row["open_segment_start_utc"] and row["state"]:
        out.append(
            {
                "id": None, "start_utc": row["open_segment_start_utc"],
                "end_utc": row["updated_utc"], "activity": row["state"],
                "paused_reason": row["paused_reason"], "confidence": 1.0,
                "corrected": 0, "auto_activity": row["state"],
            }
        )
    return out


def _day_rollup(
    conn: sqlite3.Connection, day: date, mapping: dict[str, str], now: float
) -> DayRollup:
    """One day, including what the tracker is still holding in memory.

    Every page that totals a day goes through here, so Today and History can
    never disagree about the same day: the open segment is not in the segments
    table yet, and a total that skipped it would run behind by however long you
    have been doing the current thing.
    """
    start, end = local_day_bounds(day)
    rows = [dict(r) for r in db.segments_between(conn, start, end)]
    rows += [
        s
        for s in _open_and_pending(conn, now)
        if s["end_utc"] > start and s["start_utc"] < end
    ]
    beats = db.heartbeats_between(conn, start, end)
    return rollup_day(day, rows, beats, mapping, now=now)


def day_view(
    conn: sqlite3.Connection, day: date, now: float | None = None
) -> dict[str, Any]:
    now = now or time.time()
    start, end = local_day_bounds(day)
    mapping = db.activity_map(conn)
    roll = _day_rollup(conn, day, mapping, now)
    span = roll.end_utc - roll.start_utc

    bars: list[Bar] = []
    for seg in roll.segments:
        act = seg["activity"]
        bars.append(
            Bar(
                left=100.0 * (seg["start_utc"] - roll.start_utc) / span,
                width=max(0.08, 100.0 * seg["duration_s"] / span),
                color=COLORS.get(act, "#768390"),
                title=(
                    f"{ACTIVITY_LABELS.get(act, act)} · "
                    f"{format_clock(seg['start_utc'])}-{format_clock(seg['end_utc'])} · "
                    f"{format_duration(seg['duration_s'])}"
                ),
            )
        )
    for gs, ge in roll.gaps:
        bars.append(
            Bar(
                left=100.0 * (gs - roll.start_utc) / span,
                width=max(0.08, 100.0 * (ge - gs) / span),
                color=COLORS[NO_DATA],
                title=(
                    f"Tracker off · {format_clock(gs)}-{format_clock(ge)} · "
                    f"{format_duration(ge - gs)}"
                ),
            )
        )
    bars.sort(key=lambda b: b.left)

    # Segments worth showing in the review list: real, non-trivial, and the ones
    # the detector was least sure about float to the top of the "check these" list.
    listed = [
        s
        for s in roll.segments
        if s.get("id") and s["duration_s"] >= 60
    ]
    for s in listed:
        s["label"] = ACTIVITY_LABELS.get(s["activity"], s["activity"])
        s["color"] = COLORS.get(s["activity"], "#768390")
        s["start_clock"] = format_clock(s["start_utc"])
        s["end_clock"] = format_clock(s["end_utc"])
        s["human"] = format_duration(s["duration_s"])
        # Paused and unobserved are states of the camera, not things you did, so
        # they are never something to "check" -- there is nothing to correct.
        s["shaky"] = (
            not s["corrected"]
            and s["activity"] in CORRECTABLE
            and (
                s["confidence"] < 0.65
                or s["activity"] not in HIGH_CONFIDENCE_ACTIVITIES
            )
        )

    uncertain = sorted(
        [s for s in listed if s["shaky"]], key=lambda s: s["confidence"]
    )

    corrected, total = db.correction_rate(conn, start, end)

    return {
        "day": day,
        "rollup": roll,
        "bars": bars,
        "segments": listed,
        "uncertain": uncertain,
        "mapping": mapping,
        "correctable": CORRECTABLE,
        "activity_labels": ACTIVITY_LABELS,
        "colors": COLORS,
        "corrected": corrected,
        "total": total,
        "breakdown": [
            {
                "activity": a,
                "label": ACTIVITY_LABELS.get(a, a),
                "seconds": s,
                "human": format_duration(s),
                "color": COLORS.get(a, "#768390"),
                "mapping": mapping.get(a, "unknown"),
                "pct": 100.0 * s / span if span else 0,
            }
            for a, s in roll.top_activities(12)
        ],
        "buckets": [
            {
                "name": name,
                "seconds": roll.by_mapping.get(name, 0.0),
                "human": format_duration(roll.by_mapping.get(name, 0.0)),
                "color": MAPPING_COLORS[name],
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


def week_table(
    conn: sqlite3.Connection, end_day: date, now: float | None = None
) -> list[dict]:
    now = now or time.time()
    mapping = db.activity_map(conn)
    out = []
    for i in range(6, -1, -1):
        day = end_day - timedelta(days=i)
        roll = _day_rollup(conn, day, mapping, now)
        out.append(
            {
                "day": day,
                "productive": format_duration(roll.by_mapping.get("productive", 0.0)),
                "neutral": format_duration(roll.by_mapping.get("neutral", 0.0)),
                "wasted": format_duration(roll.by_mapping.get("wasted", 0.0)),
                "wasted_s": roll.by_mapping.get("wasted", 0.0),
                "top": ", ".join(
                    ACTIVITY_LABELS.get(a, a) for a, _ in roll.top_activities(3)
                ),
            }
        )
    return out

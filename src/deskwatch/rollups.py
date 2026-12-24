"""Read-time aggregation: local days, per-activity totals, NO_DATA gaps.

Everything is stored as a UTC epoch and converted to local time only here. A
"day" is a local calendar day, so a DST day really is 23 or 25 hours long and
the totals say so. Segments crossing local midnight are split.

Productive/neutral/wasted is derived from the activity->mapping table at read
time, never stored on the segment. Remapping an activity therefore recolours
history, which is what makes "I decided gaming is fine now" a one-click change.
"""

from __future__ import annotations

import time as _time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, tzinfo
from typing import Any

from .activities import Activity
from .config import NO_DATA_GAP_S

NO_DATA = "no_data"


def local_day_bounds(day: date, tz: tzinfo | None = None) -> tuple[float, float]:
    """[start, end) of a local calendar day as UTC epochs.

    With tz=None the system's local time is used via mktime, which consults the
    OS tz database and so gets DST right: the end is the start of the *next* day,
    which is what makes a spring-forward day 23 h and a fall-back day 25 h.
    """
    nxt = day + timedelta(days=1)
    if tz is None:
        start = _time.mktime((day.year, day.month, day.day, 0, 0, 0, 0, 0, -1))
        end = _time.mktime((nxt.year, nxt.month, nxt.day, 0, 0, 0, 0, 0, -1))
        return start, end
    start = datetime.combine(day, time.min, tzinfo=tz).timestamp()
    end = datetime.combine(nxt, time.min, tzinfo=tz).timestamp()
    return start, end


def clip_segments(
    segments: Iterable[Mapping[str, Any]], start_utc: float, end_utc: float
) -> list[dict[str, Any]]:
    """Clip to a window, splitting anything that crosses the boundary."""
    out: list[dict[str, Any]] = []
    for seg in segments:
        s = max(float(seg["start_utc"]), start_utc)
        e = min(float(seg["end_utc"]), end_utc)
        if e <= s:
            continue
        clipped = dict(seg)
        clipped["start_utc"] = s
        clipped["end_utc"] = e
        clipped["duration_s"] = e - s
        out.append(clipped)
    out.sort(key=lambda d: d["start_utc"])
    return out


def find_no_data_gaps(
    heartbeats: Sequence[float],
    start_utc: float,
    end_utc: float,
    threshold_s: float = NO_DATA_GAP_S,
    now: float | None = None,
) -> list[tuple[float, float]]:
    """Spans where the tracker was not writing heartbeats.

    A gap means the tracker was off. It must render as "tracker off", never as
    "away" -- "the computer was asleep" is not "I left the room".
    """
    limit = end_utc if now is None else min(end_utc, now)
    if limit <= start_utc:
        return []

    beats = sorted(t for t in heartbeats if start_utc <= t < end_utc)
    gaps: list[tuple[float, float]] = []
    cursor = start_utc
    for beat in beats:
        if beat - cursor > threshold_s:
            gaps.append((cursor, beat))
        cursor = max(cursor, beat)
    if limit - cursor > threshold_s:
        gaps.append((cursor, limit))
    return gaps


def subtract_gaps(
    segments: Sequence[Mapping[str, Any]], gaps: Sequence[tuple[float, float]]
) -> list[dict[str, Any]]:
    """Remove NO_DATA spans from segments so the two never double-count."""
    out = [dict(s) for s in segments]
    for gs, ge in gaps:
        nxt: list[dict[str, Any]] = []
        for seg in out:
            s, e = float(seg["start_utc"]), float(seg["end_utc"])
            if ge <= s or gs >= e:
                nxt.append(seg)
                continue
            if s < gs:
                left = dict(seg)
                left["end_utc"] = gs
                nxt.append(left)
            if e > ge:
                right = dict(seg)
                right["start_utc"] = ge
                nxt.append(right)
        out = nxt
    for seg in out:
        seg["duration_s"] = float(seg["end_utc"]) - float(seg["start_utc"])
    out.sort(key=lambda d: d["start_utc"])
    return [s for s in out if s["duration_s"] > 0]


@dataclass
class DayRollup:
    day: date
    start_utc: float
    end_utc: float
    #: Seconds per activity, plus NO_DATA.
    by_activity: dict[str, float] = field(default_factory=dict)
    #: Seconds per productive/neutral/wasted/unknown.
    by_mapping: dict[str, float] = field(default_factory=dict)
    segments: list[dict[str, Any]] = field(default_factory=list)
    gaps: list[tuple[float, float]] = field(default_factory=list)

    @property
    def accounted_s(self) -> float:
        """Time we can actually say something about (excludes unknown/off/paused)."""
        return (
            self.by_mapping.get("productive", 0.0)
            + self.by_mapping.get("neutral", 0.0)
            + self.by_mapping.get("wasted", 0.0)
        )

    def top_activities(self, n: int = 6) -> list[tuple[str, float]]:
        items = [
            (a, s)
            for a, s in self.by_activity.items()
            if s > 0 and a != NO_DATA
        ]
        items.sort(key=lambda kv: kv[1], reverse=True)
        return items[:n]


def rollup_day(
    day: date,
    segments: Iterable[Mapping[str, Any]],
    heartbeats: Sequence[float],
    mapping: Mapping[str, str],
    tz: tzinfo | None = None,
    now: float | None = None,
    gaps_known_from: float | None = None,
) -> DayRollup:
    """`gaps_known_from`: heartbeats older than this have been pruned, so before
    it nothing can be said about whether the tracker was running. Gaps are only
    looked for from there on, and what was recorded earlier is shown as it was
    recorded -- a day with no heartbeats left is not a day the tracker was off.
    """
    start, end = local_day_bounds(day, tz)
    clipped = clip_segments(segments, start, end)
    gap_start = start if gaps_known_from is None else max(start, gaps_known_from)
    gaps = (
        find_no_data_gaps(heartbeats, gap_start, end, now=now)
        if gap_start < end
        else []
    )
    kept = subtract_gaps(clipped, gaps)

    by_activity: dict[str, float] = {a.value: 0.0 for a in Activity}
    by_activity[NO_DATA] = sum(ge - gs for gs, ge in gaps)
    by_mapping = {"productive": 0.0, "neutral": 0.0, "wasted": 0.0, "unknown": 0.0}
    # Tracker-off time is not "unknown activity" -- it is absence of data. Keep
    # it out of the productive/wasted arithmetic entirely.
    by_mapping["unknown"] += 0.0

    for seg in kept:
        dur = float(seg["duration_s"])
        activity = str(seg["activity"])
        by_activity[activity] = by_activity.get(activity, 0.0) + dur
        bucket = mapping.get(activity, "unknown")
        by_mapping[bucket] = by_mapping.get(bucket, 0.0) + dur

    return DayRollup(
        day=day,
        start_utc=start,
        end_utc=end,
        by_activity=by_activity,
        by_mapping=by_mapping,
        segments=kept,
        gaps=gaps,
    )


def format_duration(seconds: float) -> str:
    seconds = int(max(0.0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h} h {m:02d} m"
    if m:
        return f"{m} m"
    return f"{s} s"


def format_span(seconds: float) -> str:
    """A length of time to the second, for what is measured by the second:
    "42 s", "5 min 12 s", "1 h 04 min"."""
    seconds = int(max(0.0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h} h {m:02d} min"
    if m:
        return f"{m} min {s} s" if s else f"{m} min"
    return f"{s} s"


def format_clock(ts: float, tz: tzinfo | None = None) -> str:
    dt = datetime.fromtimestamp(ts, tz) if tz else datetime.fromtimestamp(ts)
    return dt.strftime("%H:%M")

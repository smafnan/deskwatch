"""`deskwatch demo-data`: seed one synthetic day so the dashboard can be checked
at once, without waiting a day for real data."""

from __future__ import annotations

import sqlite3
from datetime import date

from . import db
from .activities import Activity
from .config import HEARTBEAT_S
from .fsm import PauseReason, Segment
from .rollups import local_day_bounds

#: (start hour, end hour, activity, confidence)
SCRIPT: list[tuple[float, float, Activity, float]] = [
    (0.0, 6.5, Activity.SLEEPING, 0.92),
    (6.5, 6.75, Activity.PRAYING, 0.88),
    (6.75, 7.25, Activity.MOVING_ABOUT, 0.6),
    (7.25, 7.75, Activity.COOKING, 0.78),
    (7.75, 8.25, Activity.EATING, 0.62),
    (8.25, 9.0, Activity.AWAY, 0.95),
    (9.0, 11.5, Activity.AT_DESK, 0.9),
    (11.5, 11.75, Activity.ON_PHONE, 0.55),   # low confidence on purpose
    (11.75, 13.0, Activity.AT_DESK, 0.88),
    (13.0, 13.5, Activity.EATING, 0.58),
    (13.5, 14.0, Activity.PRAYING, 0.85),
    (14.0, 16.0, Activity.AT_DESK, 0.9),
    (16.0, 16.5, Activity.EXERCISING, 0.47),  # shaky: needs a look
    (16.5, 17.5, Activity.AWAY, 0.95),
    (17.5, 18.5, Activity.ON_PHONE, 0.6),
    (18.5, 19.0, Activity.COOKING, 0.8),
    (19.0, 19.5, Activity.EATING, 0.65),
    (19.5, 21.5, Activity.WATCHING_TV, 0.52),
    (21.5, 22.0, Activity.PAUSED, 1.0),
    (22.0, 23.0, Activity.ON_PHONE, 0.7),
    (23.0, 24.0, Activity.SLEEPING, 0.9),
]


def seed(conn: sqlite3.Connection, day: date | None = None) -> int:
    day = day or date.today()
    start, end = local_day_bounds(day)

    if db.segments_between(conn, start, end):
        raise RuntimeError(
            f"{day} already has data. Delete the day from Settings first."
        )

    n = 0
    for h0, h1, activity, conf in SCRIPT:
        seg = Segment(
            start_utc=start + h0 * 3600,
            end_utc=min(start + h1 * 3600, end),
            state=activity,
            paused_reason=PauseReason.MANUAL if activity is Activity.PAUSED else None,
            confidence=conf,
        )
        if seg.end_utc <= seg.start_utc:
            continue
        db.insert_segment(conn, seg)
        n += 1

    # Heartbeats for the whole day except a deliberate hole, so "tracker off"
    # renders and is visibly not the same thing as "away".
    ts = start
    while ts < end:
        # 03:00-05:00: machine asleep. Must show as tracker-off, never as away.
        if not (start + 3 * 3600 <= ts < start + 5 * 3600):
            db.write_heartbeat(conn, ts, 1.0, 0, 1.0)
        ts += HEARTBEAT_S

    return n

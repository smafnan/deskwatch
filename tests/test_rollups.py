"""Daily rollups: midnight splitting, DST, tracker-off gaps, recolour-on-remap."""

from __future__ import annotations

from datetime import date
from zoneinfo import ZoneInfo

import pytest

from deskwatch.activities import DEFAULT_MAPPING, Activity
from deskwatch.rollups import (
    NO_DATA,
    clip_segments,
    find_no_data_gaps,
    local_day_bounds,
    rollup_day,
    subtract_gaps,
)

NY = ZoneInfo("America/New_York")
HOUR = 3600.0


def seg(start, end, activity=Activity.AT_DESK.value, id_=1):
    return {
        "id": id_,
        "start_utc": start,
        "end_utc": end,
        "activity": activity,
        "confidence": 1.0,
        "corrected": 0,
        "paused_reason": None,
    }


def full_day_beats(day: date, tz=NY):
    start, end = local_day_bounds(day, tz)
    return start, end, [start + i * 60 for i in range(int((end - start) // 60) + 1)]


# --------------------------------------------------------------------------
# Local days and DST
# --------------------------------------------------------------------------


def test_normal_day_is_24_hours():
    start, end = local_day_bounds(date(2025, 6, 10), NY)
    assert end - start == 24 * HOUR


def test_spring_forward_day_is_23_hours():
    start, end = local_day_bounds(date(2025, 3, 9), NY)
    assert end - start == 23 * HOUR


def test_fall_back_day_is_25_hours():
    start, end = local_day_bounds(date(2025, 11, 2), NY)
    assert end - start == 25 * HOUR


def test_totals_on_a_dst_day_reflect_the_real_elapsed_time():
    day = date(2025, 11, 2)  # 25 hours long
    start, end, beats = full_day_beats(day)
    roll = rollup_day(day, [seg(start, end)], beats, DEFAULT_MAPPING, tz=NY)
    assert roll.by_activity[Activity.AT_DESK.value] == pytest.approx(25 * HOUR)


# --------------------------------------------------------------------------
# Midnight splitting
# --------------------------------------------------------------------------


def test_segment_crossing_midnight_is_split_between_days():
    d1, d2 = date(2025, 6, 10), date(2025, 6, 11)
    _, midnight = local_day_bounds(d1, NY)
    crossing = seg(midnight - 2 * HOUR, midnight + 3 * HOUR, Activity.SLEEPING.value)
    beats = [crossing["start_utc"] + i * 60 for i in range(301)]

    r1 = rollup_day(d1, [crossing], beats, DEFAULT_MAPPING, tz=NY)
    r2 = rollup_day(d2, [crossing], beats, DEFAULT_MAPPING, tz=NY)

    assert r1.by_activity[Activity.SLEEPING.value] == pytest.approx(2 * HOUR)
    assert r2.by_activity[Activity.SLEEPING.value] == pytest.approx(3 * HOUR)


def test_clip_never_extends_beyond_the_window():
    clipped = clip_segments([seg(0, 1000)], 200, 600)
    assert len(clipped) == 1
    assert clipped[0]["start_utc"] == 200
    assert clipped[0]["end_utc"] == 600
    assert clipped[0]["duration_s"] == 400


def test_segment_entirely_outside_the_window_is_dropped():
    assert clip_segments([seg(0, 100)], 200, 600) == []


# --------------------------------------------------------------------------
# Tracker-off gaps
# --------------------------------------------------------------------------


def test_gap_at_the_threshold_is_not_a_gap_but_just_over_it_is():
    beats = [0.0, 60.0, 210.0]  # 150 s gap: exactly at the limit
    assert find_no_data_gaps(beats, 0.0, 300.0, now=270.0) == []

    beats = [0.0, 60.0, 211.0]  # 151 s: over it
    assert find_no_data_gaps(beats, 0.0, 300.0, now=271.0) == [(60.0, 211.0)]


def test_tracker_off_is_never_counted_as_away():
    """'The computer was asleep' is not 'I left the room'."""
    day = date(2025, 6, 10)
    start, end, _ = full_day_beats(day)
    beats = [start + i * 60 for i in range(60)]  # only the first hour

    roll = rollup_day(day, [], beats, DEFAULT_MAPPING, tz=NY, now=end)

    assert roll.by_activity[NO_DATA] > 20 * HOUR
    assert roll.by_activity[Activity.AWAY.value] == 0


def test_no_data_span_is_removed_from_segments_so_nothing_double_counts():
    kept = subtract_gaps([seg(0, 2000)], [(100.0, 1000.0)])
    assert sum(s["duration_s"] for s in kept) == pytest.approx(2000 - 900)
    assert len(kept) == 2


def test_no_data_does_not_run_into_the_future():
    # It is 00:02. The rest of today has no heartbeats but is not "tracker off".
    assert find_no_data_gaps([0.0, 60.0], 0.0, 24 * HOUR, now=120.0) == []


# --------------------------------------------------------------------------
# Productive / neutral / wasted
# --------------------------------------------------------------------------


def test_the_day_splits_into_productive_neutral_and_wasted():
    day = date(2025, 6, 10)
    start, _, beats = full_day_beats(day)
    segments = [
        seg(start + 6 * HOUR, start + 7 * HOUR, Activity.PRAYING.value, 1),      # productive
        seg(start + 9 * HOUR, start + 11 * HOUR, Activity.AT_DESK.value, 2),     # neutral
        seg(start + 20 * HOUR, start + 22 * HOUR, Activity.ON_PHONE.value, 3),   # wasted
    ]
    roll = rollup_day(day, segments, beats, DEFAULT_MAPPING, tz=NY)

    assert roll.by_mapping["productive"] == pytest.approx(HOUR)
    assert roll.by_mapping["neutral"] == pytest.approx(2 * HOUR)
    assert roll.by_mapping["wasted"] == pytest.approx(2 * HOUR)


def test_remapping_an_activity_recolours_history():
    """Decide gaming is fine now, and every past day recolours. No retraining."""
    day = date(2025, 6, 10)
    start, _, beats = full_day_beats(day)
    segments = [seg(start + 20 * HOUR, start + 22 * HOUR, Activity.WATCHING_TV.value)]

    before = rollup_day(day, segments, beats, {**DEFAULT_MAPPING, Activity.WATCHING_TV.value: "wasted"}, tz=NY)
    after = rollup_day(day, segments, beats, {**DEFAULT_MAPPING, Activity.WATCHING_TV.value: "neutral"}, tz=NY)

    assert before.by_mapping["wasted"] == pytest.approx(2 * HOUR)
    assert after.by_mapping["wasted"] == 0
    assert after.by_mapping["neutral"] == pytest.approx(2 * HOUR)


def test_unknown_and_paused_never_count_as_productive_or_wasted():
    day = date(2025, 6, 10)
    start, _, beats = full_day_beats(day)
    segments = [
        seg(start + 1 * HOUR, start + 2 * HOUR, Activity.PAUSED.value, 1),
        seg(start + 2 * HOUR, start + 3 * HOUR, Activity.UNOBSERVED.value, 2),
        seg(start + 3 * HOUR, start + 4 * HOUR, Activity.UNKNOWN.value, 3),
    ]
    roll = rollup_day(day, segments, beats, DEFAULT_MAPPING, tz=NY)

    assert roll.by_mapping["unknown"] == pytest.approx(3 * HOUR)
    assert roll.by_mapping["productive"] == 0
    assert roll.by_mapping["wasted"] == 0
    assert roll.accounted_s == 0, "we can say nothing about this time, and we do not"


def test_top_activities_ranks_the_day():
    day = date(2025, 6, 10)
    start, _, beats = full_day_beats(day)
    segments = [
        seg(start, start + 8 * HOUR, Activity.SLEEPING.value, 1),
        seg(start + 9 * HOUR, start + 12 * HOUR, Activity.AT_DESK.value, 2),
        seg(start + 20 * HOUR, start + 21 * HOUR, Activity.ON_PHONE.value, 3),
    ]
    roll = rollup_day(day, segments, beats, DEFAULT_MAPPING, tz=NY)
    top = roll.top_activities(3)
    assert [a for a, _ in top] == [
        Activity.SLEEPING.value,
        Activity.AT_DESK.value,
        Activity.ON_PHONE.value,
    ]


# --------------------------------------------------------------------------
# Days older than the heartbeats that could prove the tracker was running
# --------------------------------------------------------------------------


def test_a_day_whose_heartbeats_were_pruned_keeps_its_segments():
    """Heartbeats are pruned after a while; segments never are. A day with no
    heartbeats left is not a day the tracker was off: it is a day we can no
    longer say that about, and what was recorded must still be shown."""
    start, end = local_day_bounds(date(2026, 5, 4), NY)
    segments = [seg(start + 9 * HOUR, start + 11 * HOUR)]

    lost = rollup_day(date(2026, 5, 4), segments, [], DEFAULT_MAPPING, NY)
    assert lost.by_activity[Activity.AT_DESK.value] == 0, "what the bug looked like"

    kept = rollup_day(
        date(2026, 5, 4), segments, [], DEFAULT_MAPPING, NY, gaps_known_from=end
    )
    assert kept.by_activity[Activity.AT_DESK.value] == 2 * HOUR
    assert kept.gaps == []
    assert kept.by_activity[NO_DATA] == 0


def test_a_day_the_pruning_cut_in_half_is_judged_only_on_the_half_with_heartbeats():
    start, end = local_day_bounds(date(2026, 5, 4), NY)
    noon = start + 12 * HOUR
    segments = [
        seg(start + 9 * HOUR, start + 11 * HOUR),                     # morning: no beats left
        seg(start + 13 * HOUR, start + 14 * HOUR, Activity.EATING.value, 2),
    ]
    # Heartbeats survive from noon; the tracker ran 12:00-15:00, then was off.
    beats = [noon + i * 60 for i in range(3 * 60 + 1)]

    roll = rollup_day(
        date(2026, 5, 4), segments, beats, DEFAULT_MAPPING, NY, gaps_known_from=noon
    )
    assert roll.by_activity[Activity.AT_DESK.value] == 2 * HOUR, "the morning is kept"
    assert roll.by_activity[Activity.EATING.value] == HOUR
    assert roll.gaps == [(noon + 3 * HOUR, end)], "the evening really was off"

"""The DeskWatch state machine, over activities.

`step()` is a pure function: no I/O, no globals, no clock reads. Every piece of
mutable state lives in `FsmState`, so a given stream of (observation, now) pairs
always produces exactly the same segments. That is what makes the behaviour of
the whole tracker unit-testable without a camera.

The machine is deliberately generic over the activity vocabulary: it knows about
dwell, backdating, minimum durations and pausing, and nothing about kitchens or
prayer mats. Adding an activity does not touch this file.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum

from .activities import Activity
from .config import (
    AWAY_CONSECUTIVE_S,
    AWAY_IGNORED_SIGHTING_TICKS,
    COMMIT_FRACTION,
    COVERED_CLEAR_TICKS,
    MIN_SEGMENT_S,
    NO_DATA_GAP_S,
    WINDOW_TICKS,
)


class Control(str, Enum):
    """Observations that are not activities: they are things happening to the camera."""

    #: The lens is covered. The user's physical pause switch.
    COVERED = "covered"
    #: The tracker is paused and has released the camera, so there is nothing to see.
    MANUAL_PAUSE = "manual_pause"


#: An observation is either an activity we saw, or a control signal.
Observation = Activity | Control

#: The state of the world. Same vocabulary as activities, plus PAUSED.
State = Activity


class PauseReason(str, Enum):
    MANUAL = "manual"
    COVERED = "covered"


#: Exempt from the minimum-segment rule: a 5 s pause is deliberate, not noise,
#: and a brief blackout is a real gap in what we could see.
EXEMPT_FROM_MINIMUM = (Activity.PAUSED, Activity.UNOBSERVED)


def implied(obs: Observation) -> tuple[State, PauseReason | None]:
    """The state an observation argues for, on its own."""
    if obs is Control.COVERED:
        return Activity.PAUSED, PauseReason.COVERED
    if obs is Control.MANUAL_PAUSE:
        return Activity.PAUSED, PauseReason.MANUAL
    return obs, None  # type: ignore[return-value]


@dataclass(frozen=True)
class Segment:
    start_utc: float
    end_utc: float
    state: State
    paused_reason: PauseReason | None = None
    #: Mean confidence of the observations that produced this segment.
    confidence: float = 1.0

    @property
    def duration_s(self) -> float:
        return self.end_utc - self.start_utc


@dataclass(frozen=True)
class FsmState:
    state: State | None = None
    paused_reason: PauseReason | None = None
    state_since: float | None = None

    #: A just-closed segment, held back until its successor proves it is real.
    pending: Segment | None = None

    window: tuple[tuple[State, PauseReason | None], ...] = ()
    run_starts: dict[State, float] = field(default_factory=dict)

    last_obs: Observation | None = None
    last_tick_utc: float | None = None

    away_run_ticks: int = 0
    clear_run_ticks: int = 0

    #: When the current absence began. Unlike run_starts[AWAY] it survives an
    #: isolated sighting (see AWAY_IGNORED_SIGHTING_TICKS); None while someone
    #: is there, or the camera is paused.
    absence_since: float | None = None
    #: Ticks in a row, up to now, on which someone was seen.
    sighting_run: int = 0

    #: Running sum/count of confidence for the open segment, so the stored
    #: segment can report how sure we were.
    conf_sum: float = 0.0
    conf_n: int = 0

    @property
    def is_manual_paused(self) -> bool:
        return (
            self.state is Activity.PAUSED and self.paused_reason is PauseReason.MANUAL
        )

    @property
    def is_covered_paused(self) -> bool:
        return (
            self.state is Activity.PAUSED and self.paused_reason is PauseReason.COVERED
        )

    @property
    def mean_confidence(self) -> float:
        return self.conf_sum / self.conf_n if self.conf_n else 1.0


def _commit(
    st: FsmState,
    new_state: State,
    reason: PauseReason | None,
    at: float,
    now: float,
) -> tuple[FsmState, list[Segment]]:
    """Close the open segment at `at`, open a new one, apply the pending rule."""
    emitted: list[Segment] = []

    if st.state is None or st.state_since is None:
        return (
            replace(
                st,
                state=new_state,
                paused_reason=reason,
                state_since=at,
                conf_sum=0.0,
                conf_n=0,
            ),
            emitted,
        )

    at = max(at, st.state_since)
    at = min(at, now)

    if at <= st.state_since:
        # The new state's run reaches back to the start of the open segment, so
        # the open segment never really existed. Overwrite it.
        return (
            replace(
                st,
                state=new_state,
                paused_reason=reason,
                state_since=st.state_since,
                conf_sum=0.0,
                conf_n=0,
            ),
            emitted,
        )

    closed = Segment(
        start_utc=st.state_since,
        end_utc=at,
        state=st.state,
        paused_reason=st.paused_reason,
        confidence=st.mean_confidence,
    )
    pending = st.pending

    if pending is None:
        pending = closed
    else:
        too_short = (
            closed.state not in EXEMPT_FROM_MINIMUM
            and closed.duration_s < MIN_SEGMENT_S
        )
        if too_short:
            # A blip. Absorb its span into the segment before it, which is still
            # pending precisely so that we can do this.
            pending = replace(pending, end_utc=closed.end_utc)
            if pending.state is new_state and pending.paused_reason is reason:
                # The blip was sandwiched between two runs of the same activity,
                # so predecessor and successor are really one segment.
                return (
                    replace(
                        st,
                        state=new_state,
                        paused_reason=reason,
                        state_since=pending.start_utc,
                        pending=None,
                        conf_sum=0.0,
                        conf_n=0,
                    ),
                    emitted,
                )
        else:
            emitted.append(pending)
            pending = closed

    return (
        replace(
            st,
            state=new_state,
            paused_reason=reason,
            state_since=at,
            pending=pending,
            conf_sum=0.0,
            conf_n=0,
        ),
        emitted,
    )


def _record_tick(
    st: FsmState, obs: Observation, now: float, confidence: float
) -> FsmState:
    state, reason = implied(obs)

    # A pause is a control signal, not evidence about the room, so it never
    # votes in the dwell window. Clearing the window on the way in also means
    # that when the pause ends we judge the room on fresh observations only.
    window = (
        ()
        if state is Activity.PAUSED
        else (*st.window, (state, reason))[-WINDOW_TICKS:]
    )

    run_starts = dict(st.run_starts)
    if st.last_obs is None or implied(st.last_obs)[0] is not state:
        run_starts[state] = now

    away_run = st.away_run_ticks + 1 if obs is Activity.AWAY else 0
    clear_run = 0 if obs is Control.COVERED else st.clear_run_ticks + 1

    if obs is Activity.AWAY:
        absence_since = st.absence_since if st.absence_since is not None else now
        sighting_run = 0
    elif state is Activity.PAUSED:
        # Not looking is not the same as nobody being there.
        absence_since, sighting_run = None, 0
    else:
        sighting_run = st.sighting_run + 1
        absence_since = (
            st.absence_since if sighting_run <= AWAY_IGNORED_SIGHTING_TICKS else None
        )

    return replace(
        st,
        window=window,
        run_starts=run_starts,
        last_obs=obs,
        last_tick_utc=now,
        away_run_ticks=away_run,
        clear_run_ticks=clear_run,
        absence_since=absence_since,
        sighting_run=sighting_run,
        conf_sum=st.conf_sum + confidence,
        conf_n=st.conf_n + 1,
    )


def _winner(st: FsmState) -> tuple[State, PauseReason | None] | None:
    if not st.window:
        return None
    counts: dict[tuple[State, PauseReason | None], int] = {}
    for key in st.window:
        counts[key] = counts.get(key, 0) + 1
    top, n = max(counts.items(), key=lambda kv: kv[1])
    if n / len(st.window) >= COMMIT_FRACTION:
        return top
    return None


def step(
    st: FsmState, obs: Observation, now: float, confidence: float = 1.0
) -> tuple[FsmState, list[Segment]]:
    """Advance the machine by one 1 Hz tick."""
    emitted: list[Segment] = []

    # A long gap means the tracker (or the machine) was not running. Do not let
    # a segment span it: close it at the last tick we actually saw.
    if (
        st.last_tick_utc is not None
        and now - st.last_tick_utc > NO_DATA_GAP_S
        and st.state is not None
        and st.state_since is not None
    ):
        if st.pending is not None:
            emitted.append(st.pending)
        emitted.append(
            Segment(
                start_utc=st.state_since,
                end_utc=st.last_tick_utc,
                state=st.state,
                paused_reason=st.paused_reason,
                confidence=st.mean_confidence,
            )
        )
        st = FsmState()

    st = _record_tick(st, obs, now, confidence)

    # --- Manual pause: highest priority, commits immediately. ---------------
    if obs is Control.MANUAL_PAUSE:
        if not st.is_manual_paused:
            st, more = _commit(st, Activity.PAUSED, PauseReason.MANUAL, now, now)
            emitted += more
        return _emit_pending_if_due(st, now, emitted)

    if st.is_manual_paused:
        # First real observation after resume. We have no evidence older than
        # this tick, so commit straight to what we see.
        state, reason = implied(obs)
        st, more = _commit(st, state, reason, now, now)
        emitted += more
        return _emit_pending_if_due(st, now, emitted)

    # --- Covered: the physical pause switch. Never reads as away. -----------
    if obs is Control.COVERED:
        if not st.is_covered_paused:
            at = st.run_starts.get(Activity.PAUSED, now)
            st, more = _commit(st, Activity.PAUSED, PauseReason.COVERED, at, now)
            emitted += more
        return _emit_pending_if_due(st, now, emitted)

    if st.is_covered_paused:
        if st.clear_run_ticks >= COVERED_CLEAR_TICKS:
            state, reason = implied(obs)
            at = st.run_starts.get(state, now)
            st, more = _commit(st, state, reason, at, now)
            emitted += more
        return _emit_pending_if_due(st, now, emitted)

    # --- Normal dwell: a candidate needs >= 70% of the last 10 ticks. -------
    win = _winner(st)
    if win is not None:
        state, reason = win
        already = st.state is state and st.paused_reason is reason
        # AWAY needs a full minute of absence on top of the window rule --
        # stepping out of frame for 20 s is not leaving. The minute is counted
        # from absence_since, so one isolated false sighting does not start it
        # again (two in a row do: that is someone coming back).
        absent_for = now - st.absence_since if st.absence_since is not None else 0.0
        away_ok = (
            state is not Activity.AWAY
            or st.state is None
            or absent_for >= AWAY_CONSECUTIVE_S
        )
        if not already and away_ok:
            at = st.run_starts.get(state, now)
            if state is Activity.AWAY and st.absence_since is not None:
                at = st.absence_since
            st, more = _commit(st, state, reason, at, now)
            emitted += more

    return _emit_pending_if_due(st, now, emitted)


def _emit_pending_if_due(
    st: FsmState, now: float, emitted: list[Segment]
) -> tuple[FsmState, list[Segment]]:
    """Release the pending segment once its successor has proven itself."""
    if st.pending is None or st.state_since is None:
        return st, emitted
    successor_age = now - st.state_since
    exempt = st.state in EXEMPT_FROM_MINIMUM
    if exempt or successor_age >= MIN_SEGMENT_S:
        emitted.append(st.pending)
        st = replace(st, pending=None)
    return st, emitted


def flush(st: FsmState, now: float) -> tuple[FsmState, list[Segment]]:
    """Close everything out at `now` (clean shutdown)."""
    emitted: list[Segment] = []
    if st.pending is not None:
        emitted.append(st.pending)
        st = replace(st, pending=None)
    if st.state is not None and st.state_since is not None and now > st.state_since:
        emitted.append(
            Segment(
                start_utc=st.state_since,
                end_utc=now,
                state=st.state,
                paused_reason=st.paused_reason,
                confidence=st.mean_confidence,
            )
        )
        st = replace(st, state=None, paused_reason=None, state_since=None)
    return st, emitted


def _outside(seg: Segment, start: float, end: float) -> list[Segment]:
    """The parts of `seg` that lie outside [start, end)."""
    pieces: list[Segment] = []
    if seg.start_utc < start:
        pieces.append(replace(seg, end_utc=min(seg.end_utc, start)))
    if seg.end_utc > end:
        pieces.append(replace(seg, start_utc=max(seg.start_utc, end)))
    return pieces


def forget(
    st: FsmState, start: float, end: float, now: float
) -> tuple[FsmState, list[Segment]]:
    """Drop whatever the machine still holds inside [start, end).

    The user deleted that span. The stored segments are clipped by the database;
    this does the same for the two segments that are not stored yet -- the
    pending one and the one in progress -- so neither can come back later with
    a start time from before the deletion. Returns the pieces that lie outside
    the span, to be stored now.
    """
    emitted: list[Segment] = []
    pending = st.pending
    pending_hit = (
        pending is not None and pending.start_utc < end and pending.end_utc > start
    )
    open_hit = (
        st.state is not None
        and st.state_since is not None
        and st.state_since < end
        and now > start
    )
    if not (pending_hit or open_hit):
        return st, emitted

    if pending is not None:
        # Pending is only held back so that a blip after it can still be
        # absorbed. Once anything around it is deleted, settle it as it stands.
        emitted += _outside(pending, start, end)
        st = replace(st, pending=None)

    if not open_hit:
        return st, emitted

    if st.state_since < start:
        emitted.append(
            Segment(
                start_utc=st.state_since,
                end_utc=start,
                state=st.state,
                paused_reason=st.paused_reason,
                confidence=st.mean_confidence,
            )
        )
    if end <= now:
        # The deleted span lies in the past: carry on from where it ends.
        return replace(st, state_since=end), emitted
    # It reaches the present. Start over on the next observation.
    return FsmState(), emitted

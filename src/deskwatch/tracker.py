"""The tracker process: capture -> perceive -> classify -> FSM -> SQLite.

Two rhythms share one loop:

  * The **tick**, once a second, always. It looks for people and objects at
    full size, decides the activity, steps the state machine and writes the
    record. Everything that is stored as "what you were doing" comes from here.
  * The **fast look**, several times a second in between. It looks for people
    only, on a smaller picture, and feeds the live view: where the head points,
    what the hands are doing. Its finished runs ("looked left for 3 s") are
    stored at the next tick.

Everything that could block (capture, hotkey, sending the live feed) lives on
its own thread; the loop itself only ever does bounded work.
"""

from __future__ import annotations

import json
import logging
import signal
import threading
import time
from pathlib import Path

from . import camera as cam
from . import db
from .activities import Activity
from .config import HEARTBEAT_S, NO_DATA_GAP_S, TICK_S, Config
from .detector import Perception, resolve_weights
from .face import FaceReader
from .fsm import Control, FsmState, PauseReason, Segment, flush, forget, step
from .hands import HandReader
from .hotkey import HotkeyListener, NullHotkey
from .livefeed import LiveFeed, NullPublisher, Publisher, describe_activity
from .observations import Observer, frame_stats, motion_energy
from .ovrun import CACHE_DIR_NAME
from .rollups import format_clock, format_duration

log = logging.getLogger(__name__)

#: The clock the loop paces itself on. It only ever runs forwards, whatever is
#: done to the system clock -- and unlike time.monotonic on Windows (before
#: Python 3.13, where that one moves in 15.6 ms steps) it is fine enough to
#: time thirty looks a second.
def _clock() -> float:
    return time.perf_counter()

#: A tracker killed mid-pause comes back paused if it is restarted within this
#: long -- which covers every crash-and-restart, and nothing that looks like a
#: new day. See Tracker._was_paused_when_killed.
PAUSE_SURVIVES_RESTART_S = 600

#: The system clock jumping back by more than this is a clock change (someone
#: set it, or a large time-sync correction), not jitter. What was in progress
#: is closed where it was last observed and recording starts over on the new
#: clock -- a segment cannot end before it began.
CLOCK_STEP_BACK_S = 5.0

#: With nobody in view for this long, the fast look slows right down: an empty
#: room does not need watching twelve times a second.
EMPTY_AFTER_S = 5.0


class Tracker:
    def __init__(
        self,
        data_dir: Path,
        config: Config,
        source=None,
        perception=None,
        hotkey=None,
        publisher=None,
    ) -> None:
        self.data_dir = data_dir
        self.config = config
        self.conn = db.connect(data_dir / "deskwatch.db")
        db.init_db(self.conn)

        self.source = source or cam.Camera(
            config.camera_index, config.max_capture_width, config.max_capture_height
        )
        self.capture = cam.CaptureThread(self.source)
        self.observer = Observer(config)

        if perception is None:
            pose = resolve_weights(data_dir, config.pose_weights)
            objects = resolve_weights(data_dir, config.object_weights)
            if pose is None or objects is None:
                raise FileNotFoundError(
                    "Model weights missing. Run `uv run deskwatch setup`."
                )
            perception = Perception(
                pose,
                objects,
                config.person_confidence,
                config.object_confidence,
                accelerator=config.accelerator,
                cache_dir=data_dir / CACHE_DIR_NAME,
            )
        self.perception = perception

        if hotkey is None:
            # hotkey_enabled=false means no global key hook is installed at
            # all -- not merely that its presses are ignored.
            hotkey = (
                HotkeyListener(self.toggle_pause)
                if config.hotkey_enabled
                else NullHotkey()
            )
        self.hotkey = hotkey

        self.fsm = FsmState()
        self.paused = False
        self.running = True
        #: Commands already queued when this tracker started were meant for an
        #: earlier one: a Pause clicked while DeskWatch was off, a shutdown that
        #: outlived the tracker it was sent to. See _handle_commands.
        self._commands_after = db.last_command_id(self.conn)

        #: Set by the hotkey thread, consumed by the tick loop. The hotkey
        #: callback must never touch self.conn: sqlite3 connections are bound to
        #: the thread that created them, and using one cross-thread raises
        #: ProgrammingError. An Event is the whole hand-off.
        self._hotkey_toggle = threading.Event()

        self._prev_small = None
        self._last_heartbeat: float | None = None
        self._last_write = time.time()
        self._fps = 0.0
        self._infer_ms = 0.0
        self._last_tick_at: float | None = None
        self.frame_timeout = TICK_S

        #: The fast look between ticks. It needs a perception that can look
        #: for people on their own; one that can only do everything at once
        #: (the test doubles) gets the once-a-second tracker, as before.
        self.live = (
            LiveFeed()
            if config.live_enabled and hasattr(self.perception, "pose")
            else None
        )
        if publisher is None:
            publisher = (
                Publisher(config.web_host, config.web_port, db.live_key(self.conn))
                if self.live is not None
                else NullPublisher()
            )
        self.publisher = publisher
        self._last_reading = None
        #: Set by a tick that found the lens covered or the room dark: there is
        #: nothing for the fast look to look at until a tick says otherwise.
        self._blind = False
        self._person_seen_at = _clock()
        self._live_fps = 0.0

        #: The face and hand models: finer detail for the live view. Both are
        #: optional -- a missing model file, or OpenVINO not being installed,
        #: just means that detail is not there.
        self.face: FaceReader | None = None
        self.hands: HandReader | None = None
        if self.live is not None:
            face_model = resolve_weights(data_dir, config.face_model)
            if config.live_face and face_model is not None:
                self.face = FaceReader(face_model, data_dir / CACHE_DIR_NAME)
            hand_model = resolve_weights(data_dir, config.hand_model)
            if config.live_hands and hand_model is not None:
                self.hands = HandReader(hand_model, data_dir / CACHE_DIR_NAME)
        self._hands_at = float("-inf")
    # -- lifecycle ---------------------------------------------------------

    def run(self) -> None:
        signal.signal(signal.SIGINT, self._signal)
        signal.signal(signal.SIGTERM, self._signal)
        if hasattr(signal, "SIGBREAK"):
            # Windows: the supervisor sends CTRL_BREAK_EVENT, which arrives
            # here as SIGBREAK. Without this handler a Windows shutdown is a
            # hard kill and the open segment is lost to crash recovery.
            signal.signal(signal.SIGBREAK, self._signal)

        resume_paused = self._was_paused_when_killed()
        rec = db.recover_open_segment(self.conn)
        if rec.closed_segment:
            log.warning(
                "recovered an orphaned segment, closed at the last heartbeat (%s)",
                format_clock(rec.closed_segment.end_utc),
            )
        db.prune(self.conn, time.time())

        if resume_paused:
            # You paused it, and then the tracker died without being asked to
            # stop. Coming back with the camera on would undo your pause behind
            # your back, so it comes back paused and says so.
            #
            # Written down again before anything else can fail: recovery has
            # just cleared the marker this was read from, and a restart that
            # dies while loading the models must not forget the pause.
            self.paused = True
            self._remember_pause(time.time())

        self.perception.load()
        if self.face is not None and not self.face.load():
            self.face = None
        if self.hands is not None and not self.hands.load():
            self.hands = None
        self.hotkey.start()
        self.publisher.start()

        if resume_paused:
            log.warning(
                "the tracker was paused when it was last killed; staying paused. "
                "Resume from the dashboard or with `deskwatch resume`."
            )
        else:
            # Touch the camera from the main thread first, so macOS can put its
            # permission prompt up -- the capture thread cannot spin the main
            # run loop.
            if not cam.prime_authorization(self.config.camera_index):
                log.warning(
                    "camera %d did not open.\n%s",
                    self.config.camera_index,
                    cam.PERMISSION_HELP,
                )
            self.capture.start()
        zones = self.config.zone_objects()
        log.info(
            "tracker started (camera %d, %d zones: %s)",
            self.config.camera_index,
            len(zones),
            ", ".join(f"{z.name}[{z.kind}]" for z in zones) or "NONE",
        )
        if not zones:
            log.warning(
                "no zones drawn: sitting in front of the camera counts as being "
                "at the desk; sleeping, cooking and the like need zones. "
                "Run `uv run deskwatch calibrate` to draw them."
            )

        try:
            self._loop()
        finally:
            self._shutdown()

    def _was_paused_when_killed(self) -> bool:
        """True if the last tracker died mid-pause instead of shutting down.

        A clean shutdown clears the open segment from the status row; a crash
        or a hard kill leaves it there. Only the second case restores the
        pause, and only when the restart follows closely: stopping DeskWatch
        and starting it again is a deliberate fresh start, and so is switching
        the computer on the next morning. Both begin unpaused -- a pause that
        silently outlived the night would cost a day of tracking.
        """
        row = db.read_status(self.conn)
        return bool(
            row is not None
            and row["paused"]
            and row["open_segment_start_utc"] is not None
            and row["updated_utc"] is not None
            and time.time() - row["updated_utc"] <= PAUSE_SURVIVES_RESTART_S
        )

    def _remember_pause(self, now: float) -> None:
        """Leave the status row saying "paused, and not shut down"."""
        db.write_status(
            self.conn,
            state=Activity.PAUSED,
            paused_reason=PauseReason.MANUAL,
            state_since_utc=now,
            reading=None,
            open_segment_start_utc=now,
            pending=None,
            camera_status=cam.CAMERA_RELEASED,
            fps=0.0,
            paused=True,
            now=now,
        )

    def _signal(self, signum, frame) -> None:
        log.info("signal %s received, shutting down", signum)
        self.running = False

    def _close_open(self, at: float) -> None:
        """Store what the machine is holding, ending at `at`, and start it over."""
        self.fsm, segments = flush(self.fsm, at)
        for seg in segments:
            self._store(seg)
        self.fsm = FsmState()

    def _shutdown(self) -> None:
        now = time.time()
        # What is in progress ends where the observations ended. On an ordinary
        # stop that is now; with a camera that has been gone for a while it is
        # the last frame, not the moment someone pressed stop.
        last = self.fsm.last_tick_utc
        ended = now if last is None else min(now, last + TICK_S)
        self._close_open(ended)
        self._stop_watching(ended)
        self._store_moments()
        if self.live is not None:
            self.publisher.offer(self.live.status_message(now, cam.TRACKER_STOPPED, self.paused))
        self.publisher.stop()
        # We are stopping, whichever way we were asked. A shutdown request
        # that lost the race to a signal must not be left lying in the queue.
        db.discard_commands(self.conn, "shutdown", now)
        self.capture.stop()
        self.hotkey.stop()
        for reader in (self.face, self.hands):
            if reader is not None:
                reader.close()
        db.write_status(
            self.conn,
            state=None,
            paused_reason=None,
            state_since_utc=None,
            reading=None,
            open_segment_start_utc=None,
            pending=None,
            camera_status=cam.TRACKER_STOPPED,
            fps=0.0,
            paused=self.paused,
            now=now,
        )
        self.conn.close()
        log.info("tracker stopped cleanly")

    # -- the loop ----------------------------------------------------------

    def _loop(self) -> None:
        # Paced on a clock that only runs forwards. The wall clock can be set back, and a
        # loop that waited for it to catch up would stop ticking -- no
        # recording, no pause, no status -- for as long as the change was big.
        next_tick = _clock()
        next_fast = next_tick
        while self.running:
            elapsed = _clock()
            if elapsed >= next_tick:
                next_tick = max(elapsed + TICK_S, next_tick + TICK_S)
                try:
                    self._tick(time.time())
                except Exception:
                    log.exception("tracker tick failed")
                    raise  # let the supervisor restart us; never fail silently
                interval = self._fast_interval()
                # The camera thread pulls no faster than anything reads.
                self.capture.interval = min(cam.CAPTURE_INTERVAL_S, interval)
                next_fast = _clock() + interval
                continue

            fast = self.live is not None and not self.paused and not self._blind
            if fast and elapsed >= next_fast:
                interval = self._fast_interval()
                next_fast = elapsed + interval
                # The tick is due any moment and looks at everything anyway.
                if next_tick - elapsed > interval / 2:
                    try:
                        self._fast_look(time.time(), min(interval, next_tick - elapsed))
                    except Exception:
                        log.exception("tracker fast look failed")
                        raise
                continue

            wake = min(next_tick, next_fast) if fast else next_tick
            time.sleep(max(0.0, min(wake - elapsed, TICK_S)))

    def _fast_interval(self) -> float:
        """Seconds between fast looks, for how things stand right now."""
        cfg = self.config
        if _clock() - self._person_seen_at > EMPTY_AFTER_S:
            rate = cfg.live_fps_empty
        elif self.publisher.viewers > 0:
            rate = cfg.live_fps
        else:
            rate = cfg.live_fps_background
        return 1.0 / max(rate, 0.5)

    def _fast_look(self, now: float, wait: float) -> None:
        """Between ticks: people only, on a smaller picture, for the live view."""
        frame = self.capture.latest(timeout=wait)
        if frame is None:
            return
        started = time.perf_counter()
        people, postures = self.perception.pose(frame, self.config.live_imgsz)
        face = self._read_details(now, frame, people)
        took = (time.perf_counter() - started) * 1000.0
        h, w = frame.shape[:2]
        del frame  # explicit: the frame does not outlive this look
        self._publish(now, people, postures, w / h, took, face)

    def _read_details(self, now: float, frame, people):
        """The face and hands of the person the live view follows.

        Returns the face reading (or None). Hands are looked for less often --
        they cost more and change less -- and handed straight to the live feed.
        """
        if self.face is None and self.hands is None:
            return None
        index = self.live.choose(people)
        if index is None:
            return None
        person = people[index]
        face = None
        if self.face is not None:
            face = self.face.read(frame, person.keypoints, now)
            if not self.face.ready:
                self.face = None  # it failed and switched itself off
        if self.hands is not None:
            every = 1.0 / max(self.config.live_hands_fps, 0.2)
            if not 0 <= now - self._hands_at < every:
                self._hands_at = now
                box = (person.x1, person.y1, person.x2, person.y2)
                self.live.saw_hands(now, self.hands.read(frame, person.keypoints, box))
                if not self.hands.ready:
                    self.hands = None
        return face

    def _publish(
        self, now: float, people, postures, aspect: float, took_ms: float, face=None
    ) -> None:
        if people:
            self._person_seen_at = _clock()
        _, message = self.live.frame(
            now, people, postures, aspect, took_ms=took_ms, face=face
        )
        message["activity"] = describe_activity(
            self.fsm.state, self.fsm.state_since, self._last_reading
        )
        message["engine"] = getattr(self.perception, "backend", None)
        self._live_fps = message.get("fps", 0.0)
        self.publisher.offer(message)

    def _stop_watching(self, at: float) -> None:
        """Nothing is being looked at any more: close the live runs at `at`."""
        if self.live is not None:
            self.live.stop(at)

    def _store_moments(self) -> None:
        if self.live is None:
            return
        runs = self.live.drain()
        if runs:
            db.insert_moments(self.conn, runs)

    def _tick(self, now: float) -> None:
        if self._last_tick_at is not None and now > self._last_tick_at:
            inst = 1.0 / (now - self._last_tick_at)
            self._fps = inst if self._fps == 0 else 0.8 * self._fps + 0.2 * inst
        self._last_tick_at = now

        last = self.fsm.last_tick_utc
        if last is not None and last - now > CLOCK_STEP_BACK_S:
            log.warning(
                "the system clock went back by %.0f s; closing what was in "
                "progress where it was last observed",
                last - now,
            )
            self._close_open(last)
            self._stop_watching(last)
            self._last_heartbeat = None

        self._handle_commands(now)

        self._tick_now = now
        reading = self._observe()
        self._last_reading = reading
        self._blind = reading is not None and reading.observation in (
            Control.COVERED,
            Activity.UNOBSERVED,
        )
        if self.live is not None and (reading is None or self.paused or self._blind):
            # No picture to read: paused, no camera, lens covered, or dark.
            self._stop_watching(now)
            status = cam.CAMERA_RELEASED if self.paused else self.capture.status
            if self._blind:
                status = "covered" if reading.observation is Control.COVERED else "dark"
            self.publisher.offer(self.live.status_message(now, status, self.paused))
        self._store_moments()
        if reading is None:
            # No camera, so no honest observation. Do not tick the FSM and do not
            # heartbeat: the span must render as "tracker off", never as "away".
            last = self.fsm.last_tick_utc
            if last is not None and now - last > NO_DATA_GAP_S:
                # Blind for longer than a gap. Whatever was in progress ended
                # with the last frame; leaving it open would credit the whole
                # outage to it the moment the tracker is stopped.
                self._close_open(last)
            self._write_status(now, None)
            return

        self.fsm, segments = step(
            self.fsm, reading.observation, now, reading.confidence
        )
        for seg in segments:
            self._store(seg)

        self._write_status(now, reading)

        beat = self._last_heartbeat
        if beat is None or not 0 <= now - beat < HEARTBEAT_S:
            db.write_heartbeat(
                self.conn, now, self._fps, self.capture.queue.qsize(), now - self._last_write
            )
            self._last_heartbeat = now
            # The log says how the tracker is doing, never what you were doing:
            # "Delete" in the dashboard has to be able to mean it. The activity
            # detail is there for debugging, at DEBUG (DESKWATCH_LOG_LEVEL).
            log.info(
                "heartbeat fps=%.2f live=%.1f inference=%.0fms camera=%s",
                self._fps,
                self._live_fps,
                self._infer_ms,
                self.capture.status,
            )
            log.debug(
                "heartbeat detail state=%s saw=%s (%.0f%%) posture=%s zones=%s",
                self.fsm.state.value if self.fsm.state else "-",
                reading.observation.value,
                reading.confidence * 100,
                reading.posture,
                "/".join(reading.zones) or "-",
            )

    def _observe(self):
        if self.paused:
            from .observations import Reading

            return Reading(
                Control.MANUAL_PAUSE, 1.0, "paused by you", "-", (), (), 0, 0.0
            )

        started = time.time()
        frame = self.capture.latest(timeout=self.frame_timeout)
        if frame is None:
            return None

        people, postures, objects = self.perception.perceive(frame)
        mean, std = frame_stats(frame)
        motion, self._prev_small, diff = motion_energy(frame, self._prev_small)
        reading = self.observer.observe(
            mean, std, people, postures, objects, motion, dt=TICK_S, diff=diff
        )

        ms = (time.time() - started) * 1000.0
        self._infer_ms = ms if self._infer_ms == 0 else 0.8 * self._infer_ms + 0.2 * ms
        if self.live is not None and reading.observation not in (
            Control.COVERED,
            Activity.UNOBSERVED,
        ):
            # The tick's frame is a live frame too, and the only one that
            # knows what objects are about.
            h, w = frame.shape[:2]
            now = getattr(self, "_tick_now", None) or time.time()
            self.live.saw_objects(now, objects)
            face = self._read_details(now, frame, people)
            self._publish(now, people, postures, w / h, ms, face)
        del frame  # explicit: the frame does not outlive this tick
        return reading

    # -- persistence -------------------------------------------------------

    def _store(self, seg: Segment) -> None:
        db.insert_segment(self.conn, seg)
        self._last_write = time.time()
        log.debug(
            "segment %s %s-%s (%s, %.0f%% sure)%s",
            seg.state.value,
            format_clock(seg.start_utc),
            format_clock(seg.end_utc),
            format_duration(seg.duration_s),
            seg.confidence * 100,
            f" reason={seg.paused_reason.value}" if seg.paused_reason else "",
        )

    def _write_status(self, now: float, reading) -> None:
        db.write_status(
            self.conn,
            state=self.fsm.state,
            paused_reason=self.fsm.paused_reason,
            state_since_utc=self.fsm.state_since,
            reading=reading,
            open_segment_start_utc=self.fsm.state_since,
            pending=self.fsm.pending,
            camera_status=cam.CAMERA_RELEASED if self.paused else self.capture.status,
            fps=self._fps,
            paused=self.paused,
            now=now,
        )

    # -- commands ----------------------------------------------------------

    def _handle_commands(self, now: float) -> None:
        if self._hotkey_toggle.is_set():
            self._hotkey_toggle.clear()
            log.info("command: toggle_pause (hotkey)")
            self.set_paused(not self.paused, now)
        for row in db.take_commands(self.conn, now):
            command = row["command"]
            if row["id"] <= self._commands_after:
                # Queued before this process started, so addressed to a tracker
                # that is already gone. Obeying a leftover shutdown would make
                # every start exit at once; obeying a leftover Pause would
                # switch tracking off days after someone clicked it; and a
                # leftover "forget" would delete what has been recorded since.
                log.info("ignoring a %s command from before this start", command)
                continue
            log.info("command: %s", command)
            if command == "pause":
                self.set_paused(True, now)
            elif command == "resume":
                self.set_paused(False, now)
            elif command == "toggle_pause":
                self.set_paused(not self.paused, now)
            elif command == "shutdown":
                # How the supervisor (and `deskwatch stop`) ask for a clean
                # exit where no signal can reach us.
                self.running = False
            elif command == db.FORGET:
                self._forget(row["argument"], now)
            elif command == "recentre":
                # "The way I am facing now is my screen."
                if self.live is not None:
                    self.live.recentre()
            else:
                log.warning("unknown command: %s", command)

    def _forget(self, argument: str | None, now: float) -> None:
        """The user deleted a span (or everything) in the dashboard.

        The deletion is repeated here first: a segment this tracker stored in
        the instant between the dashboard's delete and this command would
        otherwise survive it. Then the two segments that exist only in memory
        are clipped the same way.
        """
        if argument:
            start, end = (float(v) for v in json.loads(argument))
            db.delete_range(self.conn, start, end, notify=False)
        else:
            start, end = float("-inf"), float("inf")
            db.delete_all(self.conn, notify=False)
        self.fsm, keep = forget(self.fsm, start, end, now)
        for seg in keep:
            self._store(seg)
        if self.live is not None:
            self.live.forget(start, end, now)
        self.publisher.forget(start, end, now)

    def toggle_pause(self) -> None:
        """Called from the hotkey thread. Thread-safe: touches no SQLite."""
        self._hotkey_toggle.set()

    def set_paused(self, paused: bool, now: float | None = None) -> None:
        if paused == self.paused:
            return
        self.paused = paused
        if paused:
            self.capture.stop()  # release the device so other apps can have it
            self._stop_watching(time.time() if now is None else now)
            self.observer.reset()
            self._prev_small = None
            log.info("paused: camera released")
        else:
            self.observer.reset()
            self._prev_small = None
            self.capture.start()
            log.info("resumed: reacquiring camera")


def run(data_dir: Path, config: Config) -> None:
    Tracker(data_dir, config).run()

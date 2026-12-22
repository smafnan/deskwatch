"""The tracker process: capture -> perceive -> classify -> FSM -> SQLite.

The loop ticks once a second, always. Everything that could block (capture,
hotkey) lives on its own thread; the loop itself only ever does bounded work.
"""

from __future__ import annotations

import logging
import signal
import threading
import time
from pathlib import Path

from . import camera as cam
from . import db
from .config import HEARTBEAT_S, TICK_S, Config
from .detector import Perception, resolve_weights
from .fsm import Control, FsmState, Segment, flush, step
from .hotkey import HotkeyListener, NullHotkey
from .observations import Observer, frame_stats, motion_energy
from .rollups import format_clock, format_duration

log = logging.getLogger(__name__)

#: A tracker killed mid-pause comes back paused if it is restarted within this
#: long -- which covers every crash-and-restart, and nothing that looks like a
#: new day. See Tracker._was_paused_when_killed.
PAUSE_SURVIVES_RESTART_S = 600


class Tracker:
    def __init__(
        self,
        data_dir: Path,
        config: Config,
        source=None,
        perception=None,
        hotkey=None,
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
                pose, objects, config.person_confidence, config.object_confidence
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
        #: Commands queued before this moment were meant for an earlier
        #: tracker. See _handle_commands.
        self._started_at = time.time()

        #: Set by the hotkey thread, consumed by the tick loop. The hotkey
        #: callback must never touch self.conn: sqlite3 connections are bound to
        #: the thread that created them, and using one cross-thread raises
        #: ProgrammingError. An Event is the whole hand-off.
        self._hotkey_toggle = threading.Event()

        self._prev_small = None
        self._last_heartbeat = 0.0
        self._last_write = time.time()
        self._fps = 0.0
        self._infer_ms = 0.0
        self._last_tick_at: float | None = None
        self.frame_timeout = TICK_S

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
                "recovered an orphaned %s segment, closed at the last heartbeat (%s)",
                rec.closed_segment.state.value,
                format_clock(rec.closed_segment.end_utc),
            )
        db.prune(self.conn, time.time())

        self.perception.load()
        self.hotkey.start()

        if resume_paused:
            # You paused it, and then the tracker died without being asked to
            # stop. Coming back with the camera on would undo your pause behind
            # your back, so it comes back paused and says so.
            self.paused = True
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
                "no zones drawn: without them only away, moving about and "
                "on-phone can be detected -- no sleeping, no desk, no cooking. "
                "Run `uv run deskwatch calibrate`."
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

    def _signal(self, signum, frame) -> None:
        log.info("signal %s received, shutting down", signum)
        self.running = False

    def _shutdown(self) -> None:
        now = time.time()
        self.fsm, segments = flush(self.fsm, now)
        for seg in segments:
            self._store(seg)
        # We are stopping, whichever way we were asked. A shutdown request
        # that lost the race to a signal must not be left lying in the queue.
        db.discard_commands(self.conn, "shutdown", now)
        self.capture.stop()
        self.hotkey.stop()
        db.write_status(
            self.conn,
            state=None,
            paused_reason=None,
            state_since_utc=None,
            reading=None,
            open_segment_start_utc=None,
            pending=None,
            camera_status=cam.CAMERA_RELEASED,
            fps=0.0,
            paused=self.paused,
            now=now,
        )
        self.conn.close()
        log.info("tracker stopped cleanly")

    # -- the loop ----------------------------------------------------------

    def _loop(self) -> None:
        next_tick = time.time()
        while self.running:
            now = time.time()
            if now < next_tick:
                time.sleep(min(next_tick - now, TICK_S))
                continue
            next_tick = max(now + TICK_S, next_tick + TICK_S)
            try:
                self._tick(now)
            except Exception:
                log.exception("tracker tick failed")
                raise  # let the supervisor restart us; never fail silently

    def _tick(self, now: float) -> None:
        if self._last_tick_at is not None and now > self._last_tick_at:
            inst = 1.0 / (now - self._last_tick_at)
            self._fps = inst if self._fps == 0 else 0.8 * self._fps + 0.2 * inst
        self._last_tick_at = now

        self._handle_commands(now)

        reading = self._observe()
        if reading is None:
            # No camera, so no honest observation. Do not tick the FSM and do not
            # heartbeat: the span must render as "tracker off", never as "away".
            self._write_status(now, None)
            return

        self.fsm, segments = step(
            self.fsm, reading.observation, now, reading.confidence
        )
        for seg in segments:
            self._store(seg)

        self._write_status(now, reading)

        if now - self._last_heartbeat >= HEARTBEAT_S:
            db.write_heartbeat(
                self.conn, now, self._fps, self.capture.queue.qsize(), now - self._last_write
            )
            self._last_heartbeat = now
            log.info(
                "heartbeat state=%s saw=%s (%.0f%%) posture=%s zones=%s "
                "fps=%.2f inference=%.0fms camera=%s",
                self.fsm.state.value if self.fsm.state else "-",
                reading.observation.value,
                reading.confidence * 100,
                reading.posture,
                "/".join(reading.zones) or "-",
                self._fps,
                self._infer_ms,
                self.capture.status,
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
        del frame  # explicit: the frame does not outlive this tick
        return reading

    # -- persistence -------------------------------------------------------

    def _store(self, seg: Segment) -> None:
        db.insert_segment(self.conn, seg)
        self._last_write = time.time()
        log.info(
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
            self.set_paused(not self.paused)
        for row in db.take_commands(self.conn, now):
            command = row["command"]
            log.info("command: %s %s", command, row["argument"] or "")
            if command == "pause":
                self.set_paused(True)
            elif command == "resume":
                self.set_paused(False)
            elif command == "toggle_pause":
                self.set_paused(not self.paused)
            elif command == "shutdown":
                # How the supervisor (and `deskwatch stop`) ask for a clean
                # exit where no signal can reach us. A shutdown queued before
                # this process started was addressed to a tracker that is
                # already gone -- obeying it would make every start exit at
                # once.
                if row["created_utc"] >= self._started_at:
                    self.running = False
                else:
                    log.info("ignoring a stale shutdown command")
            else:
                log.warning("unknown command: %s", command)

    def toggle_pause(self) -> None:
        """Called from the hotkey thread. Thread-safe: touches no SQLite."""
        self._hotkey_toggle.set()

    def set_paused(self, paused: bool) -> None:
        if paused == self.paused:
            return
        self.paused = paused
        if paused:
            self.capture.stop()  # release the device so other apps can have it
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

"""Camera capture.

Frames live in memory and are discarded. Nothing in this module writes an image:
there is no cv2.imwrite and no cv2.VideoWriter anywhere in DeskWatch, by design.

The capture thread must never block, so it pushes into a bounded queue and drops
the oldest frame when the consumer falls behind. A stale frame is worthless to a
1 Hz presence tracker; a stalled capture thread is a bug.
"""

from __future__ import annotations

import logging
import queue
import sys
import threading
import time
from typing import Protocol

log = logging.getLogger(__name__)

RECONNECT_MIN_S = 1.0
RECONNECT_MAX_S = 60.0
#: Frames to discard after opening, while auto-exposure settles.
WARMUP_FRAMES = 5

#: How often the capture thread pulls a frame.
#:
#: Inference consumes exactly one frame per second, so reading at the camera's
#: native ~30 fps means decoding ~29 full-resolution frames a second purely to
#: throw them away -- which measured at 22-24% of a core, over the 15% budget.
#: Pulling at 5 Hz cuts that decode work by ~6x while still handing the FSM a
#: frame that is at most 200 ms old, which is far fresher than a 1 Hz presence
#: tracker can use. This is not motion-gating or low-power sampling: the FSM
#: still ticks at 1 Hz on a fresh frame, every second, unconditionally.
CAPTURE_INTERVAL_S = 0.2
#: The live view asks for a shorter interval while someone is being watched
#: (CaptureThread.interval). Never shorter than this, whatever is asked: a
#: source that answers instantly must not spin a core.
MIN_CAPTURE_INTERVAL_S = 1 / 60

CAMERA_OK = "ok"
CAMERA_BUSY = "busy"
CAMERA_DISCONNECTED = "disconnected"
CAMERA_RELEASED = "released"
#: Written to the status row by a tracker that is shutting down cleanly. Not a
#: state of the camera: it is how the dashboard knows at once that nothing is
#: running, instead of waiting for the status to go stale.
TRACKER_STOPPED = "stopped"


def _backends() -> list[int]:
    """Preferred capture backends, best first."""
    import cv2

    if sys.platform == "darwin":
        return [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]
    if sys.platform == "win32":
        return [cv2.CAP_MSMF, cv2.CAP_DSHOW]
    return [cv2.CAP_V4L2, cv2.CAP_ANY]


class FrameSource(Protocol):
    def open(self) -> bool: ...
    def read(self): ...
    def release(self) -> None: ...


class Camera:
    """A single USB camera, opened at up to 1080p, always read fresh."""

    def __init__(self, index: int, max_width: int = 1920, max_height: int = 1080) -> None:
        self.index = index
        self.max_width = max_width
        self.max_height = max_height
        self._cap = None

    def open(self) -> bool:
        import cv2

        for backend in _backends():
            cap = cv2.VideoCapture(self.index, backend)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.max_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.max_height)
            # Keep the driver from handing us a queued, seconds-old frame.
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, _ = cap.read()
            if not ok:
                cap.release()
                continue

            # The first frames off a webcam are black while the sensor and
            # auto-exposure settle. Without this, every start would look like a
            # covered lens for a couple of seconds and log a spurious PAUSED
            # segment. Burn them here rather than teach the classifier to guess.
            for _ in range(WARMUP_FRAMES):
                cap.read()
                time.sleep(0.05)

            self._cap = cap
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            log.info("camera %d opened at %dx%d (backend %s)", self.index, w, h, backend)
            return True
        return False

    def read(self):
        """Grab-then-retrieve, so each 1 Hz sample is the newest frame, not a stale one."""
        if self._cap is None:
            return None
        if not self._cap.grab():
            return None
        ok, frame = self._cap.retrieve()
        if not ok:
            return None
        return self._fit(frame)

    def _fit(self, frame):
        """Shrink a frame the driver made bigger than it was asked for.

        Asking for 1280x720 is only a request: some cameras (and Windows'
        Media Foundation with some drivers) hand back 1920x1080 regardless.
        Every later step costs in proportion to the pixels, so the size that
        was asked for is enforced here.
        """
        h, w = frame.shape[:2]
        if w <= self.max_width and h <= self.max_height:
            return frame
        import cv2

        scale = min(self.max_width / w, self.max_height / h)
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        # Plain linear: a third of the cost of the "best" shrink, and the models
        # resize the picture again to their own size anyway.
        return cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class FakeCamera:
    """Synthetic frames for tests: a moving bright rectangle is a "person"."""

    def __init__(self, script: list[str], width: int = 640, height: int = 480) -> None:
        """`script` is one entry per read(): person_at_desk | person_in_room |
        empty | black | dim | fail."""
        self.script = script
        self.width = width
        self.height = height
        self.pos = 0
        self._open = False

    def open(self) -> bool:
        self._open = True
        return True

    def read(self):
        import numpy as np

        if not self._open or self.pos >= len(self.script):
            return None
        kind = self.script[self.pos]
        self.pos += 1

        if kind == "fail":
            return None
        if kind == "black":
            # Lens covered: near-zero mean, near-zero variance.
            return np.zeros((self.height, self.width, 3), dtype=np.uint8)
        if kind == "dim":
            # Lights off: dark but still textured, so it reads as UNOBSERVED
            # rather than COVERED. The texture is coarse blocks, not per-pixel
            # noise -- a real unlit room has furniture and edges, and those
            # survive the downscale to 160x120 that the classifier measures on.
            # Per-pixel noise would be averaged away and the frame would look
            # flat, which is a property of the fake, not of a dark room.
            rng = np.random.default_rng(self.pos)
            blocks = rng.integers(5, 55, (12, 16), dtype=np.uint8)
            frame = np.repeat(
                np.repeat(blocks, self.height // 12, axis=0),
                self.width // 16,
                axis=1,
            )
            return np.dstack([frame] * 3)

        frame = np.full((self.height, self.width, 3), 110, dtype=np.uint8)
        if kind == "empty":
            return frame

        # A bright, person-shaped rectangle. Right half of the frame is "the desk".
        cx = int(self.width * (0.75 if kind == "person_at_desk" else 0.25))
        w, h = self.width // 6, self.height // 2
        y1 = self.height // 4
        frame[y1 : y1 + h, max(0, cx - w // 2) : cx + w // 2] = 240
        return frame

    def release(self) -> None:
        self._open = False


class CaptureThread:
    """Reads the camera as fast as it will go, keeping only the newest frame.

    The bounded queue plus drop-oldest is the whole backpressure story: inference
    at 1 Hz is far slower than capture, and we would rather throw a frame away
    than let the capture thread block on a full queue.

    The thread that opens the device is the thread that releases it. stop()
    cannot interrupt an open() that is still in progress (some cameras take
    longer to open than stop() is prepared to wait), so a thread that was told
    to stop lets go of the device itself the moment open() returns.
    """

    #: How long stop() waits for the capture thread before going on without it.
    STOP_JOIN_S = 5.0

    def __init__(self, source: FrameSource) -> None:
        self.source = source
        self.queue: queue.Queue = queue.Queue(maxsize=2)
        self.status = CAMERA_DISCONNECTED
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        #: A thread stop() gave up waiting for. It is still inside open().
        self._lingering: threading.Thread | None = None
        self._backoff = RECONNECT_MIN_S
        #: Seconds between pulls. The tracker shortens this while it is looking
        #: several times a second, and puts it back when it is not.
        self.interval = CAPTURE_INTERVAL_S

    def start(self) -> None:
        # One stop flag per thread. Clearing a shared flag would wake up a
        # thread that had been told to stop but had not noticed yet, and there
        # would be two threads on one device.
        stop = threading.Event()
        previous = self._lingering
        if previous is not None and not previous.is_alive():
            previous = self._lingering = None
        self._stop = stop
        self._thread = threading.Thread(
            target=self._run, args=(stop, previous), name="capture", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout=self.STOP_JOIN_S)
            if thread.is_alive():
                log.warning(
                    "the camera is still opening; it will be released the "
                    "moment that finishes"
                )
                self._lingering = thread
        if self._lingering is None or not self._lingering.is_alive():
            self._lingering = None
            self.source.release()
        self.status = CAMERA_RELEASED
        self._drain()

    def _drain(self) -> None:
        while True:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                return

    def latest(self, timeout: float = 2.0):
        """The newest frame, or None if capture is not currently producing."""
        try:
            frame = self.queue.get(timeout=timeout)
        except queue.Empty:
            return None
        # If more than one is waiting, the reader has fallen behind the camera.
        # Take the newest and let the older ones go: a stale picture is no use.
        while True:
            try:
                frame = self.queue.get_nowait()
            except queue.Empty:
                return frame

    def _run(
        self, stop: threading.Event, previous: threading.Thread | None = None
    ) -> None:
        # An earlier thread may still be inside open(). Wait until it has let
        # go: its release would otherwise close the device under this thread.
        while previous is not None and previous.is_alive():
            previous.join(timeout=0.1)
            if stop.is_set():
                return
        try:
            self._capture(stop)
        finally:
            try:
                self.source.release()
            except Exception:
                log.exception("camera release failed")

    def _report(self, stop: threading.Event, status: str) -> None:
        """Publish the camera state -- unless this thread has been stopped, in
        which case stop() has already said "released" and that stands."""
        if not stop.is_set():
            self.status = status

    def _capture(self, stop: threading.Event) -> None:
        opened = False
        while not stop.is_set():
            if not opened:
                try:
                    opened = self.source.open()
                except Exception:
                    log.exception("camera open failed")
                    opened = False
                if stop.is_set():
                    # Stopped while the device was still opening (a pause, or
                    # a shutdown). Do not report it as working, do not read
                    # from it: _run lets go of it.
                    return
                if not opened:
                    self._report(stop, CAMERA_DISCONNECTED)
                    log.warning(
                        "camera unavailable; retrying in %.0fs "
                        "(is another app using it, or is camera permission off?)",
                        self._backoff,
                    )
                    if stop.wait(self._backoff):
                        return
                    self._backoff = min(self._backoff * 2, RECONNECT_MAX_S)
                    continue
                self._report(stop, CAMERA_OK)
                self._backoff = RECONNECT_MIN_S

            began = time.perf_counter()
            try:
                frame = self.source.read()
            except Exception:
                log.exception("camera read failed")
                frame = None

            if frame is None:
                # Unplugged mid-run, or the device went away. Reopen from scratch.
                log.warning("camera read returned nothing; reopening")
                self.source.release()
                opened = False
                self._report(stop, CAMERA_DISCONNECTED)
                continue

            if not stop.is_set():
                self._offer(frame)
            # Pace the loop, counting the read itself as part of the interval.
            # perf_counter, not monotonic: on Windows (before Python 3.13)
            # monotonic only moves every 15.6 ms, which is half a picture.
            remaining = max(self.interval, MIN_CAPTURE_INTERVAL_S) - (time.perf_counter() - began)
            if remaining > 0.05:
                # wait() returns early on stop, so shutdown stays snappy.
                if stop.wait(remaining):
                    return
            elif remaining > 0:
                # A short wait has to be an exact one, and Event.wait is only
                # good to about 16 ms on Windows: it would turn twelve reads a
                # second into nine.
                time.sleep(remaining)

    def _offer(self, frame) -> None:
        """Never block. If the consumer is behind, throw away the oldest frame."""
        try:
            self.queue.put_nowait(frame)
        except queue.Full:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.queue.put_nowait(frame)
            except queue.Full:
                pass


def prime_authorization(index: int) -> bool:
    """Open the camera once on the MAIN thread, before the capture thread starts.

    macOS asks for camera permission through AVFoundation, and AVFoundation can
    only put that prompt up from the main run loop. Our capture thread is not the
    main thread, so if it is the first thing to touch the device the request dies
    with "can not spin main run loop from other thread" and the user never even
    sees a prompt. Touching the device here, first, is what lets the prompt appear.

    Returns False if the camera could not be opened -- almost always because
    permission has not been granted yet.
    """
    if sys.platform != "darwin":
        return True
    return probe(index)


def probe(index: int, max_width: int = 1920, max_height: int = 1080) -> bool:
    """Really open camera `index`, read a frame, and let go of it again.

    This is the honest answer to "does the camera work?" on every platform --
    unlike prime_authorization, which is a no-op off macOS and so must never be
    used as a health check. The frame is discarded here; nothing is kept.
    """
    c = Camera(index, max_width, max_height)
    try:
        return c.open()
    except Exception:
        log.debug("probing camera %d failed", index, exc_info=True)
        return False
    finally:
        c.release()


def _permission_help() -> str:
    if sys.platform == "darwin":
        grant = (
            "  * Grant camera access: System Settings -> Privacy & Security -> Camera,\n"
            "    and enable it for your terminal (or whatever launches DeskWatch).\n"
        )
    elif sys.platform == "win32":
        grant = (
            "  * Grant camera access: Settings -> Privacy & security -> Camera, and turn\n"
            "    on \"Let desktop apps access your camera\".\n"
        )
    else:
        grant = (
            "  * Check your user can read the device (ls -l /dev/video*); on most\n"
            "    distributions that means being in the `video` group.\n"
        )
    return (
        "Could not open the camera.\n"
        + grant
        + "  * Check no other app is holding the camera.\n"
        "  * Check the camera index in your config (run `deskwatch calibrate`)."
    )


#: What to tell someone whose camera will not open, for the OS they are on.
PERMISSION_HELP = _permission_help()

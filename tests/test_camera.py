"""Camera probing and the help shown when a camera will not open.

No real camera: the device layer is replaced. What is tested is the contract
that `doctor` depends on -- a probe that really tries, and always lets go.
"""

from __future__ import annotations

import sys
import threading
import time

import numpy as np
import pytest

from deskwatch import camera


class ScriptedCamera:
    """Stands in for camera.Camera; records what was asked of it."""

    opens = True
    log: list = []

    def __init__(self, index, max_width=1920, max_height=1080):
        ScriptedCamera.log.append(("init", index, max_width, max_height))

    def open(self):
        ScriptedCamera.log.append("open")
        if isinstance(ScriptedCamera.opens, Exception):
            raise ScriptedCamera.opens
        return ScriptedCamera.opens

    def release(self):
        ScriptedCamera.log.append("release")


@pytest.fixture()
def scripted(monkeypatch):
    ScriptedCamera.opens = True
    ScriptedCamera.log = []
    monkeypatch.setattr(camera, "Camera", ScriptedCamera)
    return ScriptedCamera


def test_probe_opens_the_camera_at_the_given_size_and_lets_go(scripted):
    assert camera.probe(3, 1280, 720) is True
    assert scripted.log == [("init", 3, 1280, 720), "open", "release"]


def test_probe_reports_a_camera_that_will_not_open(scripted):
    scripted.opens = False
    assert camera.probe(0) is False
    assert scripted.log[-1] == "release", "the device is released even on failure"


def test_probe_survives_a_driver_that_raises(scripted):
    scripted.opens = RuntimeError("backend exploded")
    assert camera.probe(0) is False
    assert scripted.log[-1] == "release"


def test_prime_authorization_only_touches_the_camera_on_macos(scripted, monkeypatch):
    """It exists to raise the macOS permission prompt from the main thread.
    Everywhere else it does nothing and returns True -- which is exactly why
    it must never be used to answer "does the camera work?"."""
    monkeypatch.setattr(sys, "platform", "win32")
    assert camera.prime_authorization(0) is True
    monkeypatch.setattr(sys, "platform", "linux")
    assert camera.prime_authorization(0) is True
    assert scripted.log == []

    monkeypatch.setattr(sys, "platform", "darwin")
    scripted.opens = False
    assert camera.prime_authorization(0) is False
    assert "open" in scripted.log


@pytest.mark.parametrize(
    ("platform", "expected"),
    [
        ("darwin", "System Settings"),
        ("win32", "Let desktop apps access your camera"),
        ("linux", "video"),
    ],
)
def test_the_camera_help_is_for_the_os_you_are_on(monkeypatch, platform, expected):
    """It used to give macOS instructions on Windows and Linux."""
    monkeypatch.setattr(sys, "platform", platform)
    text = camera._permission_help()
    assert expected in text
    if platform != "darwin":
        assert "System Settings" not in text


# --------------------------------------------------------------------------
# A camera that is slow to open, and a pause that arrives meanwhile
# --------------------------------------------------------------------------


class SlowCamera:
    """A device whose open() outlasts the time stop() is prepared to wait."""

    def __init__(self, open_takes: float) -> None:
        self.open_takes = open_takes
        self.is_open = False
        self.opening = 0
        self.most_at_once = 0
        self._lock = threading.Lock()

    def open(self) -> bool:
        with self._lock:
            self.opening += 1
            self.most_at_once = max(self.most_at_once, self.opening)
        time.sleep(self.open_takes)
        self.is_open = True
        with self._lock:
            self.opening -= 1
        return True

    def read(self):
        return np.zeros((4, 4, 3), dtype=np.uint8) if self.is_open else None

    def release(self) -> None:
        self.is_open = False


def _capture_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == "capture"]


def _wait_until(condition, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return condition()


def test_a_pause_during_a_slow_open_still_ends_with_the_camera_released():
    """Regression: stop() gave up waiting after a few seconds and reported
    "released". The open() then finished, and the camera stayed on -- while the
    dashboard said paused."""
    slow = SlowCamera(open_takes=0.6)
    capture = camera.CaptureThread(slow)
    capture.STOP_JOIN_S = 0.1
    capture.start()
    time.sleep(0.05)

    capture.stop()  # returns while open() is still running
    assert capture.status == camera.CAMERA_RELEASED

    assert _wait_until(lambda: not _capture_threads()), "the capture thread must end"
    assert slow.is_open is False, "the device was opened after the pause and left on"
    assert capture.status == camera.CAMERA_RELEASED, "a stopped thread must not say ok"
    assert capture.queue.empty()


def test_resuming_during_a_slow_open_never_puts_two_threads_on_the_camera():
    slow = SlowCamera(open_takes=0.5)
    capture = camera.CaptureThread(slow)
    capture.STOP_JOIN_S = 0.1
    capture.start()
    time.sleep(0.05)
    capture.stop()
    capture.start()  # resumed while the first open() is still in progress

    try:
        assert _wait_until(lambda: capture.status == camera.CAMERA_OK)
        assert slow.is_open is True
        assert slow.most_at_once == 1, "two threads opened the device at once"
        assert len(_capture_threads()) == 1
    finally:
        capture.stop()
    assert _wait_until(lambda: not _capture_threads())
    assert slow.is_open is False

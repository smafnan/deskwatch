"""Camera probing and the help shown when a camera will not open.

No real camera: the device layer is replaced. What is tested is the contract
that `doctor` depends on -- a probe that really tries, and always lets go.
"""

from __future__ import annotations

import sys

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

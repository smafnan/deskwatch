"""The privacy guarantee, enforced by the test suite.

No frame, image or video may ever reach the disk -- not as a file, not in a log
line, not in an exception handler. These tests fail the build if that changes.
"""

from __future__ import annotations

import ast
import logging
import re
from pathlib import Path

import numpy as np
import pytest

from deskwatch import logging_setup, paths
from deskwatch.camera import FakeCamera
from deskwatch.observations import frame_stats

SRC = Path(__file__).resolve().parent.parent / "src" / "deskwatch"

#: Any call that could put pixels on disk.
FORBIDDEN_CALLS = {"imwrite", "VideoWriter", "imsave", "imwritemulti"}


def python_files() -> list[Path]:
    return sorted(SRC.rglob("*.py"))


def _called_name(node: ast.Call) -> str | None:
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return None


def test_no_image_writing_calls_anywhere_in_the_source():
    """Parse the AST, so a mention in a docstring is not a false positive and a
    real call cannot hide behind one."""
    offences: list[str] = []
    for path in python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = _called_name(node)
                if name in FORBIDDEN_CALLS:
                    offences.append(f"{path.relative_to(SRC)}:{node.lineno}: {name}()")
    assert offences == [], "image-writing call found:\n" + "\n".join(offences)


def test_no_image_writing_name_is_even_imported():
    offences: list[str] = []
    for path in python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name in FORBIDDEN_CALLS:
                        offences.append(f"{path.relative_to(SRC)}:{node.lineno}: {alias.name}")
    assert offences == []


def test_the_only_imencode_is_the_in_memory_one_used_by_calibration():
    """imencode is fine (it returns bytes), but only calibration should need it."""
    users = [
        p.relative_to(SRC).as_posix()
        for p in python_files()
        if "imencode" in p.read_text(encoding="utf-8")
    ]
    assert users == ["calibrate.py"], f"unexpected imencode use: {users}"


def test_a_traceback_never_leaks_image_data(tmp_path, monkeypatch):
    """Crash while holding a frame; the log must contain text and nothing else."""
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path))
    data_dir = paths.ensure_data_dir()
    log = logging_setup.setup(data_dir, "trap")

    fake = FakeCamera(["person_at_desk"])
    fake.open()
    frame = fake.read()

    try:
        raise RuntimeError("boom while holding a frame")
    except RuntimeError:
        log.exception("tracker tick failed")

    for handler in logging.getLogger().handlers:
        handler.flush()

    text = paths.log_path(data_dir, "trap.log").read_text(encoding="utf-8")
    assert "boom while holding a frame" in text
    assert "Traceback" in text

    # Nothing that looks like pixels, base64 or a numpy dump. (The frame's
    # *shape* is deliberately not forbidden: dimensions are metadata, not
    # pixels, and a legitimate log line may well mention 640x480.)
    assert "data:image" not in text
    assert not re.search(r"[A-Za-z0-9+/]{200,}={0,2}", text), "base64-looking blob in log"
    assert "array([" not in text
    assert "uint8" not in text
    del frame


def test_frame_stats_reads_the_frame_and_returns_only_numbers():
    frame = np.full((480, 640, 3), 100, dtype=np.uint8)
    mean, std = frame_stats(frame)
    assert isinstance(mean, float) and isinstance(std, float)
    assert mean == pytest.approx(100, abs=1)


def test_no_frame_is_written_to_the_data_directory_during_a_run(tmp_path, monkeypatch):
    """After driving the pipeline, the data dir holds only text and a database."""
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path))
    from tests.test_integration import drive, make_tracker

    tracker, fake, _ = make_tracker(tmp_path, ["person_at_desk"] * 60 + ["black"] * 10)
    try:
        drive(tracker, fake, 70)
    finally:
        tracker.conn.close()

    image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".avi", ".mp4", ".mkv", ".npy", ".tiff"}
    found = [p.name for p in tmp_path.rglob("*") if p.suffix.lower() in image_suffixes]
    assert found == [], f"image/video files written to the data dir: {found}"

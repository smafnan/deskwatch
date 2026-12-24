"""The CLI surface: argument wiring and the `doctor` health check.

doctor is the packaged install's self-test, so it must return a non-zero exit
when something is actually wrong (missing models) and zero when the install is
sound, even with soft warnings (no zones, no camera).
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import sys
import time

import pytest

from deskwatch import camera, cli, db, paths, setup_cmd
from deskwatch.activities import Activity
from deskwatch.cli import build_parser, main
from deskwatch.detector import OBJECT_WEIGHTS, POSE_WEIGHTS
from deskwatch.observations import Reading
from deskwatch.singleton import InstanceLock

# -- argument wiring -------------------------------------------------------


def test_start_accepts_open_flag():
    args = build_parser().parse_args(["start", "--open"])
    assert args.open is True


def test_start_defaults_open_false():
    args = build_parser().parse_args(["start"])
    assert args.open is False


def test_doctor_accepts_no_camera_flag():
    args = build_parser().parse_args(["doctor", "--no-camera"])
    assert args.no_camera is True


# -- doctor ----------------------------------------------------------------


def test_doctor_fails_when_models_are_missing(tmp_path, capsys):
    rc = main(["--data-dir", str(tmp_path), "doctor", "--no-camera"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "missing" in out
    assert "Not ready to run" in out


def _write_fake_models(tmp_path, monkeypatch):
    """Create files at the two model paths and pin them to their own hashes, so
    doctor's presence+hash check passes without the real 12 MB weights."""
    for name in (POSE_WEIGHTS, OBJECT_WEIGHTS):
        payload = f"fake {name}".encode()
        (tmp_path / name).write_bytes(payload)
        monkeypatch.setitem(
            setup_cmd.WEIGHTS_SHA256, name, hashlib.sha256(payload).hexdigest()
        )


def test_doctor_passes_with_verified_models_and_zones(tmp_path, monkeypatch, capsys):
    _write_fake_models(tmp_path, monkeypatch)
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "zones": [
                    {"name": "Desk", "kind": "desk",
                     "polygon": [[0, 0], [1, 0], [1, 1]]}
                ]
            }
        )
    )
    rc = main(["--data-dir", str(tmp_path), "doctor", "--no-camera"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "present and verified" in out
    assert "1 drawn" in out


def test_doctor_warns_but_passes_without_zones(tmp_path, monkeypatch, capsys):
    _write_fake_models(tmp_path, monkeypatch)
    rc = main(["--data-dir", str(tmp_path), "doctor", "--no-camera"])
    out = capsys.readouterr().out
    assert rc == 0  # a missing zone is a warning, not a failure
    assert "none drawn" in out


def test_doctor_flags_a_tampered_model(tmp_path, monkeypatch, capsys):
    # File present but hash does not match the pin -> warning, still runnable.
    for name in (POSE_WEIGHTS, OBJECT_WEIGHTS):
        (tmp_path / name).write_bytes(b"not the real weights")
        monkeypatch.setitem(setup_cmd.WEIGHTS_SHA256, name, "0" * 64)
    rc = main(["--data-dir", str(tmp_path), "doctor", "--no-camera"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "not the pinned build" in out


# -- doctor: the camera check must be a real check --------------------------


def _ready_install(tmp_path, monkeypatch):
    _write_fake_models(tmp_path, monkeypatch)
    (tmp_path / "config.json").write_text(
        json.dumps({"zones": [{"name": "Desk", "kind": "desk",
                               "polygon": [[0, 0], [1, 0], [1, 1]]}]})
    )


def _no_prime(index):
    raise AssertionError(
        "doctor used prime_authorization, which is a no-op off macOS and so "
        "says nothing about whether the camera works"
    )


def test_doctor_fails_when_the_camera_will_not_open(tmp_path, monkeypatch, capsys):
    """Regression: on Windows and Linux doctor reported "camera: opens" without
    ever touching the camera, because the function it called only does
    anything on macOS."""
    _ready_install(tmp_path, monkeypatch)
    monkeypatch.setattr(camera, "prime_authorization", _no_prime)
    monkeypatch.setattr(camera, "probe", lambda index, w, h: False)

    rc = main(["--data-dir", str(tmp_path), "doctor"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "will not open" in out


def test_doctor_passes_when_the_camera_delivers_a_frame(tmp_path, monkeypatch, capsys):
    _ready_install(tmp_path, monkeypatch)
    monkeypatch.setattr(camera, "prime_authorization", _no_prime)
    asked = []
    monkeypatch.setattr(camera, "probe", lambda index, w, h: asked.append((index, w, h)) or True)

    rc = main(["--data-dir", str(tmp_path), "doctor"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "opens and delivers a frame" in out
    # Probed at the size the tracker will capture at, not some other mode.
    assert asked == [(0, 1280, 720)]


def test_doctor_asks_a_running_tracker_instead_of_fighting_it_for_the_camera(
    tmp_path, monkeypatch, capsys
):
    _ready_install(tmp_path, monkeypatch)

    def no_probe(*args):
        raise AssertionError("the tracker has the camera; a second open would fail or steal it")

    monkeypatch.setattr(camera, "probe", no_probe)
    conn = db.connect(paths.db_path(tmp_path))
    db.init_db(conn)
    db.write_status(
        conn, state=Activity.AT_DESK, paused_reason=None, state_since_utc=time.time(),
        reading=None, open_segment_start_utc=time.time(), pending=None,
        camera_status=camera.CAMERA_OK, fps=1.0, paused=False, now=time.time(),
    )
    conn.close()

    with InstanceLock(tmp_path, "tracker"):
        rc = main(["--data-dir", str(tmp_path), "doctor"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "the running tracker is getting frames" in out
    assert "tracker: running" in out


def test_doctor_reports_a_running_tracker_that_cannot_get_frames(
    tmp_path, monkeypatch, capsys
):
    _ready_install(tmp_path, monkeypatch)
    conn = db.connect(paths.db_path(tmp_path))
    db.init_db(conn)
    db.write_status(
        conn, state=None, paused_reason=None, state_since_utc=None, reading=None,
        open_segment_start_utc=None, pending=None,
        camera_status=camera.CAMERA_DISCONNECTED, fps=1.0, paused=False, now=time.time(),
    )
    conn.close()

    with InstanceLock(tmp_path, "tracker"):
        rc = main(["--data-dir", str(tmp_path), "doctor"])
    assert rc == 1
    assert "cannot open it" in capsys.readouterr().out


# -- stop / status / pause ---------------------------------------------------


def test_stop_with_nothing_running_says_so_and_succeeds(tmp_path, capsys):
    assert main(["--data-dir", str(tmp_path), "stop"]) == 0
    assert "not running" in capsys.readouterr().out


def test_status_exits_3_when_nothing_is_running(tmp_path, capsys):
    rc = main(["--data-dir", str(tmp_path), "status"])
    out = capsys.readouterr().out
    assert rc == 3
    assert "not running" in out
    assert "Today:" in out


def test_status_describes_a_running_tracker(tmp_path, capsys):
    conn = db.connect(paths.db_path(tmp_path))
    db.init_db(conn)
    now = time.time()
    db.write_status(
        conn, state=Activity.AT_DESK, paused_reason=None, state_since_utc=now - 600,
        reading=Reading(Activity.AT_DESK, 0.9, "seated in the desk zone", "sitting",
                        ("Desk",), (), 1, 0.0),
        open_segment_start_utc=now - 600, pending=None,
        camera_status=camera.CAMERA_OK, fps=1.0, paused=False, now=now,
    )
    conn.close()

    with InstanceLock(tmp_path, "tracker"):
        rc = main(["--data-dir", str(tmp_path), "status"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "At desk" in out
    assert "seated in the desk zone" in out
    assert "90% sure" in out


def test_pause_with_nothing_running_queues_nothing(tmp_path, capsys):
    """A queued pause would not be harmless: it would sit in the database and
    fire the next time the tracker started."""
    rc = main(["--data-dir", str(tmp_path), "pause"])
    assert rc == 1
    assert "not running" in capsys.readouterr().out
    conn = db.connect(paths.db_path(tmp_path))
    db.init_db(conn)
    assert db.take_commands(conn, time.time()) == []
    conn.close()


def test_pause_reaches_a_running_tracker(tmp_path, capsys):
    with InstanceLock(tmp_path, "tracker"):
        assert main(["--data-dir", str(tmp_path), "pause"]) == 0
    conn = db.connect(paths.db_path(tmp_path))
    assert [r["command"] for r in db.take_commands(conn, time.time())] == ["pause"]
    conn.close()


def test_calibrate_refuses_while_deskwatch_runs_and_says_how_to_stop_it(tmp_path, capsys):
    with InstanceLock(tmp_path, "supervisor"), InstanceLock(tmp_path, "tracker"):
        rc = main(["--data-dir", str(tmp_path), "calibrate"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "deskwatch stop" in out


def test_start_refuses_while_calibration_has_the_camera(tmp_path, monkeypatch, capsys):
    _write_fake_models(tmp_path, monkeypatch)
    with InstanceLock(tmp_path, "calibrate"), InstanceLock(tmp_path, "tracker"):
        rc = main(["--data-dir", str(tmp_path), "start"])
    assert rc == 1
    assert "Calibration is open" in capsys.readouterr().out


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "deskwatch" in capsys.readouterr().out


# -- output that cannot crash ------------------------------------------------


def test_a_character_the_console_cannot_show_does_not_crash_a_command(monkeypatch):
    """Piped output on Windows uses the ANSI code page. Python's default is to
    raise on a character it cannot encode -- a traceback from `doctor`."""
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="ascii"))
    cli._tolerant_streams()
    print("zones: none drawn \u2014 \u2713")  # em dash, check mark
    sys.stdout.flush()
    assert b"zones: none drawn" in raw.getvalue()


def test_no_console_at_all_does_not_crash_a_command(monkeypatch):
    """pythonw (a start-at-logon task) has no stdout or stderr: both are None,
    and uvicorn dies on that while starting the dashboard."""
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    cli._tolerant_streams()
    try:
        assert sys.stdout is not None and sys.stderr is not None
        print("goes nowhere, and that is fine")
        print("neither does this", file=sys.stderr)
    finally:
        sys.stdout.close()
        sys.stderr.close()


# --------------------------------------------------------------------------
# The tracker process: idle worker threads, and what goes in its log
# --------------------------------------------------------------------------

IDLE_THREAD_SETTINGS = ("KMP_BLOCKTIME", "OMP_WAIT_POLICY")


@pytest.fixture()
def clean_thread_env():
    before = {name: os.environ.pop(name, None) for name in IDLE_THREAD_SETTINGS}
    yield
    for name, value in before.items():
        os.environ.pop(name, None)
        if value is not None:
            os.environ[name] = value


def test_idle_worker_threads_are_told_to_sleep(clean_thread_env):
    """Measured on Windows: left to its default, the maths library keeps every
    idle worker thread spinning for a fifth of a second after each piece of
    work, which at one frame a second is most of the time -- about 130-170% of
    a core, against about 25% with this set."""
    cli._calm_idle_threads()
    assert os.environ["KMP_BLOCKTIME"] == "0"
    assert os.environ["OMP_WAIT_POLICY"] == "PASSIVE"


def test_a_thread_setting_the_user_chose_is_left_alone(clean_thread_env):
    os.environ["KMP_BLOCKTIME"] = "200"
    cli._calm_idle_threads()
    assert os.environ["KMP_BLOCKTIME"] == "200"


@pytest.fixture()
def restore_logging():
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield
    for h in list(root.handlers):
        if h not in handlers:
            root.removeHandler(h)
            h.close()
    for h in handlers:
        if h not in root.handlers:
            root.addHandler(h)
    root.setLevel(level)


def test_the_tracker_command_applies_it_before_the_models_can_load(
    tmp_path, monkeypatch, clean_thread_env, restore_logging
):
    from deskwatch import tracker

    seen = {}
    monkeypatch.setattr(
        tracker, "run", lambda data_dir, config: seen.update(kmp=os.environ.get("KMP_BLOCKTIME"))
    )
    assert main(["--data-dir", str(tmp_path), "tracker"]) == 0
    assert seen == {"kmp": "0"}


def test_the_log_level_can_be_raised_when_something_needs_debugging(
    tmp_path, monkeypatch, restore_logging
):
    from deskwatch import logging_setup

    monkeypatch.setenv("DESKWATCH_LOG_LEVEL", "debug")
    logging_setup.setup(tmp_path, "trap")
    assert logging.getLogger().level == logging.DEBUG

    monkeypatch.setenv("DESKWATCH_LOG_LEVEL", "nonsense")
    logging_setup.setup(tmp_path, "trap")
    assert logging.getLogger().level == logging.INFO

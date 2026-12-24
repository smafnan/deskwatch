"""The supervisor: what it tells its children, and how it makes them stop.

Both halves were only ever exercised by running DeskWatch for real, which is
how the first bug here survived: `deskwatch --data-dir X start` handed its
children an argument order their own parser rejects, so the tracker and the
dashboard died on startup and were restarted forever.
"""

from __future__ import annotations

import subprocess
import sys
import time

import pytest

from deskwatch import supervisor
from deskwatch.cli import build_parser, main
from deskwatch.detector import OBJECT_WEIGHTS, POSE_WEIGHTS
from deskwatch.singleton import lock_holder

# -- what children are told ------------------------------------------------


@pytest.mark.parametrize("name", ["tracker", "web"])
def test_a_child_can_parse_the_command_line_it_is_given(name):
    command = supervisor.child_command(name, ["--data-dir", "/some/where"])
    assert command[:3] == [sys.executable, "-m", "deskwatch"]
    # The real parser, on the real arguments: this is what the child will run.
    args = build_parser().parse_args(command[3:])
    assert args.command == name
    assert args.data_dir == "/some/where"


def test_a_child_with_the_default_data_dir_gets_no_override():
    command = supervisor.child_command("tracker", [])
    args = build_parser().parse_args(command[3:])
    assert args.command == "tracker"
    assert args.data_dir is None


# -- stopping a child ------------------------------------------------------

#: Ignores every polite signal, so only the stop file (or a kill) ends it.
STUBBORN = (
    "import signal, sys, time\n"
    "from pathlib import Path\n"
    "for name in ('SIGTERM', 'SIGBREAK', 'SIGINT'):\n"
    "    if hasattr(signal, name):\n"
    "        signal.signal(getattr(signal, name), signal.SIG_IGN)\n"
    "flag = Path(sys.argv[1])\n"
    "print('ready', flush=True)\n"
    "while not flag.exists():\n"
    "    time.sleep(0.05)\n"
)


def spawn_stubborn(tmp_path, ask_to_stop=None):
    flag = tmp_path / "please-stop"
    child = supervisor.Child(
        "stubborn", [sys.executable, "-c", STUBBORN, str(flag)], ask_to_stop
    )
    # Popen the way the supervisor does, but with a pipe so we can wait for it
    # to have installed its signal handlers before testing them.
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    child.proc = subprocess.Popen(
        child.args, creationflags=flags, stdout=subprocess.PIPE, text=True
    )
    child.started_at = time.time()
    assert child.proc.stdout.readline().strip() == "ready"
    return child, flag


def test_a_child_asked_through_its_own_channel_stops_without_being_killed(tmp_path):
    """The tracker's case: signals cannot be relied on (no console on Windows),
    so it is asked through a channel of its own and exits by itself."""
    child, flag = spawn_stubborn(tmp_path)
    child.ask_to_stop = flag.touch
    proc = child.proc

    child.terminate()

    assert child.proc is None
    assert proc.returncode == 0, "it must have exited by itself, not been killed"
    proc.stdout.close()


def test_a_child_that_will_not_stop_is_killed_after_the_timeout(tmp_path, monkeypatch):
    monkeypatch.setattr(supervisor, "STOP_TIMEOUT_S", 1.0)
    child, _ = spawn_stubborn(tmp_path)
    proc = child.proc

    started = time.time()
    child.terminate()

    assert child.proc is None
    assert proc.poll() is not None, "a child that ignores every request must not survive"
    assert proc.returncode != 0
    assert time.time() - started < 15
    proc.stdout.close()


def test_a_failing_stop_request_does_not_stop_the_shutdown(tmp_path, monkeypatch):
    """If asking raises (database locked, say), the child is still dealt with."""
    monkeypatch.setattr(supervisor, "STOP_TIMEOUT_S", 1.0)

    def broken():
        raise RuntimeError("could not reach the child")

    child, _ = spawn_stubborn(tmp_path, ask_to_stop=broken)
    proc = child.proc
    child.terminate()
    assert proc.poll() is not None
    proc.stdout.close()


def test_terminating_a_child_that_never_started_is_a_noop():
    supervisor.Child("never", [sys.executable, "-c", "pass"]).terminate()


# -- restart backoff -------------------------------------------------------


def test_a_dead_child_is_restarted_with_growing_backoff():
    child = supervisor.Child("flaky", [sys.executable, "-c", "raise SystemExit(3)"])
    child.spawn(now=100.0)
    child.proc.wait()

    child.check(now=101.0)
    assert child.proc is None
    assert child.next_start == 101.0 + supervisor.BACKOFF_MIN_S
    assert child.backoff == supervisor.BACKOFF_MIN_S * 2

    child.check(now=102.0)  # too early: still backing off
    assert child.proc is None


# -- the whole thing, as real processes ------------------------------------


def test_deskwatch_stop_ends_a_running_supervisor(tmp_path):
    """`start` in one process, `stop` from another, on every platform.

    The children cannot actually work here (the model files are fakes), so they
    crash and are restarted -- which is fine: this is about the supervisor
    noticing the stop request, shutting down, and releasing its lock.
    """
    (tmp_path / POSE_WEIGHTS).write_bytes(b"not a model")
    (tmp_path / OBJECT_WEIGHTS).write_bytes(b"not a model")
    # A port nothing else is using, in case a real DeskWatch runs on this machine.
    (tmp_path / "config.json").write_text('{"web_port": 48752, "camera_index": 99}')

    proc = subprocess.Popen(
        [sys.executable, "-m", "deskwatch", "--data-dir", str(tmp_path), "start"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.time() + 30
        while lock_holder(tmp_path, "supervisor") is None:
            assert proc.poll() is None, "the supervisor exited before taking its lock"
            assert time.time() < deadline, "the supervisor never took its lock"
            time.sleep(0.1)

        assert main(["--data-dir", str(tmp_path), "stop"]) == 0

        assert proc.wait(timeout=30) == 0
        assert lock_holder(tmp_path, "supervisor") is None
        assert not (tmp_path / "stop.request").exists()
    finally:
        if proc.poll() is None:
            supervisor.kill_tree(proc)

"""Finding and stopping a running DeskWatch from the outside.

Real processes holding real locks: the point of control.py is that it only
ever acts on a process that provably holds a DeskWatch lock, so that is what
is tested.
"""

from __future__ import annotations

import subprocess
import sys

from deskwatch import control
from deskwatch.singleton import InstanceLock, lock_holder

#: Holds the given locks. If told to, behaves like the tracker: polls the
#: command queue and exits cleanly when it is asked to shut down.
HOLDER = (
    "import sys, time\n"
    "from pathlib import Path\n"
    "from deskwatch import db, paths\n"
    "from deskwatch.singleton import InstanceLock\n"
    "data_dir, obeys, names = Path(sys.argv[1]), sys.argv[2] == 'obeys', sys.argv[3:]\n"
    "for name in names:\n"
    "    InstanceLock(data_dir, name).acquire()\n"
    "conn = db.connect(paths.db_path(data_dir))\n"
    "db.init_db(conn)\n"
    "print('held', flush=True)\n"
    "while True:\n"
    "    if obeys and any(r['command'] == 'shutdown'\n"
    "                     for r in db.take_commands(conn, time.time())):\n"
    "        raise SystemExit(0)\n"
    "    time.sleep(0.05)\n"
)


def holder(tmp_path, *names, obeys=False) -> subprocess.Popen:
    child = subprocess.Popen(
        [sys.executable, "-c", HOLDER, str(tmp_path),
         "obeys" if obeys else "ignores", *names],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert child.stdout.readline().strip() == "held"
    return child


def end(child: subprocess.Popen) -> None:
    if child.poll() is None:
        child.kill()
    child.wait()
    child.stdout.close()


# -- what is running -------------------------------------------------------


def test_nothing_is_running_in_an_empty_data_dir(tmp_path):
    now = control.running(tmp_path)
    assert not now.any
    assert not now.tracking


def test_running_reports_who_holds_what(tmp_path):
    with InstanceLock(tmp_path, "supervisor"), InstanceLock(tmp_path, "tracker"):
        now = control.running(tmp_path)
        assert now.supervisor and now.tracker and now.tracking
        assert now.web is None
    assert not control.running(tmp_path).any


def test_calibrate_holding_the_tracker_lock_is_not_tracking(tmp_path):
    """calibrate takes the tracker lock to keep the camera to itself. That must
    not read as "DeskWatch is tracking" -- or be stopped as if it were."""
    with InstanceLock(tmp_path, "calibrate"), InstanceLock(tmp_path, "tracker"):
        now = control.running(tmp_path)
        assert now.calibrating
        assert not now.tracking


# -- stopping --------------------------------------------------------------


def test_stop_when_nothing_is_running_is_a_success(tmp_path):
    assert control.stop(tmp_path) is True


def test_an_unsupervised_tracker_is_asked_and_exits_by_itself(tmp_path):
    """It has an open segment to flush, so it must get the chance: asked
    through the command queue, never killed while it is still listening."""
    child = holder(tmp_path, "tracker", obeys=True)
    try:
        assert control.stop(tmp_path) is True
        assert child.wait(timeout=5) == 0, "it must exit on its own, not be killed"
        assert lock_holder(tmp_path, "tracker") is None
    finally:
        end(child)


def test_a_tracker_that_ignores_the_request_is_killed(tmp_path, monkeypatch):
    monkeypatch.setattr(control, "TRACKER_STOP_TIMEOUT_S", 1.0)
    child = holder(tmp_path, "tracker", obeys=False)
    try:
        assert control.stop(tmp_path) is True
        assert child.wait(timeout=10) != 0
        assert lock_holder(tmp_path, "tracker") is None
    finally:
        end(child)


def test_an_orphaned_dashboard_is_stopped_too(tmp_path):
    """Without this a dashboard that lost its supervisor keeps the port, and
    the next `start` can never bring a dashboard up."""
    child = holder(tmp_path, "web")
    try:
        assert control.stop(tmp_path) is True
        child.wait(timeout=10)
        assert lock_holder(tmp_path, "web") is None
    finally:
        end(child)


def test_an_open_calibration_is_left_alone(tmp_path):
    child = holder(tmp_path, "calibrate", "tracker")
    try:
        control.stop_unsupervised(tmp_path)
        assert child.poll() is None, "calibrate is somebody's open browser tab"
        assert control.running(tmp_path).calibrating
    finally:
        end(child)


def test_a_stale_lock_file_never_gets_anything_killed(tmp_path):
    """The file names a live process that is not DeskWatch (a reused pid).
    Nobody holds the lock, so there is nothing to stop -- and the bystander
    must still be alive afterwards."""
    bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        for name in ("supervisor", "tracker", "web"):
            (tmp_path / f"{name}.lock").write_text(str(bystander.pid))
        assert not control.running(tmp_path).any
        assert control.stop(tmp_path) is True
        assert bystander.poll() is None
    finally:
        bystander.terminate()
        bystander.wait()

"""Single-instance lock: liveness probe and atomic (O_EXCL) acquisition.

Two trackers fighting over the camera is the failure this prevents. The lock
must refuse a second holder while the first is alive, but take over a lock left
by a crash. Acquisition is O_EXCL so two racing starts can never both win.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from deskwatch.singleton import AlreadyRunning, InstanceLock, _pid_alive

DEAD_PID = 2**31 - 1  # nothing runs this high; a safe "definitely gone" pid


# -- liveness --------------------------------------------------------------


def test_our_own_process_is_alive():
    assert _pid_alive(os.getpid()) is True


def test_zero_and_negative_pids_are_never_alive():
    assert _pid_alive(0) is False
    assert _pid_alive(-1) is False


def test_a_definitely_dead_pid_is_not_alive():
    assert _pid_alive(DEAD_PID) is False


@pytest.mark.skipif(sys.platform != "win32", reason="Windows liveness probe")
def test_windows_liveness_probe():
    from deskwatch.singleton import _pid_alive_windows

    assert _pid_alive_windows(os.getpid()) is True
    assert _pid_alive_windows(DEAD_PID) is False


# -- acquire / release -----------------------------------------------------


def test_acquire_writes_our_pid_then_release_removes_it(tmp_path):
    lock = InstanceLock(tmp_path, "tracker")
    lock.acquire()
    assert (tmp_path / "tracker.lock").read_text().strip() == str(os.getpid())
    lock.release()
    assert not (tmp_path / "tracker.lock").exists()


def test_a_live_foreign_pid_blocks_acquisition(tmp_path):
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        (tmp_path / "tracker.lock").write_text(str(child.pid))
        with pytest.raises(AlreadyRunning):
            InstanceLock(tmp_path, "tracker").acquire()
    finally:
        child.terminate()
        child.wait()


def test_a_stale_lock_from_a_dead_pid_is_taken_over(tmp_path):
    (tmp_path / "tracker.lock").write_text(str(DEAD_PID))
    lock = InstanceLock(tmp_path, "tracker")
    lock.acquire()  # must succeed by reclaiming the stale lock
    assert (tmp_path / "tracker.lock").read_text().strip() == str(os.getpid())
    lock.release()


def test_a_garbage_lock_file_is_taken_over(tmp_path):
    (tmp_path / "tracker.lock").write_text("not a pid at all")
    lock = InstanceLock(tmp_path, "tracker")
    lock.acquire()
    assert (tmp_path / "tracker.lock").read_text().strip() == str(os.getpid())
    lock.release()


def test_context_manager_releases_on_exit(tmp_path):
    with InstanceLock(tmp_path, "tracker"):
        assert (tmp_path / "tracker.lock").exists()
    assert not (tmp_path / "tracker.lock").exists()

"""Single-instance lock: a real OS file lock, not a pid in a file.

Two trackers fighting over the camera is the failure this prevents. The lock
must refuse a second holder while the first is alive, and must never be fooled
by what a dead process left on disk -- including a pid that the OS has since
handed to an unrelated program, which is exactly what a pid-file lock gets
wrong after a crash or a power cut.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from deskwatch.singleton import (
    AlreadyRunning,
    InstanceLock,
    _pid_alive,
    lock_holder,
    wait_for_exit,
    wait_for_release,
)

DEAD_PID = 2**31 - 1  # nothing runs this high; a safe "definitely gone" pid

#: A child process that takes the lock, says so, and then just sits there.
HOLD_LOCK = (
    "import sys, time\n"
    "from pathlib import Path\n"
    "from deskwatch.singleton import InstanceLock\n"
    "InstanceLock(Path(sys.argv[1]), sys.argv[2]).acquire()\n"
    "print('held', flush=True)\n"
    "time.sleep(60)\n"
)


def hold_lock_in_child(tmp_path, name="tracker") -> subprocess.Popen:
    child = subprocess.Popen(
        [sys.executable, "-c", HOLD_LOCK, str(tmp_path), name],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert child.stdout.readline().strip() == "held"
    return child


def end(child: subprocess.Popen) -> None:
    child.kill()
    child.wait()
    child.stdout.close()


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


def test_wait_for_exit_reports_a_process_that_is_still_there():
    assert wait_for_exit(os.getpid(), timeout=0.0) is False
    assert wait_for_exit(DEAD_PID, timeout=0.0) is True


# -- acquire / release -----------------------------------------------------


def test_acquire_records_our_pid_and_release_gives_the_lock_up(tmp_path):
    lock = InstanceLock(tmp_path, "tracker")
    lock.acquire()
    assert (tmp_path / "tracker.lock").read_text().strip() == str(os.getpid())
    assert lock_holder(tmp_path, "tracker") == os.getpid()
    lock.release()
    assert lock_holder(tmp_path, "tracker") is None


def test_a_second_acquire_is_refused_while_the_first_is_held(tmp_path):
    with InstanceLock(tmp_path, "tracker"):
        with pytest.raises(AlreadyRunning) as exc:
            InstanceLock(tmp_path, "tracker").acquire()
        assert exc.value.pid == os.getpid()


def test_another_process_holding_the_lock_blocks_acquisition(tmp_path):
    child = hold_lock_in_child(tmp_path)
    try:
        assert lock_holder(tmp_path, "tracker") not in (None, os.getpid())
        with pytest.raises(AlreadyRunning):
            InstanceLock(tmp_path, "tracker").acquire()
    finally:
        end(child)


def test_the_lock_dies_with_its_holder_however_it_dies(tmp_path):
    """A hard kill runs no cleanup. The OS still releases the lock, so a
    crashed tracker can never block the restart."""
    child = hold_lock_in_child(tmp_path)
    end(child)  # SIGKILL / TerminateProcess: no atexit, no finally
    assert wait_for_release(tmp_path, "tracker", timeout=5.0)
    with InstanceLock(tmp_path, "tracker"):
        assert lock_holder(tmp_path, "tracker") == os.getpid()


def test_a_stale_file_naming_a_live_pid_is_not_a_lock(tmp_path):
    """The pid-reuse case. After an unclean shutdown the file still names a
    pid; the OS may have given that number to anything. A live pid in the file
    used to mean 'already running' -- and DeskWatch then never started."""
    bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        (tmp_path / "tracker.lock").write_text(str(bystander.pid))
        assert lock_holder(tmp_path, "tracker") is None
        lock = InstanceLock(tmp_path, "tracker")
        lock.acquire()  # must not raise AlreadyRunning
        assert (tmp_path / "tracker.lock").read_text().strip() == str(os.getpid())
        lock.release()
    finally:
        bystander.terminate()
        bystander.wait()


def test_a_stale_lock_from_a_dead_pid_is_taken_over(tmp_path):
    (tmp_path / "tracker.lock").write_text(str(DEAD_PID))
    lock = InstanceLock(tmp_path, "tracker")
    lock.acquire()
    assert (tmp_path / "tracker.lock").read_text().strip() == str(os.getpid())
    lock.release()


def test_a_garbage_lock_file_is_taken_over(tmp_path):
    (tmp_path / "tracker.lock").write_text("not a pid at all")
    lock = InstanceLock(tmp_path, "tracker")
    lock.acquire()
    assert (tmp_path / "tracker.lock").read_text().strip() == str(os.getpid())
    lock.release()


def test_context_manager_releases_on_exit(tmp_path):
    with InstanceLock(tmp_path, "tracker") as lock:
        assert lock.held
        assert lock_holder(tmp_path, "tracker") == os.getpid()
    assert not lock.held
    assert lock_holder(tmp_path, "tracker") is None


def test_locks_with_different_names_do_not_interfere(tmp_path):
    with InstanceLock(tmp_path, "supervisor"), InstanceLock(tmp_path, "tracker"):
        assert lock_holder(tmp_path, "supervisor") == os.getpid()
        assert lock_holder(tmp_path, "tracker") == os.getpid()
        assert lock_holder(tmp_path, "web") is None


def test_lock_holder_is_none_when_there_is_no_lock_file(tmp_path):
    assert lock_holder(tmp_path, "tracker") is None
    assert wait_for_release(tmp_path, "tracker", timeout=0.0) is True

"""Single-instance guard.

Two trackers would fight over the camera, so a second one exits quietly.

The lock is a real operating-system file lock, held for as long as the process
lives and released by the kernel the moment it dies -- however it dies. That is
the whole point: a pid written into a file proves nothing after a crash or a
power cut, because the pid is still on disk and the OS is free to hand the same
number to an unrelated program. A pid-file lock then reports "already running"
for something that is not DeskWatch at all (and DeskWatch silently never
starts), and anything that acts on that pid acts on a stranger. A held lock
cannot be stale, and while it is held its pid cannot have been reused.

The pid is still written into the file, as information: it is how `status`
names the process and how `stop` knows what to wait for.
"""

from __future__ import annotations

import atexit
import logging
import os
import sys
import time
from pathlib import Path

log = logging.getLogger(__name__)

#: The byte that is locked. It sits far past the pid text on purpose: Windows
#: file locks are mandatory, so locking the bytes that hold the pid would stop
#: every other process from reading it.
_LOCK_OFFSET = 1 << 30


class AlreadyRunning(RuntimeError):
    def __init__(self, name: str, pid: int) -> None:
        super().__init__(f"DeskWatch {name} already running (pid {pid or 'unknown'})")
        self.name = name
        self.pid = pid


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        return _pid_alive_windows(pid)
    try:
        os.kill(pid, 0)  # POSIX: signal 0 only checks for existence
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists, owned by someone else
    return True


def _pid_alive_windows(pid: int) -> bool:
    """Liveness probe that never signals.

    os.kill(pid, 0) is NOT safe here: on Windows any sig other than the two
    CTRL events is passed to TerminateProcess, so "checking" a pid would kill
    the running tracker. Ask the kernel instead.
    """
    import ctypes
    from ctypes import wintypes

    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    STILL_ACTIVE = 259
    ERROR_ACCESS_DENIED = 5

    # use_last_error=True is load-bearing: ctypes.get_last_error() reads ctypes'
    # per-thread copy of GetLastError, which is only refreshed after a call
    # through a handle created with this flag. Without it the access-denied
    # branch below would read a stale 0 and always miss -- a live but
    # unopenable (e.g. elevated) process would look dead. argtypes/restype keep
    # the HANDLE full-width on 64-bit Windows instead of ctypes' default 32-bit
    # c_int.
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, wintypes.LPDWORD]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        # Access denied means it exists but is not ours; anything else, gone.
        return ctypes.get_last_error() == ERROR_ACCESS_DENIED
    try:
        code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return code.value == STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


def wait_for_exit(pid: int, timeout: float) -> bool:
    """Wait for a process to go away. True if it did."""
    deadline = time.monotonic() + timeout
    while _pid_alive(pid):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.2)
    return True


# -- the OS lock ------------------------------------------------------------


def _try_lock(fd: int) -> bool:
    """Take the exclusive lock on `fd` without waiting. False if someone has it."""
    try:
        if sys.platform == "win32":
            import msvcrt

            os.lseek(fd, _LOCK_OFFSET, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _unlock(fd: int) -> None:
    try:
        if sys.platform == "win32":
            import msvcrt

            os.lseek(fd, _LOCK_OFFSET, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        log.debug("unlock failed", exc_info=True)


def lock_path(data_dir: Path, name: str) -> Path:
    return data_dir / f"{name}.lock"


def _read_pid(path: Path) -> int:
    try:
        return int(path.read_text(encoding="utf-8").strip() or 0)
    except (ValueError, OSError):
        return 0


def lock_holder(data_dir: Path, name: str) -> int | None:
    """The pid of the process holding the `name` lock, or None if nobody does.

    Asks the OS, never the pid in the file: a lock file left behind by a dead
    process is not a lock. Takes nothing and changes nothing, so `status`,
    `stop` and `doctor` can ask "is it running?" without disturbing the answer.
    """
    path = lock_path(data_dir, name)
    try:
        fd = os.open(path, os.O_RDWR)
    except OSError:
        return None
    try:
        if _try_lock(fd):
            _unlock(fd)
            return None
    finally:
        os.close(fd)

    # Held. The holder writes its pid right after taking the lock, so an empty
    # file here means we looked in that instant; look again.
    for _ in range(10):
        pid = _read_pid(path)
        if pid > 0:
            return pid
        time.sleep(0.05)
    return None


def wait_for_release(data_dir: Path, name: str, timeout: float) -> bool:
    """Wait until nobody holds the `name` lock. True if it was released."""
    deadline = time.monotonic() + timeout
    while lock_holder(data_dir, name) is not None:
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.2)
    return True


class InstanceLock:
    def __init__(self, data_dir: Path, name: str) -> None:
        self.path = lock_path(data_dir, name)
        self.name = name
        self._fd: int | None = None

    @property
    def held(self) -> bool:
        return self._fd is not None

    def acquire(self) -> None:
        # Opening never fails because of a previous holder: the file is not the
        # lock, the OS lock on it is. Whatever the file says -- a dead pid, a
        # live pid, garbage -- only a process that still holds the lock counts.
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        if not _try_lock(fd):
            os.close(fd)
            raise AlreadyRunning(self.name, _read_pid(self.path))
        os.lseek(fd, 0, os.SEEK_SET)
        os.ftruncate(fd, 0)
        os.write(fd, str(os.getpid()).encode("ascii"))
        self._fd = fd
        atexit.register(self.release)

    def release(self) -> None:
        if self._fd is None:
            return
        fd, self._fd = self._fd, None
        try:
            # An empty file is the honest state of an unheld lock. The file
            # itself stays: deleting a lock file races with whoever is opening
            # it next, and two processes can end up each locking a different
            # file of the same name.
            os.ftruncate(fd, 0)
            _unlock(fd)
        except OSError:
            log.debug("lock release failed", exc_info=True)
        finally:
            os.close(fd)

    def __enter__(self) -> InstanceLock:
        self.acquire()
        return self

    def __exit__(self, *exc) -> None:
        self.release()

"""Single-instance guard.

Two trackers would fight over the camera, so a second one exits quietly. The
lock file carries the PID: a stale lock left by a crash is detected and taken
over rather than blocking the restart forever.
"""

from __future__ import annotations

import atexit
import logging
import os
import sys
from pathlib import Path

log = logging.getLogger(__name__)


class AlreadyRunning(RuntimeError):
    def __init__(self, name: str, pid: int) -> None:
        super().__init__(f"DeskWatch {name} already running (pid {pid})")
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
    # unopenable (e.g. elevated) tracker would look dead and get a second
    # instance started on top of it. argtypes/restype keep the HANDLE full-width
    # on 64-bit Windows instead of ctypes' default 32-bit c_int.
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


class InstanceLock:
    def __init__(self, data_dir: Path, name: str) -> None:
        self.path = data_dir / f"{name}.lock"
        self.name = name
        self._held = False

    def acquire(self) -> None:
        # O_EXCL makes creation atomic: two processes racing to start can never
        # both believe they hold the lock. One attempt to clear a stale file,
        # then one retry; if the file reappears, someone else won the race.
        pid = 0
        for attempt in (1, 2):
            try:
                fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
            except FileExistsError:
                try:
                    pid = int(self.path.read_text(encoding="utf-8").strip() or 0)
                except (ValueError, OSError):
                    pid = 0
                if pid and pid != os.getpid() and _pid_alive(pid):
                    raise AlreadyRunning(self.name, pid) from None
                if attempt == 2:
                    raise AlreadyRunning(self.name, pid) from None
                log.info("removing stale %s lock (pid %s)", self.name, pid or "?")
                self.path.unlink(missing_ok=True)
                continue
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(str(os.getpid()))
            self._held = True
            atexit.register(self.release)
            return

    def release(self) -> None:
        if not self._held:
            return
        self._held = False
        try:
            if self.path.exists():
                pid = int(self.path.read_text(encoding="utf-8").strip() or 0)
                if pid == os.getpid():
                    self.path.unlink(missing_ok=True)
        except (ValueError, OSError):
            pass

    def __enter__(self) -> InstanceLock:
        self.acquire()
        return self

    def __exit__(self, *exc) -> None:
        self.release()

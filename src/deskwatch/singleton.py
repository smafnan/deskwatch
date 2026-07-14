"""Single-instance guard.

Two trackers would fight over the camera, so a second one exits quietly. The
lock file carries the PID: a stale lock left by a crash is detected and taken
over rather than blocking the restart forever.
"""

from __future__ import annotations

import atexit
import logging
import os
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
    try:
        os.kill(pid, 0)  # signal 0 only checks for existence
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists, owned by someone else
    return True


class InstanceLock:
    def __init__(self, data_dir: Path, name: str) -> None:
        self.path = data_dir / f"{name}.lock"
        self.name = name
        self._held = False

    def acquire(self) -> None:
        if self.path.exists():
            try:
                pid = int(self.path.read_text(encoding="utf-8").strip() or 0)
            except (ValueError, OSError):
                pid = 0
            if pid and pid != os.getpid() and _pid_alive(pid):
                raise AlreadyRunning(self.name, pid)
            log.info("removing stale %s lock (pid %s)", self.name, pid or "?")
            self.path.unlink(missing_ok=True)

        self.path.write_text(str(os.getpid()), encoding="utf-8")
        self._held = True
        atexit.register(self.release)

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

    def __enter__(self) -> "InstanceLock":
        self.acquire()
        return self

    def __exit__(self, *exc) -> None:
        self.release()

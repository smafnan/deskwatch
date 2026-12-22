"""Finding and stopping a running DeskWatch from the outside.

`deskwatch stop`, `deskwatch status`, `deskwatch doctor` and `deskwatch start`
all need the same two answers: what is running against this data directory, and
how do I make it stop cleanly. They are answered here, once.

Everything is identified by the lock it *holds* (see singleton.py), never by a
pid found lying in a file, so nothing in this module can ever act on a process
that is not DeskWatch.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from . import db, paths
from .singleton import lock_holder, wait_for_exit, wait_for_release

log = logging.getLogger(__name__)

#: The supervisor gives each child up to 10 s (supervisor.STOP_TIMEOUT_S); this
#: is that, plus room for the supervisor itself to notice the request.
SUPERVISOR_STOP_TIMEOUT_S = 20.0
TRACKER_STOP_TIMEOUT_S = 12.0


@dataclass(frozen=True)
class Running:
    """Pids of the live DeskWatch processes using one data directory."""

    supervisor: int | None = None
    tracker: int | None = None
    web: int | None = None
    #: `deskwatch calibrate` is open. It also holds the tracker lock (it needs
    #: the camera to itself), so `tracker` is then calibrate's own pid.
    calibrate: int | None = None

    @property
    def calibrating(self) -> bool:
        return self.calibrate is not None

    @property
    def tracking(self) -> bool:
        """A real tracker is running (not calibrate borrowing its lock)."""
        return self.tracker is not None and self.tracker != self.calibrate

    @property
    def any(self) -> bool:
        return any((self.supervisor, self.tracker, self.web, self.calibrate))


def running(data_dir: Path) -> Running:
    return Running(
        supervisor=lock_holder(data_dir, "supervisor"),
        tracker=lock_holder(data_dir, "tracker"),
        web=lock_holder(data_dir, "web"),
        calibrate=lock_holder(data_dir, "calibrate"),
    )


def _kill(pid: int) -> None:
    """Forcibly end one process we have already identified as ours."""
    if sys.platform == "win32":
        # /T: the virtualenv's python.exe is a launcher with the real
        # interpreter underneath it, and uvicorn may have workers.
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            capture_output=True,
            timeout=10,
            check=False,
        )
        return
    try:
        os.kill(pid, signal.SIGTERM)
        if not wait_for_exit(pid, 5.0):
            os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def stop_unsupervised(data_dir: Path) -> None:
    """Stop a tracker and a dashboard that have no supervisor over them.

    That is what a hard-killed supervisor leaves behind on POSIX, and what
    running `deskwatch tracker` or `deskwatch web` by hand looks like. A
    calibration session is left alone: it is someone's open browser tab.
    """
    now = running(data_dir)

    if now.tracking:
        # The tracker has an open segment to flush, so it is asked, not killed.
        conn = db.connect(paths.db_path(data_dir))
        try:
            db.init_db(conn)
            db.push_command(conn, "shutdown")
        finally:
            conn.close()
        if not wait_for_release(data_dir, "tracker", TRACKER_STOP_TIMEOUT_S):
            pid = lock_holder(data_dir, "tracker")
            if pid:
                log.warning("tracker (pid %s) did not stop; killing it", pid)
                _kill(pid)
                wait_for_release(data_dir, "tracker", 5.0)

    if now.web:
        # The dashboard holds no state: nothing to flush, nothing to ask.
        _kill(now.web)
        wait_for_release(data_dir, "web", 5.0)


def stop(data_dir: Path) -> bool:
    """Stop every DeskWatch process using this data directory.

    Returns True when nothing is left running (calibrate excepted).
    """
    now = running(data_dir)
    if now.supervisor:
        # The supervisor watches for this file. It is the one stop request that
        # works the same everywhere: Windows cannot signal an unrelated process
        # without killing it, and a kill would drop the open segment.
        request = paths.stop_request_path(data_dir)
        request.write_text(str(now.supervisor), encoding="ascii")
        if not wait_for_release(data_dir, "supervisor", SUPERVISOR_STOP_TIMEOUT_S):
            # It is not listening (hung, or suspended). Its children are dealt
            # with below, the gentle way, once it can no longer restart them.
            pid = lock_holder(data_dir, "supervisor")
            if pid:
                log.warning("supervisor (pid %s) did not stop; killing it", pid)
                _kill(pid)
                wait_for_release(data_dir, "supervisor", 5.0)
            request.unlink(missing_ok=True)

    stop_unsupervised(data_dir)

    left = running(data_dir)
    return not (left.supervisor or left.tracking or left.web)

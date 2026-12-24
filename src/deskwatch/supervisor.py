"""Spawns the tracker and the web process, and restarts either if it exits.

Deliberately small and deliberately dumb: it knows how to start two processes,
how to back off, and how to stop them. Everything that could go wrong is the
children's problem, and a crashed child is expected to be restartable at any
moment.

Stopping is the one subtle part. A signal is not a dependable way to ask a
child to stop on Windows: CTRL_BREAK only reaches a process that shares our
console, and a DeskWatch started at logon (pythonw, a scheduled task) has no
console at all. So the tracker -- the one child with state worth flushing -- is
also asked through the database, the channel every DeskWatch process already
shares. The signal is still sent where it can be; whichever arrives first wins.
"""

from __future__ import annotations

import logging
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

from . import db, paths

log = logging.getLogger(__name__)

BACKOFF_MIN_S = 5.0
BACKOFF_MAX_S = 60.0
#: A child that survives this long is considered healthy; reset its backoff.
HEALTHY_S = 60.0
#: How long a child gets to stop cleanly before it is killed.
STOP_TIMEOUT_S = 10.0


class Child:
    def __init__(
        self,
        name: str,
        args: list[str],
        ask_to_stop: Callable[[], None] | None = None,
    ) -> None:
        self.name = name
        self.args = args
        #: A way to request a clean stop that does not depend on OS signals.
        self.ask_to_stop = ask_to_stop
        self.proc: subprocess.Popen | None = None
        self.backoff = BACKOFF_MIN_S
        self.started_at = 0.0
        self.next_start = 0.0

    def spawn(self, now: float) -> None:
        log.info("starting %s", self.name)
        # Windows: a new process group is what makes CTRL_BREAK_EVENT
        # deliverable to this child alone, giving it a graceful-shutdown
        # signal. POSIX needs nothing special -- SIGTERM already exists.
        flags = (
            subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
        )
        self.proc = subprocess.Popen(self.args, creationflags=flags)
        self.started_at = now

    def check(self, now: float) -> None:
        if self.proc is None:
            if now >= self.next_start:
                self.spawn(now)
            return

        code = self.proc.poll()
        if code is None:
            if now - self.started_at > HEALTHY_S:
                self.backoff = BACKOFF_MIN_S
            return

        lived = now - self.started_at
        log.warning("%s exited with code %s after %.0fs", self.name, code, lived)
        self.proc = None
        self.next_start = now + self.backoff
        log.info("restarting %s in %.0fs", self.name, self.backoff)
        self.backoff = min(self.backoff * 2, BACKOFF_MAX_S)

    def request_stop(self) -> bool:
        """Ask the child to stop. Returns False if no request could be delivered,
        in which case waiting for it would only be waiting for the timeout."""
        if self.proc is None or self.proc.poll() is not None:
            return True
        delivered = False
        if self.ask_to_stop is not None:
            try:
                self.ask_to_stop()
                delivered = True
            except Exception:
                log.exception("could not ask %s to stop", self.name)
        try:
            if sys.platform == "win32":
                # terminate() on Windows is TerminateProcess -- a hard kill that
                # would drop the open segment. CTRL_BREAK reaches the child's
                # SIGBREAK handler, so it can flush and close cleanly.
                self.proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                self.proc.terminate()
            delivered = True
        except OSError:
            # Windows with no console to deliver the event through.
            log.debug("no signal channel to %s", self.name, exc_info=True)
        return delivered

    def wait_stopped(self, deadline: float) -> None:
        """Wait until `deadline` for the child to exit, then kill what is left."""
        if self.proc is None:
            return
        try:
            self.proc.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            log.warning("%s did not stop; killing it", self.name)
            kill_tree(self.proc)
        self.proc = None

    def terminate(self) -> None:
        if self.proc is None:
            return
        log.info("stopping %s", self.name)
        delivered = self.request_stop()
        self.wait_stopped(time.monotonic() + (STOP_TIMEOUT_S if delivered else 0.0))


def kill_tree(proc: subprocess.Popen) -> None:
    """Kill a child and everything under it.

    On Windows `python.exe` inside a virtualenv is a small launcher that starts
    the real interpreter as its own child, so killing the process we spawned
    can leave the interpreter -- the actual tracker -- running. taskkill /T
    takes the whole tree.
    """
    if sys.platform == "win32":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            log.debug("taskkill failed", exc_info=True)
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        log.error("pid %s survived a kill", proc.pid)


def child_command(name: str, data_dir_arg: list[str]) -> list[str]:
    """The command line for one child.

    --data-dir is a top-level option, so it must come BEFORE the subcommand:
    `deskwatch tracker --data-dir X` is a usage error, and a child that dies on
    its arguments is restarted forever without ever doing any work.
    """
    return [sys.executable, "-m", "deskwatch", *data_dir_arg, name]


def run(data_dir: Path, data_dir_arg: list[str]) -> int:
    def ask_tracker_to_stop() -> None:
        conn = db.connect(paths.db_path(data_dir))
        try:
            db.push_command(conn, "shutdown")
        finally:
            conn.close()

    children = [
        Child("tracker", child_command("tracker", data_dir_arg), ask_tracker_to_stop),
        Child("web", child_command("web", data_dir_arg)),
    ]
    running = True

    def stop(signum, frame) -> None:
        nonlocal running
        log.info("signal %s received", signum)
        running = False

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, stop)

    # `deskwatch stop` asks through a file: it is the one request that works
    # identically on every platform, console or no console. A leftover from a
    # previous run is not a request to stop this one.
    stop_file = paths.stop_request_path(data_dir)
    stop_file.unlink(missing_ok=True)

    log.info("supervisor started")
    try:
        while running:
            if stop_file.exists():
                log.info("stop requested")
                break
            now = time.monotonic()
            for child in children:
                child.check(now)
            time.sleep(1.0)
    finally:
        # Ask everyone first, then wait: the children stop in parallel rather
        # than one timeout after another.
        log.info("stopping children")
        deadlines = []
        for child in children:
            delivered = child.request_stop()
            deadlines.append(time.monotonic() + (STOP_TIMEOUT_S if delivered else 0.0))
        for child, deadline in zip(children, deadlines, strict=True):
            child.wait_stopped(deadline)
        stop_file.unlink(missing_ok=True)
        log.info("supervisor stopped")
    return 0

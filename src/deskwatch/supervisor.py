"""Spawns the tracker and the web process, and restarts either if it exits.

Deliberately small and deliberately dumb: it knows how to start two processes
and how to back off. Everything that could go wrong is the children's problem,
and a crashed child is expected to be restartable at any moment.
"""

from __future__ import annotations

import logging
import signal
import subprocess
import sys
import time
from pathlib import Path

log = logging.getLogger(__name__)

BACKOFF_MIN_S = 5.0
BACKOFF_MAX_S = 60.0
#: A child that survives this long is considered healthy; reset its backoff.
HEALTHY_S = 60.0


class Child:
    def __init__(self, name: str, args: list[str]) -> None:
        self.name = name
        self.args = args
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

    def terminate(self) -> None:
        if self.proc is None:
            return
        log.info("stopping %s", self.name)
        if sys.platform == "win32":
            # terminate() on Windows is TerminateProcess -- a hard kill that
            # would drop the open segment. CTRL_BREAK reaches the child's
            # SIGBREAK handler, so it can flush and close cleanly.
            self.proc.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            log.warning("%s did not stop; killing it", self.name)
            self.proc.kill()
        self.proc = None


def run(data_dir: Path, data_dir_arg: list[str]) -> int:
    children = [
        Child("tracker", [sys.executable, "-m", "deskwatch", "tracker", *data_dir_arg]),
        Child("web", [sys.executable, "-m", "deskwatch", "web", *data_dir_arg]),
    ]
    running = True

    def stop(signum, frame) -> None:
        nonlocal running
        log.info("signal %s received", signum)
        running = False

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    log.info("supervisor started")
    try:
        while running:
            now = time.time()
            for child in children:
                child.check(now)
            time.sleep(1.0)
    finally:
        for child in children:
            child.terminate()
        log.info("supervisor stopped")
    return 0

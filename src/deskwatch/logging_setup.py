"""Rotating text logs.

Text only. Nothing here ever formats a frame, an array or anything derived from
image data into a log line -- see tests/test_no_image_writes.py, which enforces it.
"""

from __future__ import annotations

import logging
import logging.handlers
import os
import sys
from pathlib import Path

from . import paths

MAX_BYTES = 10 * 1024 * 1024
BACKUPS = 5
FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


log = logging.getLogger(__name__)


def _level(default: int) -> int:
    """DESKWATCH_LOG_LEVEL=DEBUG turns the detail on when something needs
    looking into. Anything that is not a level name leaves the default."""
    name = os.environ.get("DESKWATCH_LOG_LEVEL", "").strip().upper()
    level = logging.getLevelName(name) if name else default
    return level if isinstance(level, int) else default


def erase(data_dir: Path, name: str) -> None:
    """Empty the `name` log and remove its rotated copies.

    Called when the user deletes history: a log may hold lines about what was
    recorded (always at DEBUG, and at INFO in logs written by older versions).
    The live file is emptied in place rather than removed, because the process
    writing it has it open -- on Windows it could not be removed at all, and
    elsewhere that process would go on writing to a file nobody can see. It
    appends, so it simply carries on from the new end.
    """
    live = paths.log_path(data_dir, f"{name}.log")
    for path in live.parent.glob(f"{name}.log*"):
        try:
            if path == live:
                with open(path, "w", encoding="utf-8"):
                    pass
            else:
                path.unlink()
        except OSError:
            log.warning("could not clear %s", path.name, exc_info=True)


def setup(data_dir: Path, name: str, level: int = logging.INFO) -> logging.Logger:
    level = _level(level)
    root = logging.getLogger()
    root.setLevel(level)
    for h in list(root.handlers):
        root.removeHandler(h)

    fmt = logging.Formatter(FORMAT)

    file_handler = logging.handlers.RotatingFileHandler(
        paths.log_path(data_dir, f"{name}.log"),
        maxBytes=MAX_BYTES,
        backupCount=BACKUPS,
        encoding="utf-8",
    )
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)

    # No console (pythonw, a logon task): the file above is the only log.
    if sys.stderr is not None:
        stream = logging.StreamHandler(sys.stderr)
        stream.setFormatter(fmt)
        root.addHandler(stream)

    # Ultralytics and uvicorn are chatty at INFO and say nothing we need.
    logging.getLogger("ultralytics").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)

    return logging.getLogger(name)

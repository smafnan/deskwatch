"""Resolution of the DeskWatch data directory.

Never inside the repo, never inside a OneDrive-synced tree.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ENV_VAR = "DESKWATCH_DATA_DIR"


class DataDirError(RuntimeError):
    pass


def _default_data_dir() -> Path:
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA")
        if not base:
            raise DataDirError(
                "LOCALAPPDATA is not set; pass an explicit path via "
                f"{ENV_VAR} or --data-dir."
            )
        return Path(base) / "DeskWatch"
    if sys.platform == "darwin":
        # Application Support is the macOS convention and, unlike Desktop or
        # Documents, is never picked up by iCloud Drive's desktop sync.
        return Path.home() / "Library" / "Application Support" / "DeskWatch"
    # Linux and everything else: XDG base directory spec.
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg) if xdg else Path.home() / ".local" / "share"
    return base / "DeskWatch"


def _looks_synced(path: Path) -> str | None:
    """Return the name of a cloud-sync provider if `path` lives inside one."""
    parts = {p.lower() for p in path.parts}
    for marker, label in (
        ("onedrive", "OneDrive"),
        ("dropbox", "Dropbox"),
        ("google drive", "Google Drive"),
        ("googledrive", "Google Drive"),
        ("icloud drive", "iCloud Drive"),
        # iCloud Drive's real on-disk home on macOS is
        # ~/Library/Mobile Documents/com~apple~CloudDocs -- the friendly name
        # "iCloud Drive" never appears in the actual path.
        ("mobile documents", "iCloud Drive"),
        ("com~apple~clouddocs", "iCloud Drive"),
    ):
        if any(marker in part for part in parts):
            return label
    if sys.platform == "win32" and os.environ.get("OneDrive"):
        one = Path(os.environ["OneDrive"]).resolve()
        try:
            path.resolve().relative_to(one)
        except ValueError:
            pass
        else:
            return "OneDrive"
    return None


def resolve_data_dir(override: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the data dir, refusing cloud-synced locations.

    SQLite over a file-sync client corrupts the database; this is a hard error
    rather than a warning on purpose.
    """
    raw = override or os.environ.get(ENV_VAR)
    path = Path(raw).expanduser() if raw else _default_data_dir()
    provider = _looks_synced(path)
    if provider is not None:
        raise DataDirError(
            f"Refusing to use a {provider}-synced data directory ({path}). "
            "A file-sync client will corrupt the SQLite database. "
            f"Set {ENV_VAR} to a local path such as %LOCALAPPDATA%\\DeskWatch."
        )
    return path


def ensure_data_dir(override: str | os.PathLike[str] | None = None) -> Path:
    path = resolve_data_dir(override)
    path.mkdir(parents=True, exist_ok=True)
    return path


def db_path(data_dir: Path) -> Path:
    return data_dir / "deskwatch.db"


def config_path(data_dir: Path) -> Path:
    return data_dir / "config.json"


def weights_path(data_dir: Path, filename: str) -> Path:
    return data_dir / filename


def stop_request_path(data_dir: Path) -> Path:
    """Created by `deskwatch stop`; the supervisor exits when it appears."""
    return data_dir / "stop.request"


def log_path(data_dir: Path, name: str) -> Path:
    logs = data_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    return logs / name

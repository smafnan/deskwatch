"""The data-dir resolver must refuse cloud-synced locations.

SQLite over a file-sync client corrupts the database, so resolve_data_dir raises
rather than warns. The failure the audit caught: iCloud's real on-disk path is
~/Library/Mobile Documents/com~apple~CloudDocs, and the friendly name
"iCloud Drive" never appears in it, so a name-only check missed exactly the
provider it most needed to catch.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from deskwatch import paths
from deskwatch.paths import DataDirError, _looks_synced, resolve_data_dir


@pytest.mark.parametrize(
    "path, provider",
    [
        ("~/Library/Mobile Documents/com~apple~CloudDocs/DeskWatch", "iCloud Drive"),
        ("~/OneDrive/DeskWatch", "OneDrive"),
        ("~/Dropbox/DeskWatch", "Dropbox"),
        ("~/Google Drive/My Drive/DeskWatch", "Google Drive"),
        ("~/GoogleDrive/DeskWatch", "Google Drive"),
    ],
)
def test_synced_paths_are_detected(path, provider):
    assert _looks_synced(Path(path).expanduser()) == provider


def test_the_real_icloud_on_disk_path_is_refused(monkeypatch):
    icloud = Path.home() / "Library/Mobile Documents/com~apple~CloudDocs/DeskWatch"
    monkeypatch.setenv(paths.ENV_VAR, str(icloud))
    with pytest.raises(DataDirError):
        resolve_data_dir()


def test_a_plain_local_path_is_accepted(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path / "DeskWatch"))
    # Must not raise, and must return the path we asked for.
    assert resolve_data_dir() == (tmp_path / "DeskWatch")


def test_a_clean_path_is_not_a_false_positive():
    assert _looks_synced(Path("/Users/someone/Library/Application Support/DeskWatch")) is None

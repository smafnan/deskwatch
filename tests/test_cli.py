"""The CLI surface: argument wiring and the `doctor` health check.

doctor is the packaged install's self-test, so it must return a non-zero exit
when something is actually wrong (missing models) and zero when the install is
sound, even with soft warnings (no zones, no camera).
"""

from __future__ import annotations

import hashlib
import json

from deskwatch import setup_cmd
from deskwatch.cli import build_parser, main

# -- argument wiring -------------------------------------------------------


def test_start_accepts_open_flag():
    args = build_parser().parse_args(["start", "--open"])
    assert args.open is True


def test_start_defaults_open_false():
    args = build_parser().parse_args(["start"])
    assert args.open is False


def test_doctor_accepts_no_camera_flag():
    args = build_parser().parse_args(["doctor", "--no-camera"])
    assert args.no_camera is True


# -- doctor ----------------------------------------------------------------


def test_doctor_fails_when_models_are_missing(tmp_path, capsys):
    rc = main(["--data-dir", str(tmp_path), "doctor", "--no-camera"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "missing" in out
    assert "Not ready to run" in out


def _write_fake_models(tmp_path, monkeypatch):
    """Create files at the two model paths and pin them to their own hashes, so
    doctor's presence+hash check passes without the real 12 MB weights."""
    for name in ("yolo11n-pose.pt", "yolo11n.pt"):
        payload = f"fake {name}".encode()
        (tmp_path / name).write_bytes(payload)
        monkeypatch.setitem(
            setup_cmd.WEIGHTS_SHA256, name, hashlib.sha256(payload).hexdigest()
        )


def test_doctor_passes_with_verified_models_and_zones(tmp_path, monkeypatch, capsys):
    _write_fake_models(tmp_path, monkeypatch)
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "zones": [
                    {"name": "Desk", "kind": "desk",
                     "polygon": [[0, 0], [1, 0], [1, 1]]}
                ]
            }
        )
    )
    rc = main(["--data-dir", str(tmp_path), "doctor", "--no-camera"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "present and verified" in out
    assert "1 drawn" in out


def test_doctor_warns_but_passes_without_zones(tmp_path, monkeypatch, capsys):
    _write_fake_models(tmp_path, monkeypatch)
    rc = main(["--data-dir", str(tmp_path), "doctor", "--no-camera"])
    out = capsys.readouterr().out
    assert rc == 0  # a missing zone is a warning, not a failure
    assert "none drawn" in out


def test_doctor_flags_a_tampered_model(tmp_path, monkeypatch, capsys):
    # File present but hash does not match the pin -> warning, still runnable.
    for name in ("yolo11n-pose.pt", "yolo11n.pt"):
        (tmp_path / name).write_bytes(b"not the real weights")
        monkeypatch.setitem(setup_cmd.WEIGHTS_SHA256, name, "0" * 64)
    rc = main(["--data-dir", str(tmp_path), "doctor", "--no-camera"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "not the pinned build" in out

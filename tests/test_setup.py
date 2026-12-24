"""Model-weight download must pin a release and verify SHA256.

The .pt files are pickles, and loading a pickle executes code, so an unpinned
`latest` download or an unverified byte stream is a code-execution hole. The
verify/refuse path is pure and offline-testable with a stubbed urlopen.
"""

from __future__ import annotations

import hashlib
import urllib.request

import pytest

from deskwatch import setup_cmd


class _FakeResp:
    status = 200

    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self) -> bytes:
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _stub_download(monkeypatch, payload: bytes):
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda *a, **k: _FakeResp(payload)
    )


def test_sha256_matches_hashlib(tmp_path):
    f = tmp_path / "w.pt"
    f.write_bytes(b"hello deskwatch")
    assert setup_cmd._sha256(f) == hashlib.sha256(b"hello deskwatch").hexdigest()


def test_every_model_file_is_pinned_to_one_address_and_one_hash():
    for model in setup_cmd.MODEL_FILES.values():
        assert model.url.startswith("https://")
        assert "latest" not in model.url, model.url
        assert model.url.endswith("/" + model.name)
        assert len(setup_cmd.WEIGHTS_SHA256[model.name]) == 64


def test_setup_fetches_the_models_the_tracker_will_ask_for():
    from deskwatch.config import Config

    cfg = Config()
    for name in (cfg.pose_weights, cfg.object_weights, cfg.face_model, cfg.hand_model):
        assert name in setup_cmd.MODEL_FILES


def test_a_model_that_is_not_a_pt_file_leaves_no_part_file_behind(tmp_path, monkeypatch):
    name = "face_landmarker.task"
    monkeypatch.setitem(setup_cmd.WEIGHTS_SHA256, name, "0" * 64)
    _stub_download(monkeypatch, b"not the model")

    with pytest.raises(RuntimeError, match="SHA256 mismatch"):
        setup_cmd._download(name, tmp_path, context=None)

    assert not list(tmp_path.iterdir())


def test_download_keeps_a_file_whose_hash_matches(tmp_path, monkeypatch):
    payload = b"fake but hash-consistent weights"
    name = "yolo11n.pt"
    monkeypatch.setitem(
        setup_cmd.WEIGHTS_SHA256, name, hashlib.sha256(payload).hexdigest()
    )
    _stub_download(monkeypatch, payload)

    target = setup_cmd._download(name, tmp_path, context=None)

    assert target.read_bytes() == payload
    assert not list(tmp_path.glob("*.part"))


def test_download_refuses_and_cleans_up_on_hash_mismatch(tmp_path, monkeypatch):
    name = "yolo11n.pt"
    monkeypatch.setitem(setup_cmd.WEIGHTS_SHA256, name, "0" * 64)  # never matches
    _stub_download(monkeypatch, b"tampered payload")

    with pytest.raises(RuntimeError, match="SHA256 mismatch"):
        setup_cmd._download(name, tmp_path, context=None)

    # A file that failed verification must not survive, as bytes or as .part.
    assert not list(tmp_path.glob("*.pt"))
    assert not list(tmp_path.glob("*.part"))


def test_a_present_file_that_matches_is_not_re_downloaded(tmp_path, monkeypatch):
    payload = b"already here"
    name = "yolo11n.pt"
    (tmp_path / name).write_bytes(payload)
    monkeypatch.setitem(
        setup_cmd.WEIGHTS_SHA256, name, hashlib.sha256(payload).hexdigest()
    )

    def _boom(*a, **k):
        raise AssertionError("urlopen must not be called for a valid existing file")

    monkeypatch.setattr(urllib.request, "urlopen", _boom)
    target = setup_cmd._download(name, tmp_path, context=None)
    assert target.read_bytes() == payload


def test_a_present_file_with_a_wrong_hash_is_re_downloaded(tmp_path, monkeypatch):
    name = "yolo11n.pt"
    (tmp_path / name).write_bytes(b"stale/tampered")
    good = b"the real bytes"
    monkeypatch.setitem(
        setup_cmd.WEIGHTS_SHA256, name, hashlib.sha256(good).hexdigest()
    )
    _stub_download(monkeypatch, good)

    target = setup_cmd._download(name, tmp_path, context=None)
    assert target.read_bytes() == good

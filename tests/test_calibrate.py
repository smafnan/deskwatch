"""The calibration web app, driven with a TestClient (no real camera, no uvicorn).

Covers the parts the audit flagged as untested: the save-before-a-camera guard
(previously a 500), the zone-name XSS hardening, that the persisted camera index
comes from the POST body rather than cross-request GET state, and the guard.
"""

from __future__ import annotations

import threading

import numpy as np
import pytest
from fastapi.testclient import TestClient

from deskwatch import calibrate
from deskwatch.config import Config

BASE = "http://127.0.0.1:8752"


def fake_frame():
    return np.full((48, 64, 3), 120, dtype=np.uint8)


@pytest.fixture()
def ctx(tmp_path, monkeypatch):
    # _snapshot would open a real camera; hand back a synthetic frame instead.
    monkeypatch.setattr(calibrate, "_snapshot", lambda index, config: fake_frame())
    config = Config()
    state: dict = {"done": False}
    shutdown = threading.Event()
    candidates = {0: "data:image/jpeg;base64,AAAA", 1: "data:image/jpeg;base64,BBBB"}
    app = calibrate.create_app(config, tmp_path, candidates, state, shutdown)
    client = TestClient(app, base_url=BASE)
    return client, config, state, tmp_path


def test_js_json_escapes_a_script_breakout():
    payload = "</script><img src=x onerror=alert(1)>"
    out = calibrate._js_json([{"name": payload}])
    assert "</script>" not in out
    assert "\\u003c/script\\u003e" in out


def test_zones_page_renders_and_never_emits_a_raw_breakout(ctx):
    client, config, _, _ = ctx
    config.zones = [
        {"name": "</script><img src=x onerror=alert(1)>", "kind": "desk",
         "polygon": [[0, 0], [1, 0], [1, 1]]}
    ]
    html = client.get("/zones/0").text
    # The literal breakout must never appear; only its \u-escaped form may.
    assert "</script><img" not in html
    assert "\\u003c/script\\u003e" in html
    # And the DOM builder must not write to the innerHTML sink (a comment may
    # still mention the word; what matters is that nothing assigns to it).
    assert ".innerHTML =" not in html
    assert ".innerHTML=" not in html


def test_save_before_a_camera_is_picked_is_a_400_not_a_500(ctx):
    client, _, _, _ = ctx
    r = client.post("/save", json={"zones": []})  # no camera_index
    assert r.status_code == 400


def test_save_with_an_unprobed_camera_index_is_refused(ctx):
    client, _, _, _ = ctx
    r = client.post("/save", json={"zones": [], "camera_index": 5})
    assert r.status_code == 400


def test_save_persists_the_camera_from_the_payload_not_from_get_state(ctx):
    client, _, _, data_dir = ctx
    # Note: no GET /zones first. The camera index rides the POST, so a save can
    # succeed on its own, and no cross-origin GET could have steered it.
    zones = [{"name": "My desk", "kind": "desk", "polygon": [[0, 0], [1, 0], [1, 1]]}]
    r = client.post("/save", json={"zones": zones, "camera_index": 1})
    assert r.status_code == 200
    saved = Config.load(data_dir)
    assert saved.camera_index == 1
    assert len(saved.zones) == 1
    assert saved.zones[0]["name"] == "My desk"


def test_save_signals_completion(ctx):
    client, _, state, _ = ctx
    client.post("/save", json={"zones": [], "camera_index": 0})
    assert state["done"] is True


def test_cross_origin_save_is_refused_by_the_guard(ctx):
    client, _, _, data_dir = ctx
    r = client.post(
        "/save",
        json={"zones": [], "camera_index": 0},
        headers={"Origin": "https://evil.example"},
    )
    assert r.status_code == 403


def test_a_foreign_host_is_refused(ctx):
    client, _, _, _ = ctx
    r = client.get("/", headers={"Host": "rebind.evil.example"})
    assert r.status_code == 400


def test_the_snapshot_is_taken_at_the_trackers_capture_size(monkeypatch):
    """Zones are fractions of the frame. Many webcams crop differently at
    different resolutions, so a zone drawn on one mode and tracked on another
    lands in the wrong place."""
    seen = {}

    class RecordingCamera:
        def __init__(self, index, max_width, max_height):
            seen.update(index=index, width=max_width, height=max_height)

        def open(self):
            return False

        def release(self):
            seen["released"] = True

    monkeypatch.setattr(calibrate.cam, "Camera", RecordingCamera)
    config = Config(max_capture_width=640, max_capture_height=480)

    assert calibrate._snapshot(2, config) is None
    assert seen == {"index": 2, "width": 640, "height": 480, "released": True}


def test_the_zone_drawing_page_script_is_valid_javascript(ctx, tmp_path):
    """The page's script lives inside a Python string, where a slip is invisible
    until someone opens calibration and nothing can be clicked."""
    import re
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("needs node to parse the script")
    client = ctx[0] if isinstance(ctx, tuple) else ctx
    html = client.get("/zones/0").text
    scripts = re.findall(r"<script>(.*?)</script>", html, flags=re.S)
    assert len(scripts) == 1
    assert "savemsg" in scripts[0] and "confirmedEmpty" in scripts[0]
    assert 'id="savemsg"' in html
    path = tmp_path / "zones.js"
    path.write_text(scripts[0], encoding="utf-8")
    done = subprocess.run([node, "--check", str(path)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


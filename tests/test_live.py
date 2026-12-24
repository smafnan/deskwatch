"""The live view, end to end: fast looks -> live feed -> publisher -> hub -> page.

No camera and no model. People are the geometric skeleton from test_signals;
every other layer is the real one, including a real dashboard on a real socket
for the parts that only exist over HTTP.
"""

from __future__ import annotations

import asyncio
import http.client
import http.server
import json
import socket
import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from deskwatch import camera, db, paths
from deskwatch.activities import Activity, DetectedObject, Person
from deskwatch.attention import ACTION_TRACK, GAZE_TRACK, Run
from deskwatch.camera import CaptureThread, FakeCamera
from deskwatch.config import Config
from deskwatch.face import FaceReading
from deskwatch.hands import SeenHand
from deskwatch.livefeed import HANDS_FRESH_S, KEY_HEADER, LiveFeed, NullPublisher, Publisher
from deskwatch.posture import Posture, PostureResult
from deskwatch.tracker import Tracker
from deskwatch.web.app import asset_version, create_app
from deskwatch.web.hub import TRAIL_GAP_MS, Hub

from .test_signals import ASPECT, skeleton

T0 = 1_700_000_000.0


def someone(yaw: float = 0.0, pitch: float = 0.0, **kw) -> Person:
    """A person facing the camera with their head turned by yaw and pitch."""
    kps = skeleton(yaw=yaw, pitch=pitch, **kw)
    xs = [k.x for k in kps if k.score > 0.3]
    ys = [k.y for k in kps if k.score > 0.3]
    return Person(min(xs) - 0.03, min(ys) - 0.08, max(xs) + 0.03, 1.0, 0.93, tuple(kps))


SITTING = PostureResult(Posture.SITTING, 0.85)


def watch(feed: LiveFeed, start: float, seconds: float, *, fps: int = 10, **head) -> dict:
    """Show the feed the same person for a while; the last message comes back."""
    message = {}
    for i in range(int(seconds * fps)):
        _, message = feed.frame(start + i / fps, [someone(**head)], [SITTING], ASPECT)
    return message


# --------------------------------------------------------------------------
# What is stored: runs, not seconds
# --------------------------------------------------------------------------


@pytest.fixture()
def conn(tmp_path):
    c = db.connect(tmp_path / "test.db")
    db.init_db(c)
    yield c
    c.close()


def stored(conn) -> list[tuple]:
    return [
        (r["track"], r["kind"], r["start_utc"] - T0, r["end_utc"] - T0)
        for r in db.moments_between(conn, T0 - 10, T0 + 100_000)
    ]


def test_moments_are_kept_as_runs_and_found_by_overlap(conn):
    db.insert_moments(
        conn,
        [
            Run(GAZE_TRACK, "screen", T0, T0 + 40),
            Run(GAZE_TRACK, "left", T0 + 40, T0 + 43),
            Run(ACTION_TRACK, "phone", T0 + 50, T0 + 70),
            Run(GAZE_TRACK, "down", T0 + 80, T0 + 80),  # no length: not a run
        ],
    )
    assert len(stored(conn)) == 3
    found = db.moments_between(conn, T0 + 41, T0 + 55)
    assert [r["kind"] for r in found] == ["left", "phone"]


def test_deleting_a_span_takes_exactly_that_span_out_of_the_moments(conn):
    db.insert_moments(
        conn,
        [
            Run(GAZE_TRACK, "screen", T0, T0 + 100),  # spans the deleted span
            Run(GAZE_TRACK, "left", T0 + 40, T0 + 45),  # inside it
            Run(ACTION_TRACK, "phone", T0 + 20, T0 + 35),  # straddles its start
            Run(ACTION_TRACK, "drinking", T0 + 55, T0 + 70),  # straddles its end
        ],
    )
    db.delete_range(conn, T0 + 30, T0 + 60)
    assert sorted(stored(conn)) == sorted(
        [
            (GAZE_TRACK, "screen", 0.0, 30.0),
            (GAZE_TRACK, "screen", 60.0, 100.0),
            (ACTION_TRACK, "phone", 20.0, 30.0),
            (ACTION_TRACK, "drinking", 60.0, 70.0),
        ]
    )
    assert db.moments_between(conn, T0 + 30, T0 + 60) == []


def test_deleting_everything_deletes_the_moments(conn):
    db.insert_moments(conn, [Run(GAZE_TRACK, "screen", T0, T0 + 100)])
    db.delete_all(conn)
    assert stored(conn) == []


def test_moments_are_not_kept_for_ever(conn):
    now = T0 + db.MOMENT_RETENTION_S + 1000
    db.insert_moments(
        conn,
        [
            Run(GAZE_TRACK, "screen", T0, T0 + 100),
            Run(GAZE_TRACK, "left", now - 500, now - 400),
        ],
    )
    db.prune(conn, now)
    assert [r["kind"] for r in db.moments_between(conn, T0 - 10, now)] == ["left"]


def test_the_live_key_is_made_once_and_differs_between_data_folders(tmp_path, conn):
    key = db.live_key(conn)
    assert len(key) >= 24
    assert db.live_key(conn) == key
    other = db.connect(tmp_path / "other.db")
    db.init_db(other)
    assert db.live_key(other) != key
    other.close()


def test_a_database_from_before_the_live_view_is_brought_up_to_date(tmp_path):
    path = tmp_path / "old.db"
    c = db.connect(path)
    db.init_db(c)
    c.execute("DROP TABLE moments")
    c.execute("DROP TABLE meta")
    c.execute("UPDATE schema_version SET version = 2")
    c.commit()
    c.close()

    c = db.connect(path)
    db.init_db(c)
    assert c.execute("SELECT version FROM schema_version").fetchone()[0] == db.SCHEMA_VERSION
    db.insert_moments(c, [Run(GAZE_TRACK, "screen", T0, T0 + 5)])
    assert db.live_key(c)
    c.close()


# --------------------------------------------------------------------------
# The live feed: people in, a message of numbers out
# --------------------------------------------------------------------------


def test_a_message_is_numbers_and_short_words_never_a_picture():
    feed = LiveFeed()
    feed.saw_objects(T0 + 1, [DetectedObject("laptop", 0.3, 0.7, 0.7, 1.0, 0.8)])
    message = watch(feed, T0, 2.0)

    assert message["watching"] and message["cam"] == "ok"
    assert len(message["kp"]) == 17 and all(len(p) == 3 for p in message["kp"])
    assert message["gaze"] == "screen"
    assert message["objects"][0]["n"] == "laptop"
    assert 8 <= message["fps"] <= 12

    raw = json.dumps(message)
    assert len(raw) < 6000, "a reading is small; a picture would not be"

    def walk(value):
        if isinstance(value, dict):
            for v in value.values():
                walk(v)
        elif isinstance(value, list):
            for v in value:
                walk(v)
        else:
            assert value is None or isinstance(value, (bool, int, float, str))
            assert not isinstance(value, str) or len(value) < 80

    walk(message)


def test_turning_the_head_is_noticed_within_a_second_and_recorded_as_a_run():
    feed = LiveFeed()
    watch(feed, T0, 3.0)
    during = watch(feed, T0 + 3, 1.0, yaw=40)
    assert during["gaze"] == "left", "a second into the turn it already says so"
    assert during["yaw"] > 25

    watch(feed, T0 + 4, 2.0, yaw=40)
    after = watch(feed, T0 + 6, 2.0)
    assert after["gaze"] == "screen"

    runs = feed.drain()
    left = [r for r in runs if r.kind == "left"]
    assert len(left) == 1
    assert 2.0 <= left[0].end - left[0].start <= 4.0
    assert feed.drain() == [], "each run is handed over once"


def test_looking_down_and_looking_right_are_told_apart():
    feed = LiveFeed()
    watch(feed, T0, 3.0)
    assert watch(feed, T0 + 3, 1.5, pitch=30)["gaze"] == "down"
    watch(feed, T0 + 4.5, 1.5)
    assert watch(feed, T0 + 6, 1.5, yaw=-40)["gaze"] == "right"


def test_finished_runs_ride_on_the_next_message_exactly_once():
    feed = LiveFeed()
    watch(feed, T0, 3.0)
    watch(feed, T0 + 3, 2.0, yaw=40)
    seen = []
    for i in range(30):
        _, message = feed.frame(T0 + 5 + i / 10, [someone()], [SITTING], ASPECT)
        seen.extend(message["events"])
    kinds = [(e["track"], e["kind"]) for e in seen]
    assert kinds.count((GAZE_TRACK, "left")) == 1
    left = next(e for e in seen if e["kind"] == "left")
    assert left["end"] > left["start"] and isinstance(left["start"], int)


def test_an_empty_room_reads_as_nobody_in_view():
    feed = LiveFeed()
    watch(feed, T0, 2.0)
    message = {}
    for i in range(30):
        _, message = feed.frame(T0 + 2 + i / 10, [], [], ASPECT)
    assert message["gaze"] == "absent"
    assert message["people"] == 0 and "kp" not in message


def test_a_second_person_walking_past_does_not_take_over():
    feed = LiveFeed()
    watch(feed, T0, 1.0)
    me = someone()
    # Nearer the camera, so bigger, and looking away.
    visitor = someone(yaw=40, scale=0.09, centre=(0.4, 0.4))
    _, message = feed.frame(T0 + 1, [visitor, me], [SITTING, SITTING], ASPECT)
    assert message["people"] == 2
    assert message["gaze"] == "screen"
    assert len(message["others"]) == 1


def test_a_status_message_says_why_nothing_is_being_watched():
    feed = LiveFeed()
    watch(feed, T0, 2.0)
    feed.stop(T0 + 2)
    message = feed.status_message(T0 + 2, camera.CAMERA_RELEASED, paused=True)
    assert message["watching"] is False and message["paused"] is True
    assert "kp" not in message
    assert [r.kind for r in feed.drain()] == ["screen"], "the open run is closed, not lost"


# --------------------------------------------------------------------------
# The publisher: never blocks, never loses a finished run
# --------------------------------------------------------------------------


class Catcher:
    """A tiny stand-in for the dashboard: records what is POSTed to it."""

    def __init__(self, status: int = 200) -> None:
        self.bodies: list[dict] = []
        self.keys: list[str | None] = []
        self.status = status
        catcher = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                catcher.keys.append(self.headers.get(KEY_HEADER))
                if catcher.status == 200:
                    catcher.bodies.append(json.loads(raw))
                answer = json.dumps({"viewers": 2}).encode()
                self.send_response(catcher.status)
                self.send_header("Content-Length", str(len(answer)))
                self.end_headers()
                self.wfile.write(answer)

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def wait_for(condition, seconds: float = 3.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_the_publisher_delivers_with_the_key_and_learns_who_is_watching():
    catcher = Catcher()
    pub = Publisher("127.0.0.1", catcher.port, "the-key")
    pub.start()
    try:
        pub.offer({"seq": 1, "events": []})
        assert wait_for(lambda: pub.delivered == 1)
        assert catcher.keys == ["the-key"]
        assert catcher.bodies[0]["seq"] == 1
        assert pub.viewers == 2
    finally:
        pub.stop()
        catcher.close()


def test_a_dashboard_that_is_not_there_costs_the_tracker_nothing():
    pub = Publisher("127.0.0.1", free_port(), "k")
    pub.start()
    try:
        began = time.monotonic()
        for i in range(200):
            pub.offer({"seq": i, "events": []})
        assert time.monotonic() - began < 0.5, "offering never waits for the network"
        time.sleep(0.1)
        assert pub.delivered == 0 and pub.viewers == 0
    finally:
        pub.stop()


def test_runs_wait_for_a_dashboard_that_comes_back():
    catcher = Catcher(status=503)
    pub = Publisher("127.0.0.1", catcher.port, "k")
    pub.RETRY_S = 0.05
    pub.start()
    try:
        pub.offer({"seq": 1, "events": [{"kind": "left"}]})
        assert wait_for(lambda: len(catcher.keys) >= 1)
        pub.offer({"seq": 2, "events": []})  # replaces nothing sent; carries "left"
        catcher.status = 200
        pub.offer({"seq": 3, "events": [{"kind": "down"}]})
        assert wait_for(lambda: any(b["seq"] == 3 for b in catcher.bodies))
        kinds = [e["kind"] for b in catcher.bodies for e in b["events"]]
        assert sorted(kinds) == ["down", "left"], "delivered once each, none lost"
    finally:
        pub.stop()
        catcher.close()


def test_a_deletion_is_announced_until_it_has_arrived():
    catcher = Catcher(status=503)
    pub = Publisher("127.0.0.1", catcher.port, "k")
    pub.RETRY_S = 0.05
    pub.start()
    try:
        pub.offer({"seq": 1, "events": [{"kind": "left"}]})
        assert wait_for(lambda: len(catcher.keys) >= 1)
        pub.forget(T0 + 10, T0 + 20, T0 + 30)
        pub.forget(float("-inf"), float("inf"), T0 + 40)
        catcher.status = 200
        pub.offer({"seq": 2, "events": []})
        assert wait_for(lambda: len(catcher.bodies) >= 1)
        first = catcher.bodies[0]
        assert first["events"] == [], "what was waiting to be sent is forgotten too"
        assert first["forget"] == [
            [int((T0 + 10) * 1000), int((T0 + 20) * 1000), int((T0 + 30) * 1000)],
            [None, None, int((T0 + 40) * 1000)],
        ]
        pub.offer({"seq": 3, "events": []})
        assert wait_for(lambda: len(catcher.bodies) >= 2)
        assert "forget" not in catcher.bodies[1], "said once it has arrived, not for ever"
    finally:
        pub.stop()
        catcher.close()


# --------------------------------------------------------------------------
# The hub and the dashboard's live routes
# --------------------------------------------------------------------------


@pytest.fixture()
def client(tmp_path):
    config = Config()
    app = create_app(tmp_path, config)
    with TestClient(app, base_url=f"http://{config.web_host}:{config.web_port}") as c:
        c.hub = app.state.hub
        yield c


def reading(t_ms: int, yaw: float = 0.0, pitch: float = 0.0, **more) -> dict:
    return {"v": 1, "t": t_ms, "watching": True, "yaw": yaw, "pitch": pitch, **more}


def test_only_the_holder_of_the_key_can_feed_the_live_page(client):
    body = json.dumps(reading(1000))
    assert client.post("/live/ingest", content=body).status_code == 403
    wrong = client.post("/live/ingest", content=body, headers={KEY_HEADER: "guess"})
    assert wrong.status_code == 403
    assert client.hub.latest is None

    right = client.post("/live/ingest", content=body, headers={KEY_HEADER: client.hub.key})
    assert right.status_code == 200
    assert right.json() == {"viewers": 0}
    assert json.loads(client.hub.latest)["t"] == 1000


def test_what_is_fed_must_be_one_small_json_reading(client):
    key = {KEY_HEADER: client.hub.key}
    assert client.post("/live/ingest", content="not json", headers=key).status_code == 400
    assert client.post("/live/ingest", content="[1, 2]", headers=key).status_code == 400
    huge = json.dumps({"junk": "x" * 300_000})
    assert client.post("/live/ingest", content=huge, headers=key).status_code == 413
    assert client.hub.latest is None


def test_another_website_cannot_listen_to_the_stream(client):
    response = client.get("/live/stream", headers={"Sec-Fetch-Site": "cross-site"})
    assert response.status_code == 403


def test_the_live_page_renders_and_its_files_carry_a_version_stamp(client):
    html = client.get("/live").text
    assert 'id="live-root"' in html
    assert 'id="stage"' in html and 'id="tape"' in html
    stamp = asset_version(paths_static())
    assert f"/static/live.js?v={stamp}" in html
    assert f"/static/app.css?v={stamp}" in html
    assert client.get(f"/static/live.js?v={stamp}").status_code == 200


def paths_static():
    from deskwatch.web import app as webapp

    return webapp.HERE / "static"


def test_the_version_stamp_changes_when_a_file_does(tmp_path):
    (tmp_path / "a.css").write_text("body{}")
    before = asset_version(tmp_path)
    (tmp_path / "a.css").write_text("body{color:red}")
    assert asset_version(tmp_path) != before


def test_recent_gives_the_page_its_past_and_todays_focus(client, tmp_path):
    c = db.connect(paths.db_path(tmp_path))
    now = time.time()
    db.insert_moments(
        c,
        [
            Run(GAZE_TRACK, "screen", now - 120, now - 60),
            Run(GAZE_TRACK, "left", now - 60, now - 50),
            Run(ACTION_TRACK, "phone", now - 40, now - 30),
        ],
    )
    c.close()

    data = client.get("/live/recent").json()
    assert [r["kind"] for r in data["runs"]] == ["screen", "left", "phone"]
    assert data["labels"]["past"]["left"]
    assert data["focus"]["phone_pickups"] == 1
    assert data["focus"]["focused_s"] == pytest.approx(60, abs=1)
    assert data["status"]["running"] is False
    assert "trace" not in data, "the chart's history is only sent when asked for"
    assert client.get("/live/recent?trace=1").json()["trace"] == []


def test_todays_moments_can_be_downloaded_as_a_spreadsheet_file(client, tmp_path):
    c = db.connect(paths.db_path(tmp_path))
    now = time.time()
    db.insert_moments(
        c,
        [
            Run(GAZE_TRACK, "left", now - 60, now - 57.5),
            Run(ACTION_TRACK, "phone", now - 40, now - 30),
        ],
    )
    c.close()
    response = client.get("/moments.csv")
    assert response.headers["content-type"].startswith("text/csv")
    assert "deskwatch_moments_" in response.headers["content-disposition"]
    lines = response.text.strip().splitlines()
    assert lines[0] == "local_start,local_end,duration_s,what,kind"
    assert len(lines) == 3
    assert lines[1].endswith(",2.5,Looked left,left")
    assert lines[2].endswith(",10.0,Phone in hand,phone")


def test_live_commands_only_go_to_a_tracker_that_is_there(client, tmp_path):
    assert client.post("/live/command/explode").status_code == 400
    nobody = client.post("/live/command/pause").json()
    assert nobody["ok"] is False

    c = db.connect(paths.db_path(tmp_path))
    now = time.time()
    db.write_status(
        c, state=Activity.AT_DESK, paused_reason=None, state_since_utc=now - 60,
        reading=None, open_segment_start_utc=now - 60, pending=None,
        camera_status=camera.CAMERA_OK, fps=1.0, paused=False, now=now,
    )
    assert client.post("/live/command/recentre").json() == {"ok": True}
    assert [r["command"] for r in db.take_commands(c, time.time())] == ["recentre"]
    c.close()


def test_a_live_command_from_another_website_is_refused(client):
    response = client.post("/live/command/pause", headers={"Origin": "https://evil.example"})
    assert response.status_code == 403


def test_the_hub_remembers_head_direction_thinly_and_only_while_watching():
    hub = Hub("k")
    for i in range(100):  # 100 readings, 20 ms apart: two seconds
        hub.remember(reading(1_000_000 + i * 20, yaw=i))
    assert 12 <= len(hub.trail) <= 16, "kept about seven a second, not fifty"
    gaps = [b[0] - a[0] for a, b in zip(hub.trail, list(hub.trail)[1:], strict=False)]
    assert min(gaps) >= TRAIL_GAP_MS

    kept = len(hub.trail)
    hub.remember({"t": 1_010_000, "watching": False, "paused": True})
    hub.remember(reading(1_020_000, yaw="left"))  # nonsense is not a number
    assert len(hub.trail) == kept + 1 and hub.trail[-1][1] is None


def test_the_hub_drops_old_head_direction():
    hub = Hub("k")
    hub.remember(reading(1_000_000))
    hub.remember(reading(1_000_000 + 11 * 60 * 1000))
    assert len(hub.trail) == 1


def test_a_deletion_reaches_the_hub_and_the_page(client):
    key = {KEY_HEADER: client.hub.key}
    for i in range(10):
        client.post("/live/ingest", content=json.dumps(reading(1000 * i)), headers=key)
    assert len(client.hub.trail) == 10

    notice = reading(10_000, forget=[[3000, 6000, 9500]])
    client.post("/live/ingest", content=json.dumps(notice), headers=key)
    assert [s[0] for s in client.hub.trail] == [0, 1000, 2000, 7000, 8000, 9000, 10_000]
    data = client.get("/live/recent?trace=1").json()
    assert data["forgets"] == [[3000, 6000, 9500]]
    assert len(data["trace"]) == 7

    # "Delete everything" has no limits, but never reaches past when it was said.
    everything = reading(11_000, forget=[[None, None, 10_500], "nonsense", [1, 2]])
    client.post("/live/ingest", content=json.dumps(everything), headers=key)
    assert [s[0] for s in client.hub.trail] == [11_000]
    assert client.hub.forgets == [[3000, 6000, 9500], [None, None, 10_500]]


def test_a_waiting_page_is_handed_each_new_reading():
    hub = Hub("k")

    async def scenario():
        assert await hub.next(after=-1, timeout=0.05) is None, "nothing yet"
        waiting = asyncio.create_task(hub.next(after=hub.seq, timeout=2.0))
        await asyncio.sleep(0.01)
        await hub.publish(b'{"t":1}')
        seq, raw = await waiting
        assert raw == b'{"t":1}' and seq == hub.seq
        assert hub.fresh
        assert await hub.next(after=seq, timeout=0.05) is None, "the same one is not repeated"

    asyncio.run(scenario())


def test_tracker_to_browser_over_a_real_connection(tmp_path):
    """The whole road once: a reading offered by the tracker's publisher comes
    out of the dashboard's stream, and the tracker learns someone is watching."""
    import uvicorn

    port = free_port()
    config = Config(web_port=port)
    app = create_app(tmp_path, config)
    server = uvicorn.Server(
        uvicorn.Config(
            app, host=config.web_host, port=port, log_level="error",
            timeout_graceful_shutdown=1,
        )
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    assert wait_for(lambda: server.started, 10)

    pub = Publisher(config.web_host, port, app.state.hub.key)
    pub.start()
    listener = http.client.HTTPConnection(config.web_host, port, timeout=5)
    try:
        listener.request("GET", "/live/stream")
        response = listener.getresponse()
        assert response.status == 200
        assert response.getheader("content-type").startswith("text/event-stream")
        assert wait_for(lambda: app.state.hub.viewers == 1)

        feed = LiveFeed()
        got = None
        for _ in range(40):
            _, message = feed.frame(time.time(), [someone()], [SITTING], ASPECT)
            pub.offer(message)
            time.sleep(0.02)
        while got is None:
            line = response.fp.readline()
            assert line, "the stream ended before a reading came"
            if line.startswith(b"data: "):
                got = json.loads(line[6:])
        assert got["watching"] and got["gaze"] == "screen" and len(got["kp"]) == 17
        assert wait_for(lambda: pub.viewers == 1), "the tracker knows a page is open"
    finally:
        pub.stop()
        # The page is still listening when the dashboard is told to stop.
        began = time.monotonic()
        server.should_exit = True
        thread.join(timeout=10)
        took = time.monotonic() - began
        listener.close()
    assert not thread.is_alive(), "the dashboard stops even though a page is listening"
    assert took < 5, "and does not wait long for the page to go away first"


# --------------------------------------------------------------------------
# The tracker's fast looks
# --------------------------------------------------------------------------


class LivePerception:
    """Hands back whoever the test has put in front of the camera."""

    def __init__(self) -> None:
        self.people: list[Person] = [someone()]
        self.objects: list[DetectedObject] = []
        self.fast_sizes: list[int | None] = []

    def load(self) -> None:
        pass

    def perceive(self, frame):
        return list(self.people), [SITTING] * len(self.people), list(self.objects)

    def pose(self, frame, imgsz=None):
        self.fast_sizes.append(imgsz)
        return list(self.people), [SITTING] * len(self.people)


class Recorder(NullPublisher):
    def __init__(self) -> None:
        self.messages: list[dict] = []
        self.forgot: list[tuple] = []
        self.viewers = 1

    def offer(self, message: dict) -> None:
        self.messages.append(message)

    def forget(self, start=None, end=None, at=None) -> None:
        self.forgot.append((start, end, at))


class NoHotkey:
    active = False

    def start(self):
        pass

    def stop(self):
        pass


def live_tracker(tmp_path, seconds: int = 600):
    fake = FakeCamera(["person_at_desk"] * seconds * 12)
    perception = LivePerception()
    recorder = Recorder()
    tracker = Tracker(
        tmp_path, Config(), source=fake, perception=perception,
        hotkey=NoHotkey(), publisher=recorder,
    )
    tracker.capture = CaptureThread(fake)
    tracker.frame_timeout = 0.001
    fake.open()
    return tracker, fake, perception, recorder


def run_seconds(tracker, fake, start: float, seconds: int, looks: int = 8) -> None:
    """One tick a second with `looks` fast looks in between, as the loop does."""
    for s in range(seconds):
        tracker.capture.queue.put(fake.read())
        tracker._tick(start + s)
        for i in range(1, looks + 1):
            tracker.capture.queue.put(fake.read())
            tracker._fast_look(start + s + i / (looks + 1), 0.001)


def test_between_ticks_the_tracker_looks_many_times_a_second(tmp_path):
    tracker, fake, perception, recorder = live_tracker(tmp_path)
    try:
        run_seconds(tracker, fake, T0, 5)
        watching = [m for m in recorder.messages if m["watching"]]
        assert len(watching) == 5 * 9, "one reading per look: the tick's and the fast ones"
        assert set(perception.fast_sizes) == {tracker.config.live_imgsz}
        last = watching[-1]
        assert last["gaze"] == "screen" and len(last["kp"]) == 17
        assert last["activity"]["label"], "each reading says what is being recorded"
    finally:
        tracker.conn.close()


def test_sitting_at_a_camera_with_no_zones_drawn_counts_as_being_at_the_desk(tmp_path):
    tracker, fake, _, recorder = live_tracker(tmp_path)
    try:
        run_seconds(tracker, fake, T0, 30, looks=1)
        assert tracker.fsm.state is Activity.AT_DESK
        assert recorder.messages[-1]["activity"]["state"] == Activity.AT_DESK.value
        assert "no zones" in recorder.messages[-1]["activity"]["reason"]
    finally:
        tracker.conn.close()


def test_a_look_away_is_stored_to_the_second(tmp_path):
    tracker, fake, perception, _ = live_tracker(tmp_path)
    try:
        run_seconds(tracker, fake, T0, 4)
        perception.people = [someone(yaw=40)]
        run_seconds(tracker, fake, T0 + 4, 3)
        perception.people = [someone()]
        run_seconds(tracker, fake, T0 + 7, 3)

        rows = db.moments_between(tracker.conn, T0, T0 + 20)
        left = [r for r in rows if r["kind"] == "left"]
        assert len(left) == 1
        assert left[0]["start_utc"] - T0 == pytest.approx(4.0, abs=0.7)
        assert left[0]["end_utc"] - T0 == pytest.approx(7.0, abs=0.7)
    finally:
        tracker.conn.close()


def test_pausing_stops_the_live_view_and_closes_what_was_open(tmp_path):
    tracker, fake, _, recorder = live_tracker(tmp_path)
    try:
        run_seconds(tracker, fake, T0, 4)
        tracker.set_paused(True, T0 + 3.95)
        tracker._tick(T0 + 4)
        last = recorder.messages[-1]
        assert last["watching"] is False and last["paused"] is True
        assert "kp" not in last, "nothing about the body is sent while paused"
        rows = db.moments_between(tracker.conn, T0, T0 + 20)
        assert [(r["track"], r["kind"]) for r in rows] == [(GAZE_TRACK, "screen")]
        assert rows[0]["end_utc"] <= T0 + 4
    finally:
        tracker.conn.close()


def test_forgetting_a_span_forgets_its_moments_and_tells_the_live_page(tmp_path):
    tracker, fake, perception, recorder = live_tracker(tmp_path)
    try:
        run_seconds(tracker, fake, T0, 4)
        perception.people = [someone(yaw=40)]
        run_seconds(tracker, fake, T0 + 4, 3)
        perception.people = [someone()]
        run_seconds(tracker, fake, T0 + 7, 3)

        web = db.connect(paths.db_path(tmp_path))
        db.delete_range(web, T0 + 3, T0 + 8)
        web.close()
        run_seconds(tracker, fake, T0 + 10, 2)

        assert recorder.forgot == [(T0 + 3, T0 + 8, T0 + 10)]
        rows = db.moments_between(tracker.conn, T0, T0 + 20)
        assert all(r["end_utc"] <= T0 + 3 or r["start_utc"] >= T0 + 8 for r in rows)
        assert "left" not in [r["kind"] for r in rows]
    finally:
        tracker.conn.close()


def test_a_tracker_with_the_live_view_switched_off_only_ticks(tmp_path):
    fake = FakeCamera(["person_at_desk"] * 10)
    tracker = Tracker(
        tmp_path, Config(live_enabled=False), source=fake,
        perception=LivePerception(), hotkey=NoHotkey(), publisher=Recorder(),
    )
    try:
        assert tracker.live is None
        tracker.capture = CaptureThread(fake)
        tracker.frame_timeout = 0.001
        fake.open()
        tracker.capture.queue.put(fake.read())
        tracker._tick(T0)
        assert tracker.publisher.messages == []
        assert db.moments_between(tracker.conn, T0 - 10, T0 + 10) == []
    finally:
        tracker.conn.close()


def test_how_often_it_looks_depends_on_who_is_there(tmp_path):
    tracker, fake, _, recorder = live_tracker(tmp_path)
    try:
        cfg = tracker.config
        tracker._person_seen_at = time.perf_counter()
        recorder.viewers = 1
        assert tracker._fast_interval() == pytest.approx(1 / cfg.live_fps)
        recorder.viewers = 0
        assert tracker._fast_interval() == pytest.approx(1 / cfg.live_fps_background)
        tracker._person_seen_at = time.perf_counter() - 60
        assert tracker._fast_interval() == pytest.approx(1 / cfg.live_fps_empty)
    finally:
        tracker.conn.close()


# --------------------------------------------------------------------------
# The camera hands over the size that was asked for
# --------------------------------------------------------------------------


def test_a_camera_that_ignores_the_size_asked_for_is_shrunk_to_it():
    cam = camera.Camera(0, max_width=1280, max_height=720)
    big = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert cam._fit(big).shape == (720, 1280, 3)
    tall = np.zeros((1200, 1600, 3), dtype=np.uint8)
    assert cam._fit(tall).shape == (720, 960, 3), "the shape is kept, never stretched"
    small = np.zeros((480, 640, 3), dtype=np.uint8)
    assert cam._fit(small) is small, "a frame that already fits is left alone"


def test_the_capture_thread_reads_as_fast_as_it_is_told_to():
    class Counting:
        def __init__(self):
            self.reads = 0

        def open(self):
            return True

        def read(self):
            self.reads += 1
            return np.zeros((4, 4, 3), dtype=np.uint8)

        def release(self):
            pass

    source = Counting()
    capture = CaptureThread(source)
    capture.interval = 0.02
    capture.start()
    try:
        time.sleep(0.6)
    finally:
        capture.stop()
    assert source.reads >= 12, "about fifty a second were asked for; five would be the old pace"


def test_the_newest_frame_is_handed_over_when_the_reader_fell_behind():
    capture = CaptureThread(FakeCamera([]))
    old, new = np.zeros((2, 2, 3), np.uint8), np.ones((2, 2, 3), np.uint8)
    capture.queue.put(old)
    capture.queue.put(new)
    assert capture.latest(timeout=0.01) is new
    assert capture.latest(timeout=0.01) is None, "and the stale one is gone, not next"


# --------------------------------------------------------------------------
# The face and the hands: a few numbers more, and never the face itself
# --------------------------------------------------------------------------

A_FACE = FaceReading(4.0, -2.0, 1.0, 6.5, 3.25, 0.1, 0.12, 0.05)


def a_hand(gesture=None, side="right"):
    points = tuple((0.5 + i * 0.004, 0.6 - i * 0.004) for i in range(21))
    return SeenHand(side, points, gesture, 0.9 if gesture else 0.0)


def test_a_face_adds_eight_numbers_to_the_message_and_nothing_else():
    feed = LiveFeed()
    _, without = feed.frame(T0, [someone()], [SITTING], ASPECT)
    assert "face" not in without and without["eyes"] is False

    _, message = feed.frame(T0 + 0.1, [someone()], [SITTING], ASPECT, face=A_FACE)
    assert message["eyes"] is True
    assert message["face"] == {
        "yaw": 4.0, "pitch": -2.0, "roll": 1.0, "ex": 6.5, "ey": 3.2,
        "bl": 0.1, "br": 0.12, "mouth": 0.05,
    }  # fmt: skip
    # No list long enough to be a face's points has come along with it.
    extra = set(message) - set(without)
    assert extra == {"face"}
    assert all(isinstance(v, float) for v in message["face"].values())


def test_looking_with_the_eyes_shows_up_in_the_message():
    feed = LiveFeed()
    for i in range(100):
        feed.frame(T0 + i / 10, [someone()], [SITTING], ASPECT, face=A_FACE)
    aside = FaceReading(4.0, -2.0, 1.0, 34.0, 3.25, 0.1, 0.12, 0.05)
    for i in range(100, 110):
        _, message = feed.frame(T0 + i / 10, [someone()], [SITTING], ASPECT, face=aside)
    assert message["gaze"] == "left" and message["gaze_label"] == "Looking left"


def test_hands_travel_as_points_and_a_held_gesture_becomes_an_action():
    feed = LiveFeed()
    watch(feed, T0, 2.0)
    for i in range(12):
        t = T0 + 2 + i / 10
        feed.saw_hands(t, [a_hand("thumbs_up")])
        _, message = feed.frame(t, [someone()], [SITTING], ASPECT)
    hand = message["hand_points"][0]
    assert hand["s"] == "right" and hand["g"] == "thumbs_up"
    assert len(hand["p"]) == 21 and all(len(p) == 2 for p in hand["p"])
    assert "thumbs_up" in message["actions"]
    assert "Thumbs up" in message["action_labels"]


def test_a_hand_seen_a_while_ago_is_not_drawn_as_if_it_were_still_there():
    feed = LiveFeed()
    feed.saw_hands(T0, [a_hand()])
    _, fresh = feed.frame(T0 + 0.2, [someone()], [SITTING], ASPECT)
    _, stale = feed.frame(T0 + 0.2 + HANDS_FRESH_S + 0.1, [someone()], [SITTING], ASPECT)
    assert len(fresh["hand_points"]) == 1 and stale["hand_points"] == []
    feed.saw_hands(T0 + 5, [a_hand()])
    feed.stop(T0 + 5.1)
    _, after = feed.frame(T0 + 5.2, [someone()], [SITTING], ASPECT)
    assert after["hand_points"] == [], "pausing forgets the hands too"


def test_blinks_are_only_reported_when_looking_often_enough_to_catch_them():
    slow, quick = LiveFeed(), LiveFeed()
    for i in range(40):
        _, at_ten = slow.frame(T0 + i / 10, [someone()], [SITTING], ASPECT, face=A_FACE)
    for i in range(120):
        _, at_thirty = quick.frame(T0 + i / 30, [someone()], [SITTING], ASPECT, face=A_FACE)
    assert at_ten["blinks"] is None
    assert at_thirty["blinks"] == 0


def test_the_tracker_is_told_who_will_be_followed_before_the_frame_is_used():
    feed = LiveFeed()
    near, far = someone(scale=0.09), someone(scale=0.03, centre=(0.3, 0.3))
    assert feed.choose([]) is None
    assert feed.choose([far, near]) == 1
    feed.frame(T0, [far, near], [SITTING, SITTING], ASPECT)
    assert feed.choose([near, far]) == 0, "the same person, wherever they are in the list"


class FakeReader:
    """Stands in for FaceReader / HandReader."""

    def __init__(self, answer, fail_after: int | None = None) -> None:
        self.answer = answer
        self.calls: list[float] = []
        self.closed = False
        self.ready = True
        self.fail_after = fail_after

    def load(self) -> bool:
        return True

    def read(self, frame, kps, *rest):
        self.calls.append(rest[-1] if rest and isinstance(rest[-1], float) else 0.0)
        assert frame is not None and len(kps) == 17
        if self.fail_after is not None and len(self.calls) > self.fail_after:
            self.ready = False  # what the real readers do when the model breaks
            return None if not isinstance(self.answer, tuple) else ()
        return self.answer

    def close(self) -> None:
        self.closed = True


def test_without_the_model_files_the_tracker_has_no_face_or_hand_reader(tmp_path):
    tracker, *_ = live_tracker(tmp_path)
    try:
        assert tracker.face is None and tracker.hands is None
    finally:
        tracker.conn.close()


def test_with_the_model_files_there_the_readers_get_a_folder_to_unpack_into(tmp_path):
    """Without that folder neither reader can load, and the live view would
    quietly fall back to "head only"."""
    from deskwatch.face import FaceReader
    from deskwatch.hands import HandReader
    from deskwatch.ovrun import CACHE_DIR_NAME

    for name in (Config().face_model, Config().hand_model):
        (tmp_path / name).write_bytes(b"present")
    tracker = Tracker(
        tmp_path, Config(), source=FakeCamera([]), perception=LivePerception(),
        hotkey=NoHotkey(), publisher=Recorder(),
    )
    try:
        assert isinstance(tracker.face, FaceReader) and isinstance(tracker.hands, HandReader)
        assert tracker.face.cache_dir == tmp_path / CACHE_DIR_NAME
        assert tracker.hands.cache_dir == tmp_path / CACHE_DIR_NAME
        assert tracker.face.model_path == tmp_path / Config().face_model
    finally:
        tracker.conn.close()


def test_the_face_is_read_on_every_look_and_the_hands_less_often(tmp_path):
    tracker, fake, _, recorder = live_tracker(tmp_path)
    tracker.face = FakeReader(A_FACE)
    tracker.hands = FakeReader((a_hand("open_palm"),))
    tracker.config.live_hands_fps = 3.0
    try:
        run_seconds(tracker, fake, T0, 4)
        watching = [m for m in recorder.messages if m["watching"]]
        assert len(tracker.face.calls) == len(watching) == 4 * 9
        assert all(m["face"]["ex"] == 6.5 and m["eyes"] for m in watching)
        assert 4 * 3 - 2 <= len(tracker.hands.calls) <= 4 * 3 + 2
        assert watching[-1]["hand_points"][0]["g"] == "open_palm"
        assert "open_palm" in watching[-1]["actions"]
        assert watching[-1]["engine"] is None  # the stand-in has no backend to name
    finally:
        tracker.conn.close()


def test_switching_the_face_and_hands_off_in_the_config_is_honoured(tmp_path):
    for name in (Config().face_model, Config().hand_model):
        (tmp_path / name).write_bytes(b"present")
    cfg = Config(live_face=False, live_hands=False)
    tracker = Tracker(
        tmp_path, cfg, source=FakeCamera([]), perception=LivePerception(),
        hotkey=NoHotkey(), publisher=Recorder(),
    )
    try:
        assert tracker.face is None and tracker.hands is None
    finally:
        tracker.conn.close()


def test_a_reader_that_breaks_is_dropped_and_tracking_goes_on(tmp_path):
    tracker, fake, _, recorder = live_tracker(tmp_path)
    tracker.face = FakeReader(A_FACE, fail_after=5)
    tracker.hands = FakeReader((a_hand(),), fail_after=1)
    try:
        run_seconds(tracker, fake, T0, 3)
        assert tracker.face is None and tracker.hands is None
        watching = [m for m in recorder.messages if m["watching"]]
        assert len(watching) == 3 * 9, "every look still produced a reading"
        assert "face" in watching[0] and "face" not in watching[-1]
        assert watching[-1]["gaze"] == "screen"
    finally:
        tracker.conn.close()


def test_nobody_in_view_means_no_face_or_hands_are_looked_for(tmp_path):
    tracker, fake, perception, _ = live_tracker(tmp_path)
    tracker.face = FakeReader(A_FACE)
    tracker.hands = FakeReader(())
    perception.people = []
    try:
        run_seconds(tracker, fake, T0, 2)
        assert tracker.face.calls == [] and tracker.hands.calls == []
    finally:
        tracker.conn.close()


def test_the_readers_are_closed_when_the_tracker_stops(tmp_path):
    tracker, fake, _, _ = live_tracker(tmp_path)
    face_reader, hand_reader = FakeReader(A_FACE), FakeReader(())
    tracker.face, tracker.hands = face_reader, hand_reader
    run_seconds(tracker, fake, T0, 1)
    tracker._shutdown()
    assert face_reader.closed and hand_reader.closed

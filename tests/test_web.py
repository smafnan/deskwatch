"""The dashboard, end to end over HTTP: every route, plus the request guard.

No camera and no tracker process: the web app only ever reads and writes the
database, so a TestClient and a tmp_path are the whole world.
"""

from __future__ import annotations

import datetime as dt

import pytest
from fastapi.testclient import TestClient

from deskwatch import db, paths
from deskwatch.activities import Activity
from deskwatch.config import Config
from deskwatch.fsm import Segment
from deskwatch.rollups import local_day_bounds
from deskwatch.web.app import create_app

TODAY = dt.date.today()
DAY_START, DAY_END = local_day_bounds(TODAY)


@pytest.fixture()
def client(tmp_path):
    config = Config()
    app = create_app(tmp_path, config)
    # base_url matters: the guard checks the Host header against the
    # configured bind address, and this is what a real browser would send.
    with TestClient(app, base_url=f"http://{config.web_host}:{config.web_port}") as c:
        yield c


@pytest.fixture()
def conn(tmp_path, client):
    # The app initialised the schema at startup; reuse the same file.
    c = db.connect(paths.db_path(tmp_path))
    yield c
    c.close()


def seed_segment(conn, offset_s=3600.0, duration_s=600.0, activity=Activity.WATCHING_TV):
    # Heartbeats too: without them the whole span renders as "tracker off" and
    # the segment is (correctly) subtracted from the day.
    ts = DAY_START + offset_s - 60
    while ts <= DAY_START + offset_s + duration_s + 60:
        db.write_heartbeat(conn, ts, 1.0, 0, 1.0)
        ts += 60
    return db.insert_segment(
        conn,
        Segment(DAY_START + offset_s, DAY_START + offset_s + duration_s, activity, confidence=0.5),
    )


# --------------------------------------------------------------------------
# Views
# --------------------------------------------------------------------------


def test_a_fresh_data_dir_serves_pages_instead_of_500s(client):
    """The web process may start before the tracker ever created the schema."""
    r = client.get("/", follow_redirects=True)
    assert r.status_code == 200


def test_index_redirects_to_today(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 307
    assert r.headers["location"] == f"/day/{TODAY:%Y-%m-%d}"


def test_day_view_renders_a_seeded_segment(client, conn):
    seed_segment(conn)
    r = client.get(f"/day/{TODAY:%Y-%m-%d}")
    assert r.status_code == 200
    assert "Watching TV" in r.text


def test_a_garbage_day_in_the_url_is_a_404_not_a_silent_today(client):
    assert client.get("/day/not-a-date").status_code == 404
    assert client.get("/partials/day/2026-13-99").status_code == 404


def test_history_and_settings_render(client):
    assert client.get("/history").status_code == 200
    assert client.get("/settings").status_code == 200


def test_live_partial_renders_without_a_tracker(client):
    r = client.get("/partials/live")
    assert r.status_code == 200
    assert "Tracker" in r.text  # "Tracker not running" banner


# --------------------------------------------------------------------------
# Corrections and mappings
# --------------------------------------------------------------------------


def test_correcting_a_segment_sticks(client, conn):
    sid = seed_segment(conn)
    r = client.post(
        "/correct",
        data={"segment_id": sid, "activity": "praying", "day_str": f"{TODAY:%Y-%m-%d}"},
    )
    assert r.status_code == 200
    row = conn.execute("SELECT * FROM segments WHERE id = ?", (sid,)).fetchone()
    assert row["activity"] == "praying"
    assert row["corrected"] == 1


def test_correcting_to_a_camera_state_is_refused(client, conn):
    """'Paused' is a state of the camera, not something you did."""
    sid = seed_segment(conn)
    client.post(
        "/correct",
        data={"segment_id": sid, "activity": "paused", "day_str": f"{TODAY:%Y-%m-%d}"},
    )
    row = conn.execute("SELECT * FROM segments WHERE id = ?", (sid,)).fetchone()
    assert row["activity"] == Activity.WATCHING_TV.value


def test_remapping_an_activity_persists(client, conn):
    r = client.post(
        "/mapping",
        data={"activity": "at_desk", "mapping": "productive"},
        follow_redirects=False,
    )
    assert r.status_code == 303
    assert db.activity_map(conn)["at_desk"] == "productive"


def test_a_bad_mapping_is_refused_with_a_redirect_not_a_500(client, conn):
    r = client.post(
        "/mapping",
        data={"activity": "at_desk", "mapping": "amazing"},
        follow_redirects=False,
    )
    assert r.status_code == 303
    assert "Not+saved" in r.headers["location"]
    assert db.activity_map(conn)["at_desk"] == "neutral"


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------


def test_an_unknown_command_is_a_400(client):
    assert client.post("/command/reboot").status_code == 400


def test_pause_command_lands_in_the_queue(client, conn):
    r = client.post("/command/pause")
    assert r.status_code == 200
    queued = [row["command"] for row in db.take_commands(conn, 0)]
    assert queued == ["pause"]


# --------------------------------------------------------------------------
# Destructive routes
# --------------------------------------------------------------------------


def test_delete_day_requires_the_typed_confirmation(client, conn):
    seed_segment(conn)
    r = client.post(
        "/delete-day",
        data={"day_str": f"{TODAY:%Y-%m-%d}", "confirm": "yes please"},
        follow_redirects=False,
    )
    assert "Not+confirmed" in r.headers["location"]
    assert len(db.segments_between(conn, DAY_START, DAY_END)) == 1


def test_delete_day_deletes_the_day(client, conn):
    seed_segment(conn)
    client.post(
        "/delete-day",
        data={"day_str": f"{TODAY:%Y-%m-%d}", "confirm": "delete"},
    )
    assert db.segments_between(conn, DAY_START, DAY_END) == []


def test_delete_all_requires_its_own_longer_confirmation(client, conn):
    seed_segment(conn)
    client.post("/delete-all", data={"confirm": "DELETE"})
    assert len(db.segments_between(conn, DAY_START, DAY_END)) == 1
    client.post("/delete-all", data={"confirm": "delete everything"})
    assert db.segments_between(conn, DAY_START, DAY_END) == []


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------


def test_csv_export_shows_the_camera_guess_next_to_the_correction(client, conn):
    sid = seed_segment(conn)
    db.correct_segment(conn, sid, "praying")

    r = client.get(f"/export.csv?day={TODAY:%Y-%m-%d}")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/csv")
    lines = r.text.strip().splitlines()
    assert lines[0].startswith("local_start,")
    assert "praying" in lines[1]
    assert "watching_tv" in lines[1]  # the original guess, preserved
    assert "0.50" in lines[1]  # the original confidence, preserved


# --------------------------------------------------------------------------
# The request guard: localhost is not a security boundary against the browser
# --------------------------------------------------------------------------


def test_cross_origin_post_is_refused(client, conn):
    """A drive-by page must not be able to delete history via a form POST."""
    seed_segment(conn)
    r = client.post(
        "/delete-all",
        data={"confirm": "DELETE EVERYTHING"},
        headers={"Origin": "https://evil.example"},
    )
    assert r.status_code == 403
    assert len(db.segments_between(conn, DAY_START, DAY_END)) == 1


def test_cross_origin_referer_is_also_refused(client):
    r = client.post(
        "/command/pause", headers={"Referer": "https://evil.example/attack.html"}
    )
    assert r.status_code == 403


def test_same_origin_post_is_allowed(client):
    r = client.post(
        "/command/pause", headers={"Origin": "http://127.0.0.1:8752"}
    )
    assert r.status_code == 200


def test_a_foreign_host_header_is_refused_everywhere(client):
    """DNS rebinding sends a real request with the attacker's Host."""
    r = client.get("/", headers={"Host": "rebind.evil.example"})
    assert r.status_code == 400


def test_localhost_host_variants_are_accepted(client):
    for host in ("127.0.0.1:8752", "localhost:8752"):
        r = client.get("/", headers={"Host": host}, follow_redirects=False)
        assert r.status_code == 307, host


# --------------------------------------------------------------------------
# Guard: the port-less-origin bypass (regression)
# --------------------------------------------------------------------------


def test_allowed_hosts_has_no_portless_variants_off_port_80():
    from deskwatch.web.guard import _allowed_hosts

    allowed = _allowed_hosts("127.0.0.1", 8752)
    assert "127.0.0.1:8752" in allowed
    # The bare, port-less forms must NOT be accepted: :80 and :8752 are
    # different origins, and admitting "127.0.0.1" let a loopback:80 page pass.
    assert "127.0.0.1" not in allowed
    assert "localhost" not in allowed


def test_allowed_hosts_admits_bare_host_only_when_bound_to_port_80():
    from deskwatch.web.guard import _allowed_hosts

    allowed = _allowed_hosts("127.0.0.1", 80)
    assert "127.0.0.1" in allowed  # browser omits :80, so this is legitimate


def test_a_port_80_loopback_origin_cannot_bypass_the_guard(client, conn):
    """The exact bypass the review found: an Origin with the port omitted."""
    seed_segment(conn)
    r = client.post(
        "/delete-all",
        data={"confirm": "DELETE EVERYTHING"},
        headers={"Origin": "http://127.0.0.1"},  # implicit :80, a different origin
    )
    assert r.status_code == 403
    assert len(db.segments_between(conn, DAY_START, DAY_END)) == 1


# --------------------------------------------------------------------------
# Accessibility markers in the rendered markup (regression guards)
# --------------------------------------------------------------------------


def test_day_page_hides_decorative_bars_from_screen_readers(client, conn):
    seed_segment(conn)
    html = client.get(f"/day/{TODAY:%Y-%m-%d}").text
    # The colour-only timeline and split bar must be aria-hidden, with a text
    # equivalent pointing at the ordered segment list.
    assert 'class="timeline" aria-hidden="true"' in html
    assert "sr-only" in html


def test_base_layout_has_a_skip_link(client):
    html = client.get("/settings").text
    assert 'class="skip"' in html
    assert 'id="main"' in html


def test_stylesheet_ships_a_light_theme():
    from pathlib import Path

    css = (
        Path(__file__).resolve().parent.parent
        / "src/deskwatch/web/static/app.css"
    ).read_text()
    assert "prefers-color-scheme: light" in css
    assert "color-scheme: light dark" in css

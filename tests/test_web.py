"""The dashboard, end to end over HTTP: every route, plus the request guard.

No camera and no tracker process: the web app only ever reads and writes the
database, so a TestClient and a tmp_path are the whole world.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import re
import time

import pytest
from fastapi.testclient import TestClient

from deskwatch import camera, db, paths
from deskwatch.activities import Activity
from deskwatch.config import Config
from deskwatch.fsm import Segment
from deskwatch.rollups import local_day_bounds
from deskwatch.web import view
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


def tracker_reports_in(conn, *, camera_status=camera.CAMERA_OK, paused=False, age_s=0.0):
    """Write the status row a live tracker writes every second."""
    now = time.time() - age_s
    db.write_status(
        conn, state=Activity.AT_DESK, paused_reason=None, state_since_utc=now - 60,
        reading=None, open_segment_start_utc=now - 60, pending=None,
        camera_status=camera_status, fps=1.0, paused=paused, now=now,
    )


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
    tracker_reports_in(conn)
    r = client.post("/command/pause")
    assert r.status_code == 200
    queued = [row["command"] for row in db.take_commands(conn, 0)]
    assert queued == ["pause"]


def test_pause_is_not_queued_when_no_tracker_is_running(client, conn):
    """Regression: the click was saved and fired at the next start, hours or
    days later. With nothing running there is nothing to pause, and the page
    says so instead of pretending."""
    r = client.post("/command/pause")
    assert r.status_code == 200
    assert db.take_commands(conn, 0) == []
    assert "pause-toggle" not in r.text, "no button to press either"
    assert "not running" in r.text


def test_a_tracker_that_went_quiet_is_not_sent_commands(client, conn):
    tracker_reports_in(conn, age_s=60)  # crashed a minute ago; a restart is pending
    client.post("/command/pause")
    assert db.take_commands(conn, 0) == []


def test_a_cleanly_stopped_tracker_is_reported_as_not_running_at_once(client, conn):
    """`deskwatch stop` a second ago: the dashboard must not go on calling that
    "Starting up" until the status goes stale minutes later."""
    tracker_reports_in(conn, camera_status=camera.TRACKER_STOPPED)
    body = client.get("/partials/live").text
    assert "Tracker is not running" in body
    assert "pause-toggle" not in body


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


@pytest.mark.parametrize("bad", ["2026-02-30", "21/12/2026", "yesterday", "20266-12-21"])
def test_delete_day_with_an_unreadable_date_deletes_nothing(client, conn, bad):
    """Regression: a date the server could not read was quietly taken to mean
    today -- so a slip of the finger in the year deleted today instead."""
    seed_segment(conn)
    r = client.post(
        "/delete-day", data={"day_str": bad, "confirm": "DELETE"}, follow_redirects=False
    )
    assert r.status_code == 303
    assert "nothing+was+deleted" in r.headers["location"].lower()
    assert len(db.segments_between(conn, DAY_START, DAY_END)) == 1


def test_deleting_also_empties_the_tracker_log(client, conn, tmp_path):
    """The tracker's log used to carry a line a minute saying what you were
    doing. Deleting your history has to reach those lines too."""
    live = paths.log_path(tmp_path, "tracker.log")
    rotated = paths.log_path(tmp_path, "tracker.log.1")
    other = paths.log_path(tmp_path, "supervisor.log")
    live.write_text("heartbeat state=at_desk saw=at_desk posture=sitting\n", encoding="utf-8")
    rotated.write_text("segment sleeping 23:00-06:30\n", encoding="utf-8")
    other.write_text("supervisor started\n", encoding="utf-8")

    client.post("/delete-all", data={"confirm": "delete everything"})

    assert live.read_text(encoding="utf-8") == ""
    assert not rotated.exists()
    assert other.read_text(encoding="utf-8") == "supervisor started\n"

    live.write_text("segment eating 13:00-13:30\n", encoding="utf-8")
    client.post("/delete-day", data={"day_str": f"{TODAY:%Y-%m-%d}", "confirm": "delete"})
    assert live.read_text(encoding="utf-8") == ""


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


def test_the_csv_export_agrees_with_the_page_about_a_night_that_crosses_midnight(client, conn):
    """Regression: a sleep from 22:00 to 06:00 was exported whole on BOTH days,
    16 hours in all, while the two pages showed 2 h and 6 h."""
    from deskwatch.web import view

    first = TODAY - dt.timedelta(days=3)
    second = first + dt.timedelta(days=1)
    start, midnight = local_day_bounds(first)
    asleep, awake = start + 22 * 3600, start + 30 * 3600
    db.insert_segment(conn, Segment(asleep, awake, Activity.SLEEPING, confidence=0.9))
    ts = start
    while ts < start + 48 * 3600:
        db.write_heartbeat(conn, ts, 1.0, 0, 1.0)
        ts += 60

    for day, expected in ((first, midnight - asleep), (second, awake - midnight)):
        rows = list(csv.DictReader(io.StringIO(client.get(f"/export.csv?day={day}").text)))
        exported = sum(int(r["duration_s"]) for r in rows)
        on_page = view.day_view(conn, day)["rollup"].by_activity[Activity.SLEEPING.value]
        assert exported == on_page == expected


# --------------------------------------------------------------------------
# History that outlives the heartbeats
# --------------------------------------------------------------------------


def test_a_day_older_than_the_heartbeat_retention_still_shows_what_was_recorded(client, conn):
    """Regression: heartbeats are pruned after 90 days, and a day without
    heartbeats was drawn as "tracker off for 24 h" -- so every day older than
    that went blank, although its segments were still stored."""
    old = TODAY - dt.timedelta(days=100)
    start, _ = local_day_bounds(old)
    db.insert_segment(conn, Segment(start + 9 * 3600, start + 11 * 3600, Activity.AT_DESK))
    for ts in range(int(start + 9 * 3600), int(start + 11 * 3600) + 1, 60):
        db.write_heartbeat(conn, float(ts), 1.0, 0, 1.0)

    db.prune(conn, time.time())  # what every tracker start does

    body = client.get(f"/day/{old:%Y-%m-%d}").text
    assert "Nothing recorded" not in body
    assert "At desk" in body
    assert "2 h 00 m" in body
    assert "tracker was off" not in body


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
    # The drawn parts (the split bar and each row of the timeline) are hidden
    # from screen readers, with a text equivalent pointing at the ordered list.
    assert 'class="split" aria-hidden="true"' in html
    assert 'class="track" aria-hidden="true"' in html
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


# --------------------------------------------------------------------------
# Today and History must agree; a past day must describe itself
# --------------------------------------------------------------------------


def test_history_counts_the_segment_still_in_progress(conn):
    """Regression: History read only stored segments, so today's row ran behind
    the Today page by however long the current activity had been going."""
    now = time.time()
    started = max(DAY_START + 1, now - 2 * 3600)
    ts = started
    while ts <= now:
        db.write_heartbeat(conn, ts, 1.0, 0, 1.0)
        ts += 60
    db.write_status(
        conn, state=Activity.EXERCISING, paused_reason=None, state_since_utc=started,
        reading=None, open_segment_start_utc=started, pending=None,
        camera_status="ok", fps=1.0, paused=False, now=now,
    )

    today_row = view.history_table(conn, TODAY, days=7, now=now)[0]
    day = view.day_view(conn, TODAY, now=now)
    productive = next(b for b in day["buckets"] if b["name"] == "productive")

    assert productive["seconds"] > 0, "the open segment is on the Today page"
    assert today_row["productive"] == productive["human"]
    assert "Exercising" in today_row["top"]


def test_a_past_day_does_not_call_itself_today(client, conn):
    yesterday = TODAY - dt.timedelta(days=1)
    start, _ = local_day_bounds(yesterday)
    for ts in range(int(start + 3540), int(start + 4320), 60):
        db.write_heartbeat(conn, float(ts), 1.0, 0, 1.0)
    db.insert_segment(conn, Segment(start + 3600, start + 4200, Activity.AT_DESK))

    body = client.get(f"/day/{yesterday:%Y-%m-%d}").text
    assert "segments that day" in body
    assert "segments today" not in body


def test_deleting_a_day_redirects_to_a_valid_url(client, conn):
    seed_segment(conn)
    r = client.post(
        "/delete-day",
        data={"day_str": f"{TODAY:%Y-%m-%d}", "confirm": "delete"},
        follow_redirects=False,
    )
    location = r.headers["location"]
    assert r.status_code == 303
    assert " " not in location and "(" not in location
    assert client.get(location).status_code == 200


def test_the_dashboard_says_how_to_stop_before_calibrating(client):
    """It used to say "stop the tracker" when there was no command to do it."""
    assert "deskwatch stop" in client.get("/partials/live").text
    assert "deskwatch stop" in client.get("/settings").text


def test_a_segment_listed_twice_does_not_repeat_an_element_id(client, conn):
    """A low-confidence segment appears under "Check these" and again in the
    full list. Both rows used to carry the same id."""
    sid = seed_segment(conn)  # confidence 0.5, so it is in both lists
    body = client.get(f"/day/{TODAY:%Y-%m-%d}").text
    ids = re.findall(r'id="([^"]+)"', body)
    assert f"segment-{sid}" in ids and f"check-{sid}" in ids
    assert len(ids) == len(set(ids)), "duplicate ids: " + str(
        sorted({i for i in ids if ids.count(i) > 1})
    )


def test_a_row_has_one_correction_form_whose_button_names_the_activity(client, conn):
    """One form per row, not one per choice: the page is re-sent every 30 s.
    The pressed button carries the activity (checked in a real browser too)."""
    sid = seed_segment(conn)
    body = client.get(f"/partials/day/{TODAY:%Y-%m-%d}").text
    row = body.split(f'id="segment-{sid}"')[1].split('class="session"')[0]
    assert row.count("<form") == 1
    assert 'name="activity" value="cooking"' in row
    # ...and never offers the activity the segment already has.
    assert 'value="watching_tv"' not in row


def test_the_page_stops_polling_while_a_correction_menu_is_open(client):
    body = client.get(f"/day/{TODAY:%Y-%m-%d}").text
    assert "every 30s [!document.querySelector('#day-body details[open]')]" in body


# --------------------------------------------------------------------------
# Design: one colour language, a timeline that can be read, a list that hides
# nothing
# --------------------------------------------------------------------------


def beats(conn, start, end, step=60.0):
    ts = start
    while ts <= end:
        db.write_heartbeat(conn, ts, 1.0, 0, 1.0)
        ts += step


def running_now(conn, activity=Activity.AT_DESK, for_s=600.0):
    """A tracker that has been doing one thing for a while and still is."""
    now = time.time()
    started = max(DAY_START + 1, now - for_s)
    beats(conn, started, now, 30.0)
    db.write_status(
        conn, state=activity, paused_reason=None, state_since_utc=started,
        reading=None, open_segment_start_utc=started, pending=None,
        camera_status=camera.CAMERA_OK, fps=1.0, paused=False, now=now,
    )
    return started, now


def lanes_of(body):
    rows = body.split('class="lane"')[1:]
    return {re.search(r'data-activity="([^"]+)"', r).group(1): r for r in rows}


def test_pages_send_no_colours_of_their_own(client, conn):
    """Colour is the stylesheet's job: it holds one value for the light theme
    and one for the dark. A colour written into the page has a single value
    for both, which is how the activity names ended up unreadable."""
    seed_segment(conn)
    tracker_reports_in(conn)
    for url in (f"/day/{TODAY:%Y-%m-%d}", "/history", "/settings", "/partials/live"):
        body = client.get(url).text
        assert not re.search(r'style="[^"]*#[0-9a-fA-F]{3,8}\b', body), url
        assert "var(--" not in body, url
    assert not hasattr(view, "COLORS")


def test_the_timeline_is_one_named_row_per_activity(client, conn):
    """Any two activities can sit side by side on a single strip, and no set of
    fourteen colours can be told apart that way. Each activity gets its own
    row, and the row says in words what it is and what it counts as."""
    seed_segment(conn, offset_s=3600, activity=Activity.AT_DESK)
    seed_segment(conn, offset_s=7200, activity=Activity.ON_PHONE)
    lanes = lanes_of(client.get(f"/day/{TODAY:%Y-%m-%d}").text)

    assert {"at_desk", "on_phone"} <= set(lanes)
    assert "At desk" in lanes["at_desk"] and "On phone" in lanes["on_phone"]
    assert 'data-counts="neutral"' in lanes["at_desk"]
    assert 'data-counts="wasted"' in lanes["on_phone"]
    assert ">wasted<" in lanes["on_phone"].replace("\n", "").replace("  ", "")
    assert "10 m" in lanes["at_desk"]
    # Only the drawing is hidden from a screen reader; the words are not.
    assert 'class="track" aria-hidden="true"' in lanes["at_desk"]
    assert lanes["at_desk"].index("At desk") < lanes["at_desk"].index('class="track"')


def test_tracker_off_time_has_its_own_row_and_is_not_counted(client, conn):
    yesterday = TODAY - dt.timedelta(days=1)
    start, _ = local_day_bounds(yesterday)
    beats(conn, start + 3600, start + 7200)
    db.insert_segment(conn, Segment(start + 3600, start + 7200, Activity.AWAY))
    lanes = lanes_of(client.get(f"/day/{yesterday:%Y-%m-%d}").text)

    assert "Tracker off" in lanes["no_data"]
    assert 'data-counts="unknown"' in lanes["no_data"]
    assert "not counted" in lanes["no_data"]
    assert 'data-counts="neutral"' in lanes["away"]


def test_the_timeline_says_what_its_colours_mean_and_marks_the_hours(client, conn):
    seed_segment(conn)
    body = client.get(f"/day/{TODAY:%Y-%m-%d}").text
    legend = body.split('class="legend')[1].split("</p>")[0].lower()
    for word in ("productive", "neutral", "wasted", "not counted"):
        assert word in legend
    axis = body.split('class="axis"')[1].split("</div>")[0]
    for mark in ("00:00", "06:00", "12:00", "18:00", "24:00"):
        assert mark in axis


def test_check_these_says_how_many_it_is_not_showing(client, conn):
    """The heading counted nine and the list showed eight."""
    for i in range(10):
        seed_segment(conn, offset_s=3600 + i * 1200)
    body = client.get(f"/day/{TODAY:%Y-%m-%d}").text
    heading = body.split("Check these")[1].split("</h2>")[0]
    assert "10" in heading
    assert body.count('id="check-') == 8
    assert "2 more" in body


def test_an_empty_past_day_is_not_described_as_today(client):
    yesterday = TODAY - dt.timedelta(days=1)
    assert "yet today" in client.get(f"/day/{TODAY:%Y-%m-%d}").text
    past = client.get(f"/day/{yesterday:%Y-%m-%d}").text
    assert "yet today" not in past
    assert "Nothing was recorded on this day" in past


def test_an_empty_day_in_history_shows_a_dash_not_its_html_code(client):
    body = client.get("/history").text
    assert "&amp;mdash;" not in body


def test_what_is_happening_now_is_in_the_list_and_says_so(client, conn):
    """The current activity was drawn on the timeline and missing from the
    list under it, so the list did not add up to the day."""
    running_now(conn, Activity.AT_DESK)
    body = client.get(f"/partials/day/{TODAY:%Y-%m-%d}").text
    listed = body.split("Everything, in order")[-1]

    assert "At desk" in listed
    assert "in progress" in listed
    # It has no row in the database yet, so there is nothing to correct, and
    # nothing that would post "None" as a segment id.
    assert "<form" not in listed
    assert "None" not in body


def test_tracker_off_time_is_listed_with_its_times(client, conn):
    """Its times used to exist only in a mouse-over on the timeline."""
    yesterday = TODAY - dt.timedelta(days=1)
    start, _ = local_day_bounds(yesterday)
    for a, b in ((3600, 7200), (14400, 18000)):
        beats(conn, start + a, start + b)
        db.insert_segment(conn, Segment(start + a, start + b, Activity.AT_DESK))
    body = client.get(f"/day/{yesterday:%Y-%m-%d}").text
    listed = body.split("Everything, in order")[-1]

    assert "Tracker off" in listed
    assert "02:00 &ndash; 04:00" in listed
    assert "2 h 00 m" in listed


def test_a_segment_cut_in_two_by_an_outage_does_not_repeat_an_element_id(client, conn):
    yesterday = TODAY - dt.timedelta(days=1)
    start, _ = local_day_bounds(yesterday)
    beats(conn, start + 3600, start + 5400)
    beats(conn, start + 9000, start + 10800)
    db.insert_segment(
        conn, Segment(start + 3600, start + 10800, Activity.WATCHING_TV, confidence=0.5)
    )
    body = client.get(f"/day/{yesterday:%Y-%m-%d}").text
    ids = re.findall(r'id="([^"]+)"', body)
    assert len(ids) == len(set(ids)), "duplicate ids: " + str(
        sorted({i for i in ids if ids.count(i) > 1})
    )


def test_a_tab_left_open_past_midnight_is_sent_to_the_new_day(client):
    """Only a page that was opened as Today polls for its day, so a poll for
    any other day comes from a tab that has been open since before midnight."""
    yesterday = TODAY - dt.timedelta(days=1)
    stale = client.get(
        f"/partials/day/{yesterday:%Y-%m-%d}", headers={"HX-Request": "true"}
    )
    assert stale.headers.get("HX-Redirect") == f"/day/{TODAY:%Y-%m-%d}"

    fresh = client.get(
        f"/partials/day/{TODAY:%Y-%m-%d}", headers={"HX-Request": "true"}
    )
    assert "HX-Redirect" not in fresh.headers
    assert 'id="day-body"' in fresh.text


def test_the_today_link_does_not_remember_which_day_it_was(client):
    assert re.search(r'<a href="/"[^>]*>Today</a>', client.get("/settings").text)


def test_the_live_light_is_on_only_while_the_camera_is_in_use(client, conn):
    assert 'class="light on"' not in client.get("/partials/live").text
    tracker_reports_in(conn)
    assert 'class="light on"' in client.get("/partials/live").text
    tracker_reports_in(conn, camera_status=camera.CAMERA_RELEASED, paused=True)
    assert 'class="light on"' not in client.get("/partials/live").text


def test_settings_saves_every_mapping_with_one_button(client, conn):
    body = client.get("/settings").text
    assert body.count('action="/mappings"') == 1
    form = body.split('action="/mappings"')[1].split("</form>")[0]
    assert form.count('type="submit"') == 1
    assert form.count("<select") == len(view.CORRECTABLE)

    data = {f"map-{a}": db.activity_map(conn)[a] for a in view.CORRECTABLE}
    data["map-at_desk"] = "productive"
    data["map-on_phone"] = "neutral"
    r = client.post("/mappings", data=data, follow_redirects=False)

    assert r.status_code == 303
    saved = db.activity_map(conn)
    assert saved["at_desk"] == "productive"
    assert saved["on_phone"] == "neutral"
    assert saved["watching_tv"] == "wasted", "what was not changed is kept"


@pytest.mark.parametrize(
    "bad",
    [
        {"map-at_desk": "productive", "map-on_phone": "excellent"},
        {"map-at_desk": "productive", "map-paused": "wasted"},
        {"map-at_desk": "productive", "map-nonsense": "wasted"},
    ],
)
def test_one_bad_value_saves_nothing(client, conn, bad):
    before = db.activity_map(conn)
    r = client.post("/mappings", data=bad, follow_redirects=False)
    assert r.status_code == 303
    assert "Not+saved" in r.headers["location"]
    assert db.activity_map(conn) == before


def test_the_one_save_route_refuses_other_sites(client, conn):
    r = client.post(
        "/mappings",
        data={"map-at_desk": "productive"},
        headers={"Origin": "http://evil.example"},
    )
    assert r.status_code == 403
    assert db.activity_map(conn)["at_desk"] == "neutral"


def test_history_shows_a_month_and_agrees_with_every_day_page(conn):
    """One read of the range, split into days by the same code that draws a
    day page, so History cannot disagree with the day it links to."""
    started, now = running_now(conn, Activity.EXERCISING, for_s=1800.0)
    # A night that crosses midnight, three days back.
    _, midnight = local_day_bounds(TODAY - dt.timedelta(days=4))
    beats(conn, midnight - 3 * 3600, midnight + 5 * 3600)
    db.insert_segment(
        conn, Segment(midnight - 2 * 3600, midnight + 4 * 3600, Activity.ON_PHONE)
    )
    # ...and a short day with a stretch the tracker was off in the middle.
    start, _ = local_day_bounds(TODAY - dt.timedelta(days=10))
    beats(conn, start + 3600, start + 7200)
    beats(conn, start + 10800, start + 14400)
    db.insert_segment(conn, Segment(start + 3600, start + 14400, Activity.PRAYING))

    rows = view.history_table(conn, TODAY, days=30, now=now)
    mapping = db.activity_map(conn)

    assert [r["day"] for r in rows] == [
        TODAY - dt.timedelta(days=i) for i in range(30)
    ]
    for r in rows:
        roll = view.day_rollup(conn, r["day"], mapping, now)
        for name in ("productive", "neutral", "wasted"):
            assert r[f"{name}_s"] == pytest.approx(roll.by_mapping[name]), (
                r["day"], name,
            )
    by_day = {r["day"]: r for r in rows}
    assert by_day[TODAY]["productive_s"] == pytest.approx(now - started, abs=1)
    assert by_day[TODAY - dt.timedelta(days=4)]["wasted_s"] == pytest.approx(7200)
    assert by_day[TODAY - dt.timedelta(days=3)]["wasted_s"] == pytest.approx(14400)
    assert by_day[TODAY - dt.timedelta(days=10)]["productive_s"] == pytest.approx(7200)


def test_history_agrees_with_the_day_page_where_heartbeats_were_pruned(conn):
    old = TODAY - dt.timedelta(days=100)
    start, _ = local_day_bounds(old)
    beats(conn, start + 3600, start + 7200)
    db.insert_segment(conn, Segment(start + 3600, start + 7200, Activity.EXERCISING))
    now = time.time()
    db.prune(conn, now)

    rows = view.history_table(conn, old + dt.timedelta(days=2), days=7, now=now)
    row = {r["day"]: r for r in rows}[old]
    roll = view.day_rollup(conn, old, db.activity_map(conn), now)

    assert row["productive_s"] == pytest.approx(3600)
    assert row["productive_s"] == pytest.approx(roll.by_mapping["productive"])


def test_history_reads_the_range_once_however_long_it_is(conn):
    seed_segment(conn)
    seen = []
    conn.set_trace_callback(seen.append)
    view.history_table(conn, TODAY, days=7)
    week = len(seen)
    seen.clear()
    view.history_table(conn, TODAY, days=90)
    conn.set_trace_callback(None)

    assert len(seen) == week
    assert week <= 5


def test_the_history_page_offers_longer_ranges(client, conn):
    seed_segment(conn)
    body = client.get("/history").text
    assert body.count("<tr") == 31, "thirty days and the header"
    oldest = TODAY - dt.timedelta(days=89)
    long = client.get("/history?days=90").text
    assert long.count("<tr") == 91
    assert f"/day/{oldest:%Y-%m-%d}" in long
    # Anything else is the default, not an error and not a 10,000-row page.
    assert client.get("/history?days=100000").text.count("<tr") == 31


def test_after_a_correction_the_keyboard_stays_on_that_row(client, conn):
    """The whole day is redrawn after a correction, and whatever had the
    keyboard's attention went with it: the next Tab started from the top."""
    sid = seed_segment(conn)
    seed_segment(conn, offset_s=7200)
    day = f"{TODAY:%Y-%m-%d}"
    r = client.post(
        "/correct", data={"segment_id": sid, "activity": "praying", "day_str": day}
    )
    assert r.text.count("autofocus") == 1
    row = r.text.split(f'id="segment-{sid}"')[1].split('class="session"')[0]
    assert "autofocus" in row

    # A page that refreshes itself must never take the keyboard: only the
    # answer to a correction may.
    assert "autofocus" not in client.get(f"/partials/day/{day}").text
    assert "autofocus" not in client.get(f"/day/{day}").text


def test_correcting_from_check_these_moves_on_to_the_next_one(client, conn):
    first = seed_segment(conn, offset_s=3600)
    second = seed_segment(conn, offset_s=7200)
    r = client.post(
        "/correct",
        data={
            "segment_id": first, "activity": "praying",
            "day_str": f"{TODAY:%Y-%m-%d}", "source": "check", "pos": "0",
        },
    )
    assert r.text.count("autofocus") == 1
    assert f'id="check-{first}"' not in r.text
    row = r.text.split(f'id="check-{second}"')[1].split('class="session"')[0]
    assert "autofocus" in row

"""The dashboard. Binds to 127.0.0.1 only; serves no asset it does not ship.

Localhost is not a security boundary against the user's own browser: see
guard.install_localhost_guard, which refuses cross-origin POSTs and foreign
Host headers on every route here.
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import io
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.parse import quote, quote_plus

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import (
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .. import db, logging_setup, paths
from ..activities import ACTIVITY_LABELS
from ..attention import (
    GAZE_LABELS,
    GLANCE_S,
    PAST_LABELS,
    PITCH_ENTER,
    YAW_ENTER,
)
from ..config import Config
from ..rollups import format_clock, format_duration, local_day_bounds
from . import hub as livehub
from . import view
from .guard import install_localhost_guard

HERE = Path(__file__).parent


def asset_version(folder: Path) -> str:
    """A short stamp of the stylesheet and scripts this copy ships, put on the
    end of their addresses. A browser reuses a file it has seen at an address
    for as long as it likes; without the stamp an updated DeskWatch would keep
    its old look, and a new page would meet an old stylesheet."""
    digest = hashlib.sha256()
    for path in sorted(folder.iterdir()):
        if path.is_file():
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def create_app(data_dir: Path, config: Config) -> FastAPI:
    app = FastAPI(title="DeskWatch")
    install_localhost_guard(app, config.web_host, config.web_port)
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    templates = Jinja2Templates(directory=HERE / "templates")
    templates.env.filters["duration"] = format_duration
    templates.env.filters["clock"] = format_clock
    templates.env.globals["asset_v"] = asset_version(HERE / "static")

    db_file = paths.db_path(data_dir)

    # The web process may start before the tracker has ever run (or on a fresh
    # data dir). Without this, every page would 500 with "no such table".
    boot = db.connect(db_file)
    try:
        db.init_db(boot)
        live_key = db.live_key(boot)
    finally:
        boot.close()

    hub = livehub.Hub(live_key)
    app.state.hub = hub
    livehub.install(app, hub)

    def conn():
        return db.connect(db_file)

    def parse_day(value: str | None, *, strict: bool = False) -> date:
        """Parse YYYY-MM-DD. Empty means today; garbage is a 404 when the value
        came from the URL path (strict), today when it is an optional query."""
        if not value:
            return date.today()
        try:
            return datetime.strptime(value, "%Y-%m-%d").date()
        except ValueError:
            if strict:
                raise HTTPException(status_code=404, detail=f"not a date: {value}") from None
            return date.today()

    def forget_everywhere(c) -> None:
        """What a deletion owes beyond the rows themselves: the tracker's log
        (it may hold lines about what was recorded) and the write-ahead log."""
        logging_setup.erase(data_dir, "tracker")
        db.scrub(c)

    def render(name: str, request: Request, **ctx) -> HTMLResponse:
        ctx.setdefault("today", date.today())
        return templates.TemplateResponse(request, name, ctx)

    # -- views -------------------------------------------------------------

    @app.get("/")
    def index():
        return RedirectResponse(f"/day/{date.today():%Y-%m-%d}")

    @app.get("/day/{day_str}", response_class=HTMLResponse)
    def day(request: Request, day_str: str):
        d = parse_day(day_str, strict=True)
        c = conn()
        try:
            ctx = view.day_view(c, d)
            ctx["live"] = view.live_status(c, config.is_calibrated)
            ctx["is_today"] = d == date.today()
            ctx["prev_day"] = d - timedelta(days=1)
            ctx["next_day"] = d + timedelta(days=1)
            return render("day.html", request, **ctx)
        finally:
            c.close()

    @app.get("/history", response_class=HTMLResponse)
    def history(request: Request, day: str | None = None, days: str | None = None):
        d = min(parse_day(day), date.today())
        # One of the offered ranges, or the default: never a number from the
        # address bar, which could ask for a page of a hundred thousand rows.
        n = int(days) if days and days.isdigit() else 0
        if n not in view.HISTORY_RANGES:
            n = 30
        later = min(d + timedelta(days=n), date.today())
        c = conn()
        try:
            return render(
                "history.html", request, day=d, days=n,
                rows=view.history_table(c, d, n),
                ranges=view.HISTORY_RANGES,
                earlier=d - timedelta(days=n),
                later=later if later > d else None,
            )
        finally:
            c.close()

    @app.get("/settings", response_class=HTMLResponse)
    def settings(request: Request, message: str | None = None):
        c = conn()
        try:
            mapping = db.activity_map(c)
            return render(
                "settings.html", request,
                rows=[
                    {
                        "activity": a,
                        "label": ACTIVITY_LABELS.get(a, a),
                        "mapping": mapping.get(a, "unknown"),
                    }
                    for a in view.CORRECTABLE
                ],
                counts_as=view.COUNTS_AS,
                config=config, data_dir=data_dir, message=message,
                zones=config.zone_objects(),
            )
        finally:
            c.close()

    # -- live ----------------------------------------------------------------

    #: How much of the past the Live page asks for when it opens.
    live_history_s = 15 * 60

    @app.get("/live", response_class=HTMLResponse)
    def live_page(request: Request):
        c = conn()
        try:
            return render(
                "live.html", request,
                live=view.live_status(c, config.is_calibrated),
                focus=view.focus_day(c, date.today()),
                zones=config.zone_objects(),
                limits={"yaw": YAW_ENTER, "pitch": PITCH_ENTER, "glance": GLANCE_S},
            )
        finally:
            c.close()

    @app.get("/live/recent")
    def live_recent(trace: int = 0):
        """What the Live page needs that the stream does not carry: the runs
        that finished before it opened, today's totals, what was deleted since
        and (asked for once, when the page opens) the last minutes of head
        direction for the moving chart."""
        now = time.time()
        c = conn()
        try:
            status = view.live_status(c, config.is_calibrated)
            body = {
                "now": int(now * 1000),
                "runs": view.recent_moments(c, now, live_history_s),
                "focus": view.focus_day(c, date.today(), now),
                "labels": {"past": PAST_LABELS, "gaze": GAZE_LABELS},
                "forgets": hub.forgets,
                "status": {
                    "running": not status.stale,
                    "responsive": status.responsive,
                    "paused": status.paused,
                    "camera": status.camera,
                },
            }
            if trace:
                body["trace"] = list(hub.trail)
            return JSONResponse(body, headers={"Cache-Control": "no-store"})
        finally:
            c.close()

    @app.post("/live/command/{name}")
    def live_command(name: str):
        """Pause, resume and "this is my screen", for the Live page. The same
        rule as /command: only a tracker that is there to hear it is told."""
        if name not in ("pause", "resume", "recentre"):
            return JSONResponse({"ok": False, "error": "unknown command"}, status_code=400)
        c = conn()
        try:
            if not view.live_status(c, config.is_calibrated).responsive:
                return JSONResponse({"ok": False, "error": "the tracker is not running"})
            db.push_command(c, name)
            return JSONResponse({"ok": True})
        finally:
            c.close()

    # -- live fragments (htmx) ---------------------------------------------

    @app.get("/partials/live", response_class=HTMLResponse)
    def partial_live(request: Request):
        c = conn()
        try:
            return render(
                "_live.html", request, live=view.live_status(c, config.is_calibrated)
            )
        finally:
            c.close()

    @app.get("/partials/day/{day_str}", response_class=HTMLResponse)
    def partial_day(request: Request, day_str: str):
        d = parse_day(day_str, strict=True)
        # Only a page opened as Today polls this, so a poll for another day is
        # a tab that has been open since before midnight. Send it to the new
        # day, rather than leave yesterday on screen under the word Today.
        if d != date.today() and request.headers.get("HX-Request"):
            return Response(
                status_code=200,
                headers={"HX-Redirect": f"/day/{date.today():%Y-%m-%d}"},
            )
        c = conn()
        try:
            ctx = view.day_view(c, d)
            ctx["is_today"] = d == date.today()
            return render("_day_body.html", request, **ctx)
        finally:
            c.close()

    # -- corrections: your answer always wins ------------------------------

    @app.post("/correct", response_class=HTMLResponse)
    def correct(
        request: Request,
        segment_id: int = Form(...),
        activity: str = Form(...),
        day_str: str = Form(...),
        source: str = Form("segment"),
        pos: int = Form(0),
    ):
        d = parse_day(day_str)
        c = conn()
        try:
            if activity in view.CORRECTABLE:
                db.correct_segment(c, segment_id, activity)
            ctx = view.day_view(c, d)
            ctx["is_today"] = d == date.today()
            # The whole day is redrawn, and the button that was pressed goes
            # with it. Say where the keyboard should be afterwards: on the
            # next one to check if that is the list being worked through,
            # otherwise on the row that was just corrected.
            ctx["focus_id"] = f"segment-{segment_id}"
            if source == "check" and ctx["uncertain"]:
                nxt = ctx["uncertain"][min(max(pos, 0), len(ctx["uncertain"]) - 1)]
                ctx["focus_id"] = f"check-{nxt['key']}"
            return render("_day_body.html", request, **ctx)
        finally:
            c.close()

    # -- commands to the tracker -------------------------------------------

    @app.post("/command/{name}", response_class=HTMLResponse)
    async def command(request: Request, name: str):
        if name not in ("pause", "resume", "toggle_pause"):
            return HTMLResponse("unknown command", status_code=400)
        c = conn()
        try:
            # Only a tracker that is there to hear it gets a command. Queued
            # for one that is not, a Pause would lie in wait and fire at the
            # next start -- hours or days after it was clicked.
            live = view.live_status(c, config.is_calibrated)
            if live.responsive:
                db.push_command(c, name)
        finally:
            c.close()
        if not live.responsive:
            return render("_live.html", request, live=live)
        # The tracker picks this up on its next tick; give it one, then show
        # what actually happened rather than what we hope happened. Async sleep,
        # so no worker thread sits blocked while we wait.
        await asyncio.sleep(1.2)
        c = conn()
        try:
            return render(
                "_live.html", request, live=view.live_status(c, config.is_calibrated)
            )
        finally:
            c.close()

    # -- settings ----------------------------------------------------------

    @app.post("/mapping")
    def set_mapping(activity: str = Form(...), mapping: str = Form(...)):
        if mapping not in db.MAPPINGS or activity not in view.CORRECTABLE:
            return RedirectResponse("/settings?message=Not+saved", status_code=303)
        c = conn()
        try:
            db.set_mapping(c, activity, mapping)
            return RedirectResponse("/settings?message=Saved", status_code=303)
        finally:
            c.close()

    @app.post("/mappings")
    async def set_mappings(request: Request):
        """Every row of "What counts as what", saved by its one Save button.
        All of it is checked before any of it is written."""
        form = await request.form()
        wanted = {
            name.removeprefix("map-"): str(value)
            for name, value in form.items()
            if name.startswith("map-")
        }
        if not wanted or any(
            activity not in view.CORRECTABLE or mapping not in db.MAPPINGS
            for activity, mapping in wanted.items()
        ):
            return RedirectResponse("/settings?message=Not+saved", status_code=303)
        c = conn()
        try:
            db.set_mappings(c, wanted)
            return RedirectResponse("/settings?message=Saved", status_code=303)
        finally:
            c.close()

    # -- destructive, behind a typed confirmation --------------------------

    @app.post("/delete-day")
    def delete_day(day_str: str = Form(...), confirm: str = Form(...)):
        if confirm.strip().upper() != "DELETE":
            return RedirectResponse("/settings?message=Not+confirmed", status_code=303)
        # A date that cannot be read is refused, never guessed at: anywhere
        # else "today" is a harmless fallback, here it would delete today.
        try:
            d = datetime.strptime(day_str.strip(), "%Y-%m-%d").date()
        except ValueError:
            message = quote_plus("That is not a date, so nothing was deleted")
            return RedirectResponse(f"/settings?message={message}", status_code=303)
        start, end = local_day_bounds(d)
        c = conn()
        try:
            n = db.delete_range(c, start, end)
            forget_everywhere(c)
            # Quoted: a Location header is a URL, and raw spaces and
            # parentheses in one are only tolerated, not valid.
            message = quote(f"Deleted {n} segment(s) from {d}")
            return RedirectResponse(
                f"/settings?message={message}", status_code=303
            )
        finally:
            c.close()

    @app.post("/delete-all")
    def delete_everything(confirm: str = Form(...)):
        if confirm.strip().upper() != "DELETE EVERYTHING":
            return RedirectResponse("/settings?message=Not+confirmed", status_code=303)
        c = conn()
        try:
            db.delete_all(c)
            forget_everywhere(c)
            return RedirectResponse("/settings?message=All+history+deleted", status_code=303)
        finally:
            c.close()

    # -- export ------------------------------------------------------------

    @app.get("/export.csv")
    def export(day: str | None = None):
        d = parse_day(day)
        c = conn()
        try:
            mapping = db.activity_map(c)
            # The same rollup the page is drawn from: clipped to the day, with
            # tracker-off spans taken out. Exporting the stored rows instead
            # gave a night that crosses midnight in full on both days.
            rows = view.day_rollup(c, d, mapping, time.time()).segments
        finally:
            c.close()

        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow([
            "local_start", "local_end", "duration_s", "activity", "mapping",
            "confidence", "corrected", "camera_guessed",
        ])
        for r in rows:
            w.writerow([
                datetime.fromtimestamp(r["start_utc"]).isoformat(timespec="seconds"),
                datetime.fromtimestamp(r["end_utc"]).isoformat(timespec="seconds"),
                int(r["duration_s"]),
                r["activity"],
                mapping.get(r["activity"], "unknown"),
                f"{r['confidence']:.2f}",
                "yes" if r["corrected"] else "no",
                r["auto_activity"] or "",
            ])
        buf.seek(0)
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={
                "Content-Disposition": f'attachment; filename="deskwatch_{d:%Y%m%d}.csv"'
            },
        )

    @app.get("/moments.csv")
    def export_moments(day: str | None = None):
        """One day's moments -- every look away, phone pick-up and so on, to the
        second -- clipped to that day."""
        d = parse_day(day)
        start, end = local_day_bounds(d)
        end = min(end, time.time())
        c = conn()
        try:
            rows = db.moments_between(c, start, end)
        finally:
            c.close()

        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["local_start", "local_end", "duration_s", "what", "kind"])
        for r in rows:
            began, ended = max(r["start_utc"], start), min(r["end_utc"], end)
            w.writerow([
                datetime.fromtimestamp(began).isoformat(timespec="seconds"),
                datetime.fromtimestamp(ended).isoformat(timespec="seconds"),
                f"{ended - began:.1f}",
                PAST_LABELS.get(r["kind"], r["kind"]),
                r["kind"],
            ])
        return Response(
            buf.getvalue(),
            media_type="text/csv",
            headers={
                "Content-Disposition":
                    f'attachment; filename="deskwatch_moments_{d:%Y%m%d}.csv"'
            },
        )

    return app


def run(data_dir: Path, config: Config) -> None:
    import uvicorn

    uvicorn.run(
        create_app(data_dir, config),
        host=config.web_host,
        port=config.web_port,
        log_level="warning",
        # A Live page holds one request open for as long as it is on screen.
        # Without a limit, stopping DeskWatch would wait for every such page
        # to be closed first.
        timeout_graceful_shutdown=2,
        # None: do not let uvicorn install its own handlers. Its records then
        # reach ours (logging_setup) and land in web.log, instead of going only
        # to a stderr that nobody is reading -- or that does not exist at all
        # when DeskWatch is started without a console.
        log_config=None,
    )

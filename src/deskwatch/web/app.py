"""The dashboard. Binds to 127.0.0.1 only; serves no asset it does not ship.

Localhost is not a security boundary against the user's own browser: see
guard.install_localhost_guard, which refuses cross-origin POSTs and foreign
Host headers on every route here.
"""

from __future__ import annotations

import asyncio
import csv
import io
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .. import db, paths
from ..activities import ACTIVITY_LABELS
from ..config import Config
from ..rollups import format_clock, format_duration, local_day_bounds
from . import view
from .guard import install_localhost_guard

HERE = Path(__file__).parent


def create_app(data_dir: Path, config: Config) -> FastAPI:
    app = FastAPI(title="DeskWatch")
    install_localhost_guard(app, config.web_host, config.web_port)
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    templates = Jinja2Templates(directory=HERE / "templates")
    templates.env.filters["duration"] = format_duration
    templates.env.filters["clock"] = format_clock

    db_file = paths.db_path(data_dir)

    # The web process may start before the tracker has ever run (or on a fresh
    # data dir). Without this, every page would 500 with "no such table".
    boot = db.connect(db_file)
    try:
        db.init_db(boot)
    finally:
        boot.close()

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
    def history(request: Request, day: str | None = None):
        d = parse_day(day)
        c = conn()
        try:
            return render(
                "history.html", request, day=d, week=view.week_table(c, d),
                live=view.live_status(c, config.is_calibrated),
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
                        "color": view.COLORS.get(a, "#768390"),
                    }
                    for a in view.CORRECTABLE
                ],
                config=config, data_dir=data_dir, message=message,
                zones=config.zone_objects(),
                live=view.live_status(c, config.is_calibrated),
            )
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
    ):
        d = parse_day(day_str)
        c = conn()
        try:
            if activity in view.CORRECTABLE:
                db.correct_segment(c, segment_id, activity)
            ctx = view.day_view(c, d)
            ctx["is_today"] = d == date.today()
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
            db.push_command(c, name)
        finally:
            c.close()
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

    # -- destructive, behind a typed confirmation --------------------------

    @app.post("/delete-day")
    def delete_day(day_str: str = Form(...), confirm: str = Form(...)):
        if confirm.strip().upper() != "DELETE":
            return RedirectResponse("/settings?message=Not+confirmed", status_code=303)
        d = parse_day(day_str)
        start, end = local_day_bounds(d)
        c = conn()
        try:
            n = db.delete_range(c, start, end)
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
            return RedirectResponse("/settings?message=All+history+deleted", status_code=303)
        finally:
            c.close()

    # -- export ------------------------------------------------------------

    @app.get("/export.csv")
    def export(day: str | None = None):
        d = parse_day(day)
        start, end = local_day_bounds(d)
        c = conn()
        try:
            rows = db.segments_between(c, start, end)
            mapping = db.activity_map(c)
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
                int(r["end_utc"] - r["start_utc"]),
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

    return app


def run(data_dir: Path, config: Config) -> None:
    import uvicorn

    uvicorn.run(
        create_app(data_dir, config),
        host=config.web_host,
        port=config.web_port,
        log_level="warning",
        # None: do not let uvicorn install its own handlers. Its records then
        # reach ours (logging_setup) and land in web.log, instead of going only
        # to a stderr that nobody is reading -- or that does not exist at all
        # when DeskWatch is started without a console.
        log_config=None,
    )

"""`deskwatch calibrate` -- pick a camera, then draw and name your zones.

Zones are what make activity detection honest. "Lying down in the bed zone" is a
fact; "asleep" without a bed zone would be a guess. Draw as many as you like.

Frames are encoded to JPEG **in memory** and handed to the browser as base64 data
URIs; no image is ever written to disk, and the reference frame lives only in
this process's memory.
"""

from __future__ import annotations

import base64
import json
import threading
import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from . import camera as cam
from . import paths
from .activities import ZONE_LABELS, ZoneKind
from .config import Config
from .web.guard import install_localhost_guard

_CSS = """
:root { color-scheme: dark; }
body { font-family: -apple-system, system-ui, sans-serif; background:#0d1117; color:#e6edf3;
       margin:0; padding:28px; }
h1 { font-size:20px; margin:0 0 4px; }
p.sub { color:#8b949e; margin:0 0 20px; max-width:70ch; }
.grid { display:flex; flex-wrap:wrap; gap:16px; }
.cardimg { border:2px solid #30363d; border-radius:10px; overflow:hidden; background:#161b22;
           cursor:pointer; }
.cardimg:hover { border-color:#58a6ff; }
.cardimg img { display:block; width:320px; }
.cardimg .cap { padding:8px 12px; font-size:13px; }
button { background:#21262d; color:#e6edf3; border:1px solid #30363d; border-radius:8px;
         padding:9px 14px; font-size:14px; cursor:pointer; font-family:inherit; }
button.primary { background:#238636; border-color:#238636; color:#fff; font-weight:600; }
button:disabled { opacity:.45; cursor:not-allowed; }
select, input { background:#0d1117; border:1px solid #30363d; color:#e6edf3; border-radius:8px;
                padding:9px 10px; font-size:14px; font-family:inherit; }
.bar { display:flex; gap:10px; align-items:center; margin:14px 0; flex-wrap:wrap; }
canvas { border-radius:10px; cursor:crosshair; max-width:100%; border:1px solid #30363d; }
table { border-collapse:collapse; margin-top:14px; font-size:14px; width:100%; max-width:620px; }
td, th { text-align:left; padding:8px 10px; border-bottom:1px solid #30363d; }
th { color:#8b949e; font-size:12px; text-transform:uppercase; }
.pill { display:inline-block; width:12px; height:12px; border-radius:3px; }
.muted { color:#8b949e; font-size:13px; }
"""

#: One colour per zone, so the overlay is readable.
ZONE_COLORS = [
    "#58a6ff", "#3fb950", "#d29922", "#f85149",
    "#a371f7", "#39c5cf", "#db6d28", "#db61a2",
]


def _jpeg_data_uri(frame) -> str:
    """Encode a frame to a base64 JPEG in memory. Never touches the disk."""
    import cv2

    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        raise RuntimeError("could not encode frame")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _js_json(obj) -> str:
    """JSON for embedding inside an inline <script> element.

    json.dumps ALONE is not safe here: it leaves '<' and '/' literal, so a
    value containing "</script>" would terminate the script element from the
    HTML tokenizer's point of view (the tokenizer does not understand JS string
    literals -- it just scans for </script). A zone named
    "</script><img src=x onerror=...>" would then execute. Escaping <, >, & to
    their \\u escapes keeps the JSON valid while making a breakout impossible;
    \\u2028/\\u2029 are line separators that are legal in JSON but break JS
    string literals.
    """
    return (
        json.dumps(obj)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _snapshot(index: int, config: Config):
    # The same capture size the tracker will use. Zones are stored as fractions
    # of the frame, so they only mean the same thing later if the frame they
    # were drawn on has the same field of view -- and many webcams crop
    # differently at different resolutions.
    c = cam.Camera(index, config.max_capture_width, config.max_capture_height)
    try:
        if not c.open():
            return None
        frame = None
        for _ in range(3):  # let auto-exposure settle
            frame = c.read()
            time.sleep(0.1)
        return frame
    finally:
        c.release()


class ZonePayload(BaseModel):
    zones: list[dict]
    #: The camera the user picked, carried in the (Origin-checked) POST rather
    #: than read from cross-request server state. A GET /zones/{i} is reachable
    #: cross-origin, so trusting a value it set would let another page steer
    #: which camera gets persisted; sourcing it from the save POST closes that.
    camera_index: int | None = None


def create_app(
    config: Config,
    data_dir: Path,
    candidates: dict[int, str],
    state: dict,
    shutdown: threading.Event,
) -> FastAPI:
    """Build the calibration web app.

    Split out of run() so it can be driven by a TestClient without a real
    camera or a uvicorn server. `candidates` maps a probed camera index to its
    in-memory JPEG data URI; `state`/`shutdown` are how run() learns the user
    finished.
    """
    app = FastAPI()
    install_localhost_guard(app, config.web_host, config.web_port)

    # _js_json, never string interpolation: zone names are user text and must
    # not be able to break out of the <script> context (see _js_json).
    kinds_json = _js_json(
        [{"value": k.value, "label": ZONE_LABELS[k.value]} for k in ZoneKind]
    )
    colors_json = _js_json(ZONE_COLORS)

    @app.get("/", response_class=HTMLResponse)
    def pick_camera() -> str:
        cards = "".join(
            f'<a class="cardimg" href="/zones/{i}"><img src="{uri}">'
            f'<div class="cap">Camera {i}</div></a>'
            for i, uri in candidates.items()
        )
        return f"""<!doctype html><meta charset="utf-8"><title>DeskWatch calibration</title>
<style>{_CSS}</style>
<h1>Step 1 of 2 &mdash; pick your camera</h1>
<p class="sub">Click the view that shows the room you want tracked. These snapshots
exist only in memory and are never saved.</p>
<div class="grid">{cards}</div>"""

    @app.get("/zones/{index}", response_class=HTMLResponse)
    def draw_zones(index: int) -> str:
        frame = _snapshot(index, config)
        if frame is None:
            return '<p>Could not read from that camera. <a href="/">Go back</a></p>'
        uri = _jpeg_data_uri(frame)
        h, w = frame.shape[:2]
        del frame

        existing = config.zones or []
        return f"""<!doctype html><meta charset="utf-8"><title>DeskWatch calibration</title>
<style>{_CSS}</style>
<h1>Step 2 of 2 &mdash; draw your zones</h1>
<p class="sub">
Zones are how activities get detected honestly. Click points around an area, name it,
pick what it is, and add it. <b>Bed</b> + lying down = sleeping. <b>Prayer mat</b> +
kneeling = praying. <b>Desk</b> + sitting = at desk. With no zones at all, sitting in
front of the camera is taken as being at your desk, and nothing else about the room
is known.
</p>

<div class="bar">
  <input id="zname" placeholder="Zone name (e.g. My desk)" size="22">
  <select id="zkind"></select>
  <button class="primary" id="add" disabled>Add zone</button>
  <button id="undo">Undo point</button>
  <button id="clear">Clear points</button>
  <span class="muted" id="msg"></span>
</div>

<canvas id="c" width="{w}" height="{h}"></canvas>

<table>
  <thead><tr><th></th><th>Name</th><th>Type</th><th></th></tr></thead>
  <tbody id="zlist"></tbody>
</table>

<div class="bar">
  <button class="primary" id="save">Save and finish</button>
  <span class="muted">You can re-run calibrate any time to change these.</span>
</div>
<p class="muted" id="savemsg" role="status"></p>

<script>
const KINDS = {kinds_json};
const COLORS = {colors_json};
const W = {w}, H = {h};
let zones = {_js_json(existing)};
let pts = [];

const img = new Image();
const cv = document.getElementById('c'), ctx = cv.getContext('2d');
const sel = document.getElementById('zkind');
KINDS.forEach(k => {{
  const o = document.createElement('option');
  o.value = k.value; o.textContent = k.label; sel.appendChild(o);
}});
img.onload = draw;
img.src = "{uri}";

function poly(points, color, fill) {{
  if (!points.length) return;
  ctx.beginPath();
  ctx.moveTo(points[0][0]*W, points[0][1]*H);
  for (const p of points.slice(1)) ctx.lineTo(p[0]*W, p[1]*H);
  if (points.length > 2) ctx.closePath();
  ctx.fillStyle = fill; ctx.strokeStyle = color; ctx.lineWidth = 3;
  if (points.length > 2) ctx.fill();
  ctx.stroke();
  for (const p of points) {{
    ctx.beginPath(); ctx.arc(p[0]*W, p[1]*H, 5, 0, 6.284);
    ctx.fillStyle = '#fff'; ctx.fill();
  }}
}}

function draw() {{
  ctx.drawImage(img, 0, 0, W, H);
  zones.forEach((z, i) => {{
    const c = COLORS[i % COLORS.length];
    poly(z.polygon, c, c + '44');
    if (z.polygon.length) {{
      ctx.fillStyle = '#fff'; ctx.font = 'bold 16px sans-serif';
      ctx.fillText(z.name, z.polygon[0][0]*W + 8, z.polygon[0][1]*H - 8);
    }}
  }});
  poly(pts, '#ffffff', 'rgba(255,255,255,0.25)');
  renderList();
}}

function renderList() {{
  // DOM building with textContent, never innerHTML: zone names are user text.
  const tb = document.getElementById('zlist');
  tb.replaceChildren();
  zones.forEach((z, i) => {{
    const tr = document.createElement('tr');
    const c = COLORS[i % COLORS.length];

    const tdPill = document.createElement('td');
    const pill = document.createElement('span');
    pill.className = 'pill';
    pill.style.background = c;
    tdPill.appendChild(pill);

    const tdName = document.createElement('td');
    tdName.textContent = z.name;
    const tdKind = document.createElement('td');
    tdKind.className = 'muted';
    tdKind.textContent = z.kind;

    const tdDel = document.createElement('td');
    const del = document.createElement('button');
    del.textContent = 'Remove';
    del.onclick = () => {{ zones.splice(i, 1); draw(); }};
    tdDel.appendChild(del);

    tr.append(tdPill, tdName, tdKind, tdDel);
    tb.appendChild(tr);
  }});
}}

cv.addEventListener('click', e => {{
  const r = cv.getBoundingClientRect();
  // Normalised 0-1, so the zone survives a resolution change.
  pts.push([(e.clientX - r.left)/r.width, (e.clientY - r.top)/r.height]);
  document.getElementById('add').disabled = pts.length < 3;
  draw();
}});
document.getElementById('undo').onclick = () => {{
  pts.pop(); document.getElementById('add').disabled = pts.length < 3; draw();
}};
document.getElementById('clear').onclick = () => {{
  pts = []; document.getElementById('add').disabled = true; draw();
}};
document.getElementById('add').onclick = () => {{
  const name = document.getElementById('zname').value.trim() || sel.selectedOptions[0].textContent;
  zones.push({{name: name, kind: sel.value, polygon: pts}});
  pts = [];
  document.getElementById('zname').value = '';
  document.getElementById('add').disabled = true;
  draw();
}};
let confirmedEmpty = false;
document.getElementById('save').onclick = async () => {{
  const msg = document.getElementById('savemsg');
  // An outline that was drawn but never added is what the person meant to
  // save: add it for them rather than drop it without a word.
  if (pts.length >= 3) document.getElementById('add').onclick();
  if (pts.length > 0) {{
    msg.textContent = 'The outline you started has only ' + pts.length +
      ' point(s). Click at least 3 points around the area, or press Clear points, then save.';
    return;
  }}
  if (!zones.length && !confirmedEmpty) {{
    confirmedEmpty = true;
    msg.textContent = 'No zones are drawn. Without them, sitting in front of the camera ' +
      'counts as being at your desk and nothing else is known. To draw one: click points ' +
      'around an area in the picture, then Add zone. To save with no zones, press Save and finish again.';
    return;
  }}
  const res = await fetch('/save', {{
    method: 'POST', headers: {{'Content-Type': 'application/json'}},
    body: JSON.stringify({{zones: zones, camera_index: {index}}})
  }});
  msg.textContent = res.ok
    ? 'Saved ' + zones.length + ' zone(s). You can close this tab.' : 'Save failed.';
}};
</script>"""

    @app.post("/save")
    def save(payload: ZonePayload) -> JSONResponse:
        # The camera must be one we actually probed. This also rejects a /save
        # that arrives before any camera was picked (camera_index is None),
        # which would otherwise have crashed on int(None).
        if payload.camera_index is None or payload.camera_index not in candidates:
            return JSONResponse(
                {"ok": False, "error": "pick a camera first"}, status_code=400
            )
        clean = [
            {
                "name": str(z["name"])[:40],
                "kind": z["kind"],
                "polygon": [[float(x), float(y)] for x, y in z["polygon"]],
            }
            for z in payload.zones
            if len(z.get("polygon", [])) >= 3
        ]
        config.camera_index = int(payload.camera_index)
        config.zones = clean
        config.save(data_dir)
        state["done"] = True
        shutdown.set()
        return JSONResponse({"ok": True, "zones": len(clean)})

    return app


def run(data_dir_override: str | None = None) -> int:
    import uvicorn

    data_dir = paths.ensure_data_dir(data_dir_override)
    config = Config.load(data_dir)

    print("Probing cameras 0-5 ...")
    candidates: dict[int, str] = {}
    for index in range(6):
        frame = _snapshot(index, config)
        if frame is not None:
            candidates[index] = _jpeg_data_uri(frame)
            print(f"  camera {index}: ok")

    if not candidates:
        print("No cameras found.\n" + cam.PERMISSION_HELP)
        return 1

    state: dict = {"done": False}
    shutdown = threading.Event()
    app = create_app(config, data_dir, candidates, state, shutdown)

    host, port = config.web_host, config.web_port
    print(f"\nOpen http://{host}:{port} in your browser to finish calibration.")

    server = uvicorn.Server(
        uvicorn.Config(app, host=host, port=port, log_level="warning")
    )

    def watch() -> None:
        shutdown.wait()
        time.sleep(0.5)  # let the browser get its 200 back
        server.should_exit = True

    threading.Thread(target=watch, daemon=True).start()
    server.run()

    if not state["done"]:
        print("Calibration cancelled; nothing was changed.")
        return 1

    print(f"\nSaved camera {config.camera_index} and {len(config.zones)} zone(s):")
    for z in config.zones:
        print(f"  {z['name']}  ({z['kind']})")
    print("\nNext: uv run deskwatch start")
    return 0

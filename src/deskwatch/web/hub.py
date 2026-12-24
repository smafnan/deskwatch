"""The live hub: where the tracker's feed meets the Live page.

The tracker POSTs its newest reading here many times a second; every open Live
page holds one long request (server-sent events) and is handed each reading as
it lands. The hub keeps the newest reading and, for the moving chart, the last
ten minutes of two numbers per look (head left/right and up/down) -- in memory,
never on disk, gone when the dashboard stops. When the user deletes a span of
history the tracker says so here, and those numbers go too.

Who may talk to it:
  * Sending needs the live key (db.live_key), which only something that can
    read the data directory has.
  * Listening is refused to any other website's script: a browser says where a
    request comes from (Sec-Fetch-Site), and only this dashboard's own pages
    are answered.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import math
import time
from collections import deque

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from ..livefeed import KEY_HEADER

#: A reading is a few kilobytes. Anything much bigger is not a reading.
MAX_MESSAGE_BYTES = 256 * 1024
#: A silent stream gets a comment line this often, so the browser and anything
#: in between can tell a quiet room from a dead connection.
KEEPALIVE_S = 10.0
#: A reading older than this is the past: the tracker has stopped sending.
STALE_AFTER_S = 3.0
#: How far back the moving chart can be filled in when a page opens.
TRAIL_S = 10 * 60.0
#: Head direction is kept at most this often (about seven a second).
TRAIL_GAP_MS = 140


class Hub:
    def __init__(self, key: str) -> None:
        self.key = key
        self.seq = 0
        self.latest: bytes | None = None
        self.received_at = 0.0
        self.viewers = 0
        #: (time in ms, head left/right, head up/down) while someone was watched.
        self.trail: deque[tuple[int, float | None, float | None]] = deque()
        #: Recent deletions as [start ms, end ms, when ms]; None is "no limit".
        self.forgets: list[list[int | None]] = []
        self._changed: asyncio.Condition | None = None

    def _cond(self) -> asyncio.Condition:
        # Made on first use: it has to belong to the server's own event loop.
        if self._changed is None:
            self._changed = asyncio.Condition()
        return self._changed

    @property
    def fresh(self) -> bool:
        return self.latest is not None and time.monotonic() - self.received_at < STALE_AFTER_S

    def remember(self, message: dict) -> None:
        """Keep what the moving chart needs from one reading; obey a deletion."""
        for notice in message.get("forget") or ():
            self._forget(notice)
        t = message.get("t")
        if not message.get("watching") or not _number(t):
            return
        if self.trail and t - self.trail[-1][0] < TRAIL_GAP_MS:
            return
        yaw, pitch = message.get("yaw"), message.get("pitch")
        self.trail.append(
            (int(t), yaw if _number(yaw) else None, pitch if _number(pitch) else None)
        )
        while self.trail and self.trail[0][0] < t - TRAIL_S * 1000:
            self.trail.popleft()

    def _forget(self, notice) -> None:
        if not (isinstance(notice, list) and len(notice) == 3 and _number(notice[2])):
            return
        start, end, at = notice
        if not all(v is None or _number(v) for v in (start, end)):
            return
        low = -math.inf if start is None else start
        high = min(math.inf if end is None else end, at)
        self.trail = deque(s for s in self.trail if not low <= s[0] <= high)
        if notice not in self.forgets:
            self.forgets.append([start, end, at])
            del self.forgets[:-20]

    async def publish(self, raw: bytes) -> None:
        cond = self._cond()
        async with cond:
            self.latest = raw
            self.received_at = time.monotonic()
            self.seq += 1
            cond.notify_all()

    async def next(self, after: int, timeout: float) -> tuple[int, bytes] | None:
        """The first reading newer than `after`, or None if none came in time."""
        cond = self._cond()
        try:
            async with cond:
                await asyncio.wait_for(
                    cond.wait_for(lambda: self.seq != after and self.latest is not None),
                    timeout,
                )
                return self.seq, self.latest
        except TimeoutError:
            return None


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _same_site(request: Request) -> bool:
    """True unless a browser says the request came from another website.

    Sec-Fetch-Site is set by the browser itself and cannot be forged by a page.
    "same-origin" is our own page's script; "none" is the user typing the
    address. Tools that are not browsers (curl, the tests) send no such header.
    """
    site = request.headers.get("sec-fetch-site")
    return site is None or site in ("same-origin", "none")


def install(app: FastAPI, hub: Hub) -> None:
    @app.post("/live/ingest")
    async def ingest(request: Request):
        sent = request.headers.get(KEY_HEADER, "")
        if not hmac.compare_digest(sent.encode(), hub.key.encode()):
            return PlainTextResponse("wrong live key", status_code=403)
        raw = await request.body()
        if len(raw) > MAX_MESSAGE_BYTES:
            return PlainTextResponse("message too large", status_code=413)
        try:
            message = json.loads(raw)
        except ValueError:
            return PlainTextResponse("not JSON", status_code=400)
        if not isinstance(message, dict):
            return PlainTextResponse("not a reading", status_code=400)
        hub.remember(message)
        # Re-written without line breaks: the stream sends one message per line.
        await hub.publish(json.dumps(message, separators=(",", ":")).encode("utf-8"))
        return JSONResponse({"viewers": hub.viewers})

    @app.get("/live/stream")
    async def stream(request: Request):
        if not _same_site(request):
            return PlainTextResponse("cross-site request refused", status_code=403)

        async def events():
            hub.viewers += 1
            try:
                # If the connection drops, try again in a second.
                yield b"retry: 1000\n\n"
                after = -1
                if not hub.fresh:
                    # Do not replay a stale reading as if it were now.
                    after = hub.seq
                while True:
                    item = await hub.next(after, KEEPALIVE_S)
                    if item is None:
                        yield b": quiet\n\n"
                        continue
                    after, raw = item
                    yield b"data: " + raw + b"\n\n"
            finally:
                hub.viewers -= 1

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

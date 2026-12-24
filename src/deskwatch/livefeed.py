"""The live feed: what the tracker sees, many times a second, for the Live page.

Two jobs:

  * LiveFeed turns each frame's people into a Moment (via signals.py and
    attention.py) and into one small JSON message.
  * Publisher hands those messages to the dashboard process over a loopback
    HTTP connection, on its own thread, so a slow or absent dashboard can never
    hold up a frame.

What travels is numbers: keypoints, angles, labels. **No picture ever goes into
a message.** The Live page draws a figure from the keypoints. From the face
model only eight numbers travel (three head angles, two eye angles, how closed
each eye is, how open the mouth is) -- never the face's own points.
Nothing here is written to disk. The runs that Attention closes ("looked left,
16:42:07 to 16:42:10") are handed to the tracker, which stores them.
"""

from __future__ import annotations

import http.client
import json
import logging
import math
import threading
import time
from collections.abc import Sequence

from .activities import ACTIVITY_LABELS, DetectedObject, Person, objects_in_hand
from .attention import ACTION_LABELS, GAZE_LABELS, Attention, Moment, Run
from .face import FaceReading
from .hands import SeenHand
from .posture import L_SHOULDER, L_WRIST, NOSE, R_SHOULDER, R_WRIST, PostureResult
from .signals import HAND_AT_FACE, KeypointSmoother, read_body

log = logging.getLogger(__name__)

#: The header the tracker proves itself to the dashboard with.
KEY_HEADER = "X-DeskWatch-Live-Key"

#: Objects found by the once-a-second look are trusted for this long.
OBJECTS_FRESH_S = 1.6
#: Hands are looked for less often than the body; a sighting is shown this long.
HANDS_FRESH_S = 0.5
#: Blinks last about a tenth of a second. Looking less often than this many
#: times a second misses too many of them to count.
BLINK_COUNT_MIN_FPS = 15.0
#: A box has to overlap the person we were following by this much to be them.
FOLLOW_OVERLAP = 0.2

#: The names the Live page and the stored runs use for objects.
OBJECT_NAMES = {"cell_phone": "phone", "dining_table": "table"}


def _overlap(a: Person, b: Person) -> float:
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = ix * iy
    union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
    return inter / union if union > 0 else 0.0


def _ms(t: float | None) -> int | None:
    return None if t is None else int(t * 1000)


def _bound(t: float | None) -> int | None:
    """One end of a span for a message: None when it has no end that side."""
    return None if t is None or math.isinf(t) else _ms(t)


def _r(v: float | None, places: int = 1) -> float | None:
    return None if v is None else round(v, places)


class LiveFeed:
    def __init__(self) -> None:
        self.attention = Attention()
        self._smooth = KeypointSmoother()
        self._following: Person | None = None
        self._objects: Sequence[DetectedObject] = ()
        self._objects_at = float("-inf")
        self._hands: tuple[SeenHand, ...] = ()
        self._hands_at = float("-inf")
        self._seq = 0
        self._fps = 0.0
        self._last_frame_at: float | None = None
        self._ms = 0.0
        #: Runs closed since the tracker last collected them (for the database).
        self._to_store: list[Run] = []
        #: The same runs, for the next message (for the page's event list).
        self._to_send: list[Run] = []

    # -- what the tracker calls ---------------------------------------------

    def saw_objects(self, t: float, objects: Sequence[DetectedObject]) -> None:
        self._objects, self._objects_at = tuple(objects), t

    def saw_hands(self, t: float, hands: Sequence[SeenHand]) -> None:
        self._hands, self._hands_at = tuple(hands), t

    def choose(self, people: Sequence[Person]) -> int | None:
        """Which of `people` the next frame() will follow. The tracker asks
        first, so it can read that person's face and hands."""
        return self._pick(people)

    def frame(
        self,
        t: float,
        people: Sequence[Person],
        postures: Sequence[PostureResult],
        aspect: float,
        *,
        took_ms: float = 0.0,
        face: FaceReading | None = None,
    ) -> tuple[Moment, dict]:
        """One frame's people in; the moment and the message to publish out.
        `face` is the face model's reading of the person choose() named."""
        if self._last_frame_at is not None and t > self._last_frame_at:
            inst = 1.0 / (t - self._last_frame_at)
            self._fps = inst if self._fps == 0 else 0.8 * self._fps + 0.2 * inst
        self._last_frame_at = t
        self._ms = took_ms if self._ms == 0 else 0.8 * self._ms + 0.2 * took_ms

        index = self._pick(people)
        if index is None:
            self._following = None
            self._smooth.reset()
            moment = self.attention.update(t, None)
            return moment, self._message(t, moment, None, None, people, aspect)

        person = people[index]
        self._following = person
        posture = postures[index] if index < len(postures) else None
        kps = self._smooth(person.keypoints, t)
        body = read_body(kps, aspect)

        fresh = t - self._objects_at <= OBJECTS_FRESH_S
        objects = self._objects if fresh else ()
        smoothed = Person(person.x1, person.y1, person.x2, person.y2, person.confidence, kps)
        held = {OBJECT_NAMES.get(o.name, o.name) for o in objects_in_hand(smoothed, objects)}
        at_face = self._at_face(kps, body.shoulder_width, objects, aspect)
        hands = self._hands if 0 <= t - self._hands_at <= HANDS_FRESH_S else ()

        moment = self.attention.update(
            t,
            body,
            posture=posture.posture.value if posture else None,
            held=tuple(held),
            at_face=tuple(at_face),
            points=self._movement_points(kps, body.shoulder_width, aspect),
            face=face,
            gestures=tuple(h.gesture for h in hands if h.gesture),
        )
        return moment, self._message(
            t, moment, smoothed, posture, people, aspect, body, face, hands
        )
    def stop(self, t: float) -> None:
        """Watching stopped: pause, camera gone, shutdown."""
        self.attention.stop(t)
        self._following = None
        self._smooth.reset()
        self._hands, self._hands_at = (), float("-inf")
        self._last_frame_at = None
        self._fps = 0.0
    def recentre(self) -> None:
        self.attention.recentre()

    def forget(self, start: float, end: float, t: float) -> None:
        self.attention.forget(start, end, t)
        self._to_store = [r for r in self._to_store if r.end <= start or r.start >= end]
        self._to_send = [r for r in self._to_send if r.end <= start or r.start >= end]

    def drain(self) -> list[Run]:
        """Finished runs, for the database. Each is returned once."""
        self._collect()
        done, self._to_store = self._to_store, []
        return done

    def status_message(self, t: float, camera: str, paused: bool) -> dict:
        """A message for when there is no frame: paused, or no camera."""
        self._collect()
        self._seq += 1
        return {
            "v": 1,
            "t": _ms(t),
            "seq": self._seq,
            "cam": camera,
            "paused": paused,
            "watching": False,
            "events": self._take_events(),
        }

    # -- internals ------------------------------------------------------------

    def _collect(self) -> None:
        runs = self.attention.drain()
        if runs:
            self._to_store.extend(runs)
            self._to_send.extend(runs)

    def _take_events(self) -> list[dict]:
        events = [
            {
                "track": r.track,
                "kind": r.kind,
                "start": _ms(r.start),
                "end": _ms(r.end),
            }
            for r in self._to_send
        ]
        self._to_send = []
        return events

    def _pick(self, people: Sequence[Person]) -> int | None:
        """Keep following the same person; start with whoever is biggest."""
        if not people:
            return None
        if self._following is not None:
            best = max(range(len(people)), key=lambda i: _overlap(people[i], self._following))
            if _overlap(people[best], self._following) >= FOLLOW_OVERLAP:
                return best
        return max(
            range(len(people)),
            key=lambda i: (people[i].x2 - people[i].x1) * (people[i].y2 - people[i].y1),
        )

    @staticmethod
    def _at_face(kps, width, objects, aspect) -> set[str]:
        """Names of objects close to the nose: a cup being drunk from."""
        if not width or NOSE >= len(kps) or kps[NOSE].score < 0.3:
            return set()
        nx, ny = kps[NOSE].x * aspect, kps[NOSE].y
        near = set()
        for o in objects:
            ox, oy = o.center
            if math.hypot(ox * aspect - nx, oy - ny) <= HAND_AT_FACE * width:
                near.add(OBJECT_NAMES.get(o.name, o.name))
        return near

    @staticmethod
    def _movement_points(kps, width, aspect) -> list[tuple[float, float]]:
        """A few sturdy points, in shoulder widths, to measure movement on."""
        if not width:
            return []
        points = []
        for i in (NOSE, L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST):
            if i < len(kps) and kps[i].score >= 0.3:
                points.append((kps[i].x * aspect / width, kps[i].y / width))
            else:
                # Keep the list the same length frame to frame, or one hidden
                # wrist would read as everything having moved.
                points.append((0.0, 0.0))
        return points

    def _message(
        self,
        t: float,
        moment: Moment,
        person: Person | None,
        posture: PostureResult | None,
        people: Sequence[Person],
        aspect: float,
        body=None,
        face: FaceReading | None = None,
        hands: Sequence[SeenHand] = (),
    ) -> dict:
        self._collect()
        self._seq += 1
        fresh = t - self._objects_at <= OBJECTS_FRESH_S
        msg: dict = {
            "v": 1,
            "t": _ms(t),
            "seq": self._seq,
            "cam": "ok",
            "paused": False,
            "watching": True,
            "fps": round(self._fps, 1),
            "ms": round(self._ms),
            "aspect": round(aspect, 4),
            "people": len(people),
            "gaze": moment.gaze.value,
            "gaze_label": GAZE_LABELS[moment.gaze.value],
            "gaze_since": _ms(moment.gaze_since),
            "actions": list(moment.actions),
            "action_labels": [ACTION_LABELS[a] for a in moment.actions],
            "action_since": [_ms(v) for v in moment.action_since],
            "calibrated": moment.calibrated,
            "focus_since": _ms(moment.focus_since),
            "move": round(moment.movement, 3),
            "yaw": _r(moment.yaw),
            "pitch": _r(moment.pitch),
            # True when the direction above was measured on the eyes too.
            "eyes": moment.eyes,
            "blinks": (
                moment.blinks
                if moment.blinks is not None and self._fps >= BLINK_COUNT_MIN_FPS
                else None
            ),
            "objects": [
                {
                    "n": OBJECT_NAMES.get(o.name, o.name),
                    "b": [round(v, 4) for v in (o.x1, o.y1, o.x2, o.y2)],
                    "c": round(o.confidence, 2),
                }
                for o in (self._objects if fresh else ())
            ],
            "events": self._take_events(),
        }
        if person is not None:
            msg["kp"] = [[round(k.x, 4), round(k.y, 4), round(k.score, 2)] for k in person.keypoints]
            msg["box"] = [round(v, 4) for v in (person.x1, person.y1, person.x2, person.y2)]
            msg["posture"] = posture.posture.value if posture else None
            if body is not None and body.head is not None:
                msg["head"] = {
                    "yaw": _r(body.head.yaw),
                    "pitch": _r(body.head.pitch),
                    "roll": _r(body.head.roll),
                    "view": body.head.view,
                }
            msg["hands"] = (
                [{"s": h.side, "face": h.at_face, "up": h.raised} for h in body.hands]
                if body is not None
                else []
            )
            if face is not None:
                # Eight numbers. The face's own points stay in face.py.
                msg["face"] = {
                    "yaw": _r(face.yaw),
                    "pitch": _r(face.pitch),
                    "roll": _r(face.roll),
                    "ex": _r(face.eye_yaw),
                    "ey": _r(face.eye_pitch),
                    "bl": _r(face.blink_left, 2),
                    "br": _r(face.blink_right, 2),
                    "mouth": _r(face.mouth_open, 2),
                }
            msg["hand_points"] = [
                {"s": h.side, "g": h.gesture, "p": [list(pt) for pt in h.points]}
                for h in hands
            ]
            msg["others"] = [
                [round(v, 4) for v in (p.x1, p.y1, p.x2, p.y2)]
                for p in people
                if p is not self._following
            ]
        return msg


def describe_activity(state, since: float | None, reading) -> dict | None:
    """The once-a-second verdict, for the message: what is being recorded."""
    if state is None:
        return None
    return {
        "state": state.value,
        "label": ACTIVITY_LABELS.get(state.value, state.value),
        "since": _ms(since),
        "reason": getattr(reading, "reason", None),
        "sure": _r(getattr(reading, "confidence", None), 2),
        "zones": list(getattr(reading, "zones", ()) or ()),
    }


class Publisher:
    """Sends the newest message to the dashboard. Never blocks the tracker.

    One slot, newest wins: if the dashboard is slow, frames are skipped, not
    queued. Events (finished runs) are different -- the page builds its history
    from them -- so they are carried over into the next message until one has
    been delivered.
    """

    #: Seconds to wait for the dashboard before giving up on one message.
    TIMEOUT_S = 1.0
    #: After a failure, do not try again for this long.
    RETRY_S = 1.0

    def __init__(self, host: str, port: int, key: str, path: str = "/live/ingest") -> None:
        self.host, self.port, self.key, self.path = host, port, key, path
        self._slot: dict | None = None
        self._carry: list[dict] = []
        self._forgets: list[list[int | None]] = []
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._conn: http.client.HTTPConnection | None = None
        #: How many Live pages are open, as of the dashboard's last answer.
        self.viewers = 0
        self.delivered = 0

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="live-publisher", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._close()

    def offer(self, message: dict) -> None:
        with self._lock:
            if self._slot is not None:
                # The message being replaced never left: keep its events.
                self._carry.extend(self._slot.get("events", ()))
            self._slot = message
        self._wake.set()

    def forget(
        self, start: float | None = None, end: float | None = None, at: float | None = None
    ) -> None:
        """The user deleted a span of history (no span: all of it).

        Anything not yet sent is dropped, and the dashboard is told -- with
        every message until one arrives -- so an open Live page stops showing
        what was deleted. `at` is when the deletion happened: it never reaches
        forward past that moment.
        """
        notice = [_bound(start), _bound(end), _ms(at if at is not None else time.time())]
        with self._lock:
            self._carry = []
            self._forgets.append(notice)
            del self._forgets[:-20]
            if self._slot is not None:
                self._slot["events"] = []

    # -- thread ---------------------------------------------------------------

    def _close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait()
            self._wake.clear()
            if self._stop.is_set():
                return
            with self._lock:
                message, self._slot = self._slot, None
                if message is None:
                    continue
                if self._carry:
                    message["events"] = self._carry + list(message.get("events", ()))
                    self._carry = []
                told = len(self._forgets)
                if told:
                    message["forget"] = list(self._forgets)
            if self._send(message):
                with self._lock:
                    del self._forgets[:told]
            else:
                with self._lock:
                    # Not delivered: the events wait for the next message.
                    self._carry = list(message.get("events", ())) + self._carry
                    del self._carry[:-500]
                self.viewers = 0
                if self._stop.wait(self.RETRY_S):
                    return

    def _send(self, message: dict) -> bool:
        body = json.dumps(message, separators=(",", ":")).encode("utf-8")
        try:
            if self._conn is None:
                self._conn = http.client.HTTPConnection(
                    self.host, self.port, timeout=self.TIMEOUT_S
                )
            self._conn.request(
                "POST",
                self.path,
                body=body,
                headers={"Content-Type": "application/json", KEY_HEADER: self.key},
            )
            response = self._conn.getresponse()
            answer = response.read()
            if response.status != 200:
                log.debug("live feed refused: HTTP %s", response.status)
                self._close()
                return False
            self.viewers = int(json.loads(answer).get("viewers", 0))
            self.delivered += 1
            return True
        except (OSError, http.client.HTTPException, ValueError):
            # The dashboard is not up (yet), or went away. Not worth a log line
            # ten times a second; the tracker carries on regardless.
            self._close()
            return False


class NullPublisher:
    """For a tracker with no dashboard to talk to (tests, `deskwatch tracker`)."""

    viewers = 0
    delivered = 0

    def start(self) -> None: ...
    def stop(self) -> None: ...
    def offer(self, message: dict) -> None: ...
    def forget(self, start=None, end=None, at=None) -> None: ...


def now_ms() -> int:
    return int(time.time() * 1000)

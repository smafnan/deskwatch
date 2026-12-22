# DeskWatch

**A local, privacy-first activity tracker that watches your room through a webcam and tells
you where your day actually went.**

It works out what you're doing — at your desk, sleeping, praying, cooking, on your phone,
watching TV — and shows you a timeline of your day, split into productive, neutral, and
wasted. You decide which is which.

It runs entirely on your machine. It **never writes a frame, an image, or a video to
disk**, and it makes **no network calls at runtime**.

```
┌─ Now ──────────────────────────────────────────────────────────┐
│  ● At desk            since 09:14 · 2 h 31 m       [ Pause ]    │
│  Why: seated in the desk zone · 90% sure · posture: sitting     │
│       · zone: Desk · sees: laptop, keyboard                     │
└────────────────────────────────────────────────────────────────┘

  Productive  1 h 15 m  ▓▓▓▓
  Neutral    15 h 59 m  ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓
  Wasted      4 h 15 m  ▓▓▓▓▓▓▓▓▓▓
  Unknown        30 m   (paused, dark, or unsure — never counted either way)
```

**What makes it different:** it refuses to lie to you. It tells you *why* it made every
call, admits when it isn't sure, and never fills a gap with a guess.

---

## The one thing you must understand

**The camera can see your body. It cannot see your screen.**

"Sitting at your desk writing code" and "sitting at your desk watching YouTube" are
*pixel-identical*. No camera and no AI model can tell them apart, because the information
simply isn't in the picture.

So DeskWatch does not pretend. **Desk time counts as `neutral` by default**, not
productive. If you want it counted as productive, you say so in Settings — that's your
call to make, not the camera's.

Everything else, it genuinely can see. Here's the honest accuracy picture:

| Activity | How it knows | How much to trust it |
|---|---|---|
| **Away** | nobody in frame | **Very high** |
| **Sleeping** | lying in the bed zone, still for 5+ min | **Very high** — *with the lights on*. In a dark room a normal webcam sees nothing, so overnight sleep records as `Unobserved`, not `Sleeping` — honestly, but perhaps not what you expected |
| **At desk** | sitting in the desk zone | **Very high** |
| **Praying** | kneeling/standing on the prayer-mat zone | **High** |
| **Cooking** | standing in the kitchen zone | **High** — really means "you're in the kitchen" |
| **In bed (awake)** | lying in bed, still moving | **High** |
| **Exercising** | standing + lots of motion | Medium |
| **Watching TV** | settled on the couch | Medium — it's really "you're on the couch" |
| **Eating** | bowl/cup/spoon near you | **Low–medium** — the model often misses food |
| **On phone** | phone detected near your wrist | **Low at first** — see below |

**Phone detection is the weakest one.** The model that spots phones was trained on
close-up photos; a phone in your hand three metres from a webcam is small and often
missed. Expect it to be wrong sometimes at first. Every time you correct it, that's
recorded — the CSV export shows what the camera guessed versus what you said, so you can
see for yourself how good it actually is on *your* camera, in *your* room.

**Nothing is ever guessed.** If DeskWatch isn't confident, it says `Unknown` and puts that
time in its own bucket, where it counts neither for you nor against you. The same goes for
time when it was paused, the room was dark, or the tracker was off.

**And every single call it makes explains itself.** The dashboard always shows *why*:
> **Why:** lying still in bed for 7 min · 90% sure · posture: lying · zone: Bed

---

## Install

Runs on **macOS**, **Linux**, and **Windows**; macOS is where it gets the most
real-world use.

**One command** (does everything below — installs `uv`, syncs, downloads the
models, verifies):

```bash
git clone <this repo> && cd deskwatch
./install.sh                      # macOS / Linux
# Windows:  powershell -ExecutionPolicy Bypass -File install.ps1
```

Add `--calibrate --autostart` (Windows: `-Calibrate -Autostart`) and it also opens
calibration for you to draw your zones, then sets DeskWatch to start at login and
starts it straight away. With both flags there is nothing left to do by hand.

<details><summary>Or the manual steps</summary>

Needs **Python 3.12** and [**uv**](https://docs.astral.sh/uv/).

```bash
brew install uv                  # macOS; see docs.astral.sh/uv for Linux/Windows
uv sync                          # NETWORK — downloads packages (~1-2 GB, incl. torch). Once.
uv run deskwatch setup           # NETWORK — downloads the two AI models (~12 MB),
                                 #   pinned to a fixed release and verified by SHA256.
                                 #   This is the LAST step that touches the internet.
```
</details>

Then, once (skip whatever the installer flags already did):

```bash
uv run deskwatch calibrate        # No network. Pick a camera, draw your zones.
uv run deskwatch start --open     # No network. Runs the tracker + dashboard, opens it.
uv run deskwatch doctor           # Check the install any time something seems off.
```

Then open **http://127.0.0.1:8752**.

`doctor` really opens the camera and waits for a frame (use `--no-camera` to skip
that), so "camera: opens" means it does. While DeskWatch is running it asks the
tracker instead of fighting it for the device.

**Camera permission**, the first time:

- **macOS**: a prompt appears; if not, grant it in **System Settings → Privacy &
  Security → Camera** for your terminal.
- **Windows**: **Settings → Privacy & security → Camera**, allow desktop apps.
- **Linux**: make sure your user can read `/dev/video0` (usually the `video` group).
  On Wayland the global hotkey may not work — the dashboard's Pause button always does.

---

## Zones are the whole game

```bash
uv run deskwatch calibrate
```

You'll see a snapshot of your room in the browser. Click points around an area, name it,
say what it is, and add it. Draw as many as you like.

Calibration needs the camera to itself. If DeskWatch is already running, stop it first
and start it again afterwards:

```bash
uv run deskwatch stop && uv run deskwatch calibrate && uv run deskwatch start
```

**Zones are what make activity detection honest.** "Lying down **in the bed zone**" is a
fact. "Asleep" with no bed zone would be a guess — so DeskWatch won't make it.

| Draw this | And DeskWatch can detect |
|---|---|
| **Desk** | at desk |
| **Bed** | sleeping, in bed awake, on phone in bed |
| **Prayer mat** | praying |
| **Kitchen** | cooking |
| **Couch** (+ **TV**) | watching TV |
| **Dining table** | eating |
| **Exercise area** | exercising |

**Without zones, it can only detect away, moving about, and on phone.** That's it. Draw
your zones.

Point the camera so it can see as much of the room as possible — ideally from a high
corner looking down, so it sees your body and not just your head. (A laptop webcam only
sees your head and shoulders; DeskWatch handles that, but it can't see your bed from there.)

---

## Using it

```bash
uv run deskwatch start       # tracker + dashboard
uv run deskwatch status      # is it running, what does it see, how is today going
uv run deskwatch stop        # stop it cleanly, from any terminal
uv run deskwatch pause       # release the camera (for a video call)
uv run deskwatch resume
uv run deskwatch spike       # print what the camera sees, once a second — great for debugging
uv run deskwatch demo-data   # seed a fake day so you can see the dashboard immediately
```

`status` exits 0 when DeskWatch is tracking and 3 when it is not, so it works in scripts.
`stop` asks rather than kills: the segment in progress is written before anything exits,
and it works the same whether DeskWatch was started in a terminal or at login.

To keep everything somewhere other than the default data directory, put `--data-dir`
*before* the command (`uv run deskwatch --data-dir D:\dw start`), or set
`DESKWATCH_DATA_DIR`.

**Ctrl+Alt+P** pauses and resumes from anywhere (needs Accessibility permission; if it's
not granted, the dashboard button does the same job). If you would rather DeskWatch did
not hook the keyboard at all, set `"hotkey_enabled": false` in `config.json` in the data
directory.

**A pause is yours.** If the tracker crashes and is restarted while you have it paused, it
comes back paused — it never switches the camera back on behind your back. (Stopping and
starting DeskWatch yourself, or starting the computer the next day, begins unpaused.)

**Covering the lens** is the other pause. DeskWatch sees the covered lens and records
`Paused` — never `Away`. Uncover it and it resumes in about three seconds.

### Correcting it

Every segment has a **"Not right?"** button. One click, pick the real activity, done. Your
answer always wins, and it's final.

The Today page opens with a **"Check these"** list at the top: the segments it was least
sure about, and the activities it's known to be shaky at. That's your 30-second daily
review. Everything else, leave alone.

### Deciding what "wasted" means

**Settings → What counts as what.** Every activity maps to *productive*, *neutral*, or
*wasted*, and it's yours to set. Defaults worth knowing:

- **At desk → neutral.** The camera can't tell working from browsing. Set it to productive
  only if you mean it.
- **Sleeping → neutral.** Sleep is not wasted time.
- **On phone / Watching TV → wasted.** Change it if you disagree.

The mapping is applied *when the page is drawn*, so changing one **recolours your whole
history instantly**. Decide gaming is fine now? One click, and every past day updates.

### Start at login

```bash
# macOS (launchd agent, restarts on failure)
./scripts/install_agent.sh
./scripts/uninstall_agent.sh

# Linux (systemd user service)
./scripts/install_agent_linux.sh
./scripts/uninstall_agent_linux.sh

# Windows (Scheduled Task, run from PowerShell)
powershell -ExecutionPolicy Bypass -File scripts\install_agent.ps1
powershell -ExecutionPolicy Bypass -File scripts\uninstall_agent.ps1
```

None of them resolves or installs anything when it launches (`uv run --no-sync` on macOS
and Linux, the project's own `pythonw` on Windows), so starting at login never touches
the network. On Windows it runs without a console window; `uv run deskwatch status` tells
you what it is doing.

`uv run deskwatch stop` stops it until the next login on all three — the agent restarts
DeskWatch if it crashes, not if you stopped it on purpose.

---

## Privacy

- **No frames, video, or images are ever written to disk.** Not in logs, not in error
  handlers, not as debug output. There is no `cv2.imwrite` and no `cv2.VideoWriter`
  anywhere in the codebase, and `tests/test_no_image_writes.py` **parses the syntax tree of
  every source file on every test run** to keep it that way.
- Frames are processed in memory and thrown away. All that's ever saved: timestamped
  activity segments, your corrections, your settings, and text logs.
- **Zero network calls at runtime.** Verified: the tracker process holds **no TCP sockets at
  all**. The dashboard listens on `127.0.0.1` only. htmx is bundled in the repo, not loaded
  from a CDN. Ultralytics telemetry is switched off in code, and models load from an
  absolute local file path (loading by *name* is what makes Ultralytics phone home).
- The **only** step that uses the network is `deskwatch setup` — and the model weights it
  fetches are pinned to a fixed release and verified against SHA256 hashes committed in
  this repo, because `.pt` files are pickles and loading a pickle executes code.
- **The dashboard defends itself from your browser.** Binding to localhost does not stop a
  hostile web page from firing cross-origin form POSTs at `127.0.0.1:8752` (or reading it
  via DNS rebinding). Every request is checked: foreign `Host` headers are refused, and
  mutating requests with a cross-origin `Origin`/`Referer` are rejected — so no page you
  visit can pause your tracker, falsify a segment, or delete your history.

The database is plain SQLite. That's fine for what it holds — no images, no content, just
"you were at your desk from 09:00 to 11:30". If you want it encrypted later, swap
SQLCipher in behind `db.connect()`; nothing else changes.

**If other people share this room, tell them.** DeskWatch has no face recognition and no
per-person tracking — it just sees "a person" — but it is still a camera, and they deserve
to know.

---

## How it works

Once a second, every second:

1. Grab the newest frame (buffer size 1, grab/retrieve — so the sample is fresh, not stale).
2. **Pose model** finds people and their 17 body keypoints.
3. **Object model** looks for a phone, laptop, keyboard, cup, bowl, book, TV.
4. **Posture** is computed from keypoint geometry — standing / sitting / lying / kneeling.
   Pure maths, no model. (Lying = your torso is more horizontal than vertical. Kneeling =
   your shins are folded, so your ankles sit at knee height instead of below them — which
   is exactly what makes prayer posture detectable.)
5. **Zones**: which of your polygons is the person standing in?
6. **The rules** fuse it: `bed zone + lying + still 5 min → sleeping`. Every rule is one
   readable line, which is why the system can always tell you why.
   Falling asleep takes five *unbroken* still minutes. Staying asleep is judged more
   kindly, because sleeping people move: rolling over does not end the night. Only
   movement that looks like being awake does — more than 15 seconds of it in one go, or
   four separate movements within five minutes.
7. **The state machine** turns noisy per-second guesses into clean segments.

### The state machine

`fsm.py` is **a pure function** — no I/O, no globals, it never even reads the clock. The
same stream of observations always produces exactly the same segments, which is why it can
be tested exhaustively without a camera.

- A new activity commits only after winning **≥70% of the last 10 seconds**. That kills
  flicker.
- **Away** additionally needs a **full minute** of an empty room — walking out of shot for
  20 seconds isn't leaving.
- Commits are **backdated** to when you actually moved, not to when the machine made up its
  mind. Segments are contiguous: no gaps, no overlaps.
- **Segments under 30 s are absorbed** into their neighbours, so a 20-second trip to the
  kitchen doesn't chop your morning into three pieces. Pauses and blackouts are exempt — a
  5-second pause is deliberate, not noise.

### Things it deliberately refuses to do

- **A dark room is not "asleep".** It's `Unobserved`. Inferring sleep from darkness would
  be inventing data out of the absence of it.
- **A dead camera is not "away".** If the camera fails, the state machine is fed *nothing*
  and heartbeats stop, so the gap renders as **"tracker off"**. "The camera broke" is not
  "I left the room", and the report shouldn't claim otherwise.
- **A covered lens is not "away".** It's `Paused`.

---

## Reliability

- Three processes: `tracker`, `web`, and a `supervisor` that restarts either if it dies
  (backoff 5 s → 60 s). SQLite (WAL mode) is the only channel between them.
- **A crash never corrupts data.** Every write is a short transaction, and the open segment's
  start is saved every single tick. On restart, the orphaned segment is closed at the last
  heartbeat and the gap shows as "tracker off".
- Camera unplugged? It reopens with exponential backoff and doesn't crash.
- Times are stored as UTC and converted to local only when drawn. A day is a *local*
  calendar day; midnight-crossing segments are split; a DST day really is 23 or 25 hours
  long in the totals.
- A single-instance lock stops two trackers fighting over the camera. It is a real
  operating-system file lock, released by the kernel when the process dies — so a crash or
  a power cut can never leave DeskWatch believing it is "already running", which is what a
  pid file does as soon as the OS reuses the number.
- If the supervisor itself is killed, the next `start` finds the tracker and dashboard it
  left behind and stops them first, and `stop` always leaves nothing running.

### CPU

About **20–25% of one core** (~3% of an 8-core Mac). Roughly half of that is just the cost
of *having a webcam open* on macOS — it doesn't drop with lower resolution or a slower read
rate, and it's the same whether or not we do any AI at all. The rest is the two models,
which take ~120 ms per second.

## Tests

```bash
uv run pytest
```

**267 tests, none of which need a camera or the YOLO models.** They cover the state
machine (flicker, backdating, minimum segments, both pause kinds, deterministic replay),
posture geometry (including the head-and-shoulders webcam case, which was found by running
against a real camera and finding it broke), the activity rules (every one of them,
including that a phone *on the desk* is not a phone *in your hand*), stillness measured on
the sleeper's own pixels (so a flickering TV across the room cannot mask sleep, and a
sleeper who rolls over is still asleep), rollups (DST days, midnight, tracker-off gaps,
recolour-on-remap), crash recovery, the hotkey firing from a foreign thread, the entire
web dashboard over HTTP (every route, the cross-origin request guard, deletion clipping
midnight-crossing segments), the process lifecycle with real processes (the lock surviving
a hard kill, `start` and `stop` across processes, a child that will not stop), and the
privacy guarantee. CI runs the suite on macOS, Linux, and Windows.

---

## Not built, on purpose

No face recognition or per-person tracking. No screen or app tracking. No audio, ever. No
alerts or nudges. No cloud, no accounts, no mobile app. No emotion or attention detection.
No "focus score".

**If you want to know whether desk time was work or browsing**, a camera fundamentally
cannot tell you. The honest options are: label it yourself, or add a local screen tracker
like [ActivityWatch](https://activitywatch.net/) — which sees the app and the tab, and is
also free and local. DeskWatch is designed to sit alongside it: the camera knows you're at
the desk, ActivityWatch knows what's on the screen.

---

## If you run this yourself

**Tell anyone who shares the room.** DeskWatch has no face recognition and no per-person
tracking — it only ever sees "a person" — but it is still a camera in a private space, and
the people around you didn't consent to it. Point it at your own space, and use the pause
(`Ctrl+Alt+P`, or just cover the lens) when others are around.

Check your local law before pointing a camera at shared areas. DeskWatch captures **no
audio, ever** — which is also the thing most likely to cause you legal trouble.

## License

**AGPL-3.0** — see [LICENSE](LICENSE).

This isn't a stylistic choice: DeskWatch uses [Ultralytics](https://github.com/ultralytics/ultralytics)
YOLO for pose and object detection, which is AGPL-3.0, and that license reaches work built
on top of it. If you want to build something closed-source from this, you'd need to replace
the detector — [MediaPipe](https://ai.google.dev/edge/mediapipe) (Apache-2.0) is the usual
escape hatch.

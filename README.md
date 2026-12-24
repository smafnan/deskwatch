# DeskWatch

**A local, privacy-first activity tracker that watches your room through a webcam and tells
you where your day actually went.**

It works out what you're doing — at your desk, sleeping, praying, cooking, on your phone,
watching TV — and shows you a timeline of your day, split into productive, neutral, and
wasted. You decide which is which.

While you sit in front of it, the **Live** page follows you up to thirty times a second:
a figure drawn from your body points, with a face that blinks when you blink, looks where
you look and opens its mouth when you do; your hands, finger by finger; a phone in your
hand, a hand at your face, a thumbs up — and it writes down every look away and every
phone pick-up to the second, so you can see how long you really stayed on the screen.

It runs entirely on your machine. It **never writes a frame, an image, or a video to
disk**, and once set up it **sends nothing off your computer**.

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

Everything else, it genuinely can see. Here is how each call is made and what to expect
from it. **None of this has been measured on recorded footage yet**: the right-hand column
is what the rules should give, not a test result. Your own corrections are the real
measurement — the CSV export shows what the camera guessed next to what you said.

| Activity | How it knows | What to expect |
|---|---|---|
| **Away** | nobody in frame for a full minute | Dependable — but someone the camera cannot see (behind furniture, out of shot) is "away" to it |
| **Sleeping** | lying in the bed zone, still for 5+ min; lying still on the couch counts too | Dependable *with the lights on*. In a dark room a normal webcam sees nothing, so overnight sleep records as `Unobserved`, not `Sleeping` — honestly, but perhaps not what you expected |
| **At desk** | sitting, or standing still, in the desk zone | Dependable — and it only ever means "you are at the desk", never "you are working" |
| **Praying** | kneeling/standing on the prayer-mat zone | Good |
| **Cooking** | standing in the kitchen zone | Good — really means "you're in the kitchen" |
| **In bed (awake)** | lying in bed and still moving, or sitting on the bed | Good |
| **Exercising** | standing + lots of motion; or lying on the floor in the exercise zone | Medium |
| **Watching TV** | settled on the couch | Medium — it's really "you're on the couch". It is surer with a TV in view or a TV zone drawn; with neither it says so, and the segment lands in "Check these" |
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
uv run deskwatch setup           # NETWORK — downloads the four AI model files (~26 MB),
                                 #   each from a fixed address and verified by SHA256.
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
tracker instead of fighting it for the device. It also says which chip the models will
run on ("speed: OpenVINO on …").

The first start after `setup` takes ten to twenty-five seconds longer than later ones:
the two YOLO models are converted once, on your computer, into the form its chips run
fastest. Nothing is downloaded for that.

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
| **Desk** | at desk (sitting or standing) |
| **Bed** | sleeping, in bed awake (lying or sitting), on phone in bed |
| **Prayer mat** | praying |
| **Kitchen** | cooking |
| **Couch** (+ **TV**) | watching TV, asleep on the couch |
| **Dining table** | eating |
| **Exercise area** | exercising |

**Without zones**, sitting in front of the camera is taken as being at your desk (it
says so in its reason, and is less sure than a drawn desk zone would make it), and it can
still tell away, moving about and on phone. Everything else in the table needs its zone.
`calibrate` will not let you save an outline you forgot to add, and asks twice before
saving none at all.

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

The logs say that DeskWatch is running, not what you were doing: one line a minute with
the frame rate and the camera's state. Set `DESKWATCH_LOG_LEVEL=DEBUG` when something needs
looking into, and the tracker's log then names every activity it decides on. Deleting
history empties that log either way.

**Ctrl+Alt+P** pauses and resumes from anywhere (needs Accessibility permission; if it's
not granted, the dashboard button does the same job). If you would rather DeskWatch did
not hook the keyboard at all, set `"hotkey_enabled": false` in `config.json` in the data
directory.

**A pause is yours.** If the tracker crashes and is restarted while you have it paused, it
comes back paused — it never switches the camera back on behind your back. (Stopping and
starting DeskWatch yourself, or starting the computer the next day, begins unpaused.)

**Covering the lens** is the other pause. DeskWatch sees the covered lens and records
`Paused` — never `Away`. Uncover it and it resumes in about three seconds.

### The Live page

`uv run deskwatch start --open` opens it. It shows, as it happens:

- **What you are doing this instant**, in words: facing the screen, looking left, looking
  down, eyes closed, on your phone, having a drink, turned away, nobody in view — and for
  how long. Under it, whatever else is true: talking, yawning, a hand at your face, a
  thumbs up.
- **A figure drawn from your body points**, with a short trail behind every movement.
  Its face is drawn from eight numbers — how the head is turned, where the eyes point,
  how closed each eye is, how open the mouth is — so it blinks when you blink and glances
  where you glance. Its hands are drawn from 21 points each, and a sign you hold up is
  named beside the hand. A beam shows where you are looking when that is not the screen.
  It is a drawing, not video: the page is never sent a picture, only numbers.
- **Eyes and blinks**: whether your eyes are open, and how many times you blinked in the
  last minute. When the face cannot be read (too far, too turned, covered) the page says
  so, and the direction is taken from the head alone.
- **The aim square**: a dot for where you are looking — head and eyes together when the
  eyes can be read. Inside the dashed box counts as facing the screen; outside it a look
  counts as a look.
- **A moving chart** of the last one, two or ten minutes: looking left/right and up/down
  as two pen lines, and under them a band showing what each second counted as, with a
  notch cut into it every time your eyes closed.
- **Today so far**: time focused, the longest stretch without looking away for more than
  three seconds, how often you looked away, how often you picked up the phone.
- **Moments**: every one of those, newest first, timed to the second. `Download` gives
  the day as a spreadsheet file (`/moments.csv`).

"Facing the screen" is measured from the way you usually face. DeskWatch takes the
first second it sees you as a start, and moves to wherever you go on to face for clearly
longer — so sitting down while glancing at the door does not make the door your screen,
and a camera off to one side is allowed for. Early in a sitting that takes seconds; after
half an hour of work, a look away has to last many minutes before it is taken for a new
place to work. When you move your chair or the camera, press **I am facing my screen
now** and it is right at once.

Be clear about what this is. It is **which way your head and eyes point**: the head from
five points on your face (nose, eyes, ears), and, when the face is near and square enough
to the camera, the eyes from a face model. It knows "eyes to the left", not which window
or word they are on. And "focused" means *facing the screen*, nothing more — the camera
cannot tell work from a video. Talking cannot be told from chewing, and none of the eye,
mouth or hand readings has yet been checked against a person whose real behaviour was
written down (see *Not built, on purpose*).

### Reading the dashboard

- **How the day went** — one bar: productive, neutral, wasted.
- **Where the time went** — one row per activity, drawn across the day from midnight to
  midnight, with its total and what it counts as. A dashed line marks now.
- **Everything, in order** — the same day as a list with exact times. Nothing is left out:
  what is still in progress and the stretches the tracker was off are rows too.
- **History** — the last 7, 30 or 90 days, one row a day; each row opens that day.

**Colour means one thing only: what an activity counts as.** Teal is productive, blue is
neutral, red is wasted, and an empty outline is time that is not counted (paused, dark,
unknown, tracker off). Activities are told apart by their names, not by a colour each —
fourteen colours cannot be told apart, and the three that are used were picked so that
people with red-green colour blindness can tell them apart as well.

### Correcting it

Every segment has a **"Not right?"** button. One click, pick the real activity, done. Your
answer always wins, and it's final.

What you are doing right now is listed as *in progress*. It can be corrected once it has
ended and been saved, not before.

The Today page opens with a **"Check these"** list at the top: the segments it was least
sure about, and the activities it's known to be shaky at. That's your 30-second daily
review. Everything else, leave alone.

### Deciding what "wasted" means

**Settings → What counts as what.** Every activity maps to *productive*, *neutral*,
*wasted* or *not counted*, and it's yours to set — one list, one Save. Defaults worth
knowing:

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
  activity segments, your corrections, your settings, text logs, and **moments** — lines
  like "looked left, 16:42:07 to 16:42:10" or "phone in hand, 12 s". Moments are kept for
  90 days and then dropped.
- **The Live page is fed numbers, never pictures.** A reading is one to two kilobytes:
  body points, hand points, eight numbers about your face (three angles of the head, two
  of the eyes, how closed each eye is, how open the mouth is), a few words. The face
  model places 478 points on a face to work those eight numbers out; **those points are
  never stored and never sent anywhere**, not even to the Live page — they are dropped
  with the frame, and a test fails if a ninth number is ever added. The tracker hands
  each reading to the dashboard over a
  connection that never leaves this computer (`127.0.0.1`), and the dashboard keeps only
  the newest reading and ten minutes of head angles, in memory, gone when it stops. Only
  the tracker can feed it (a key kept in the data folder), and no other website's script
  can listen to it.
- **Nothing leaves the computer at runtime.** The one connection the tracker makes is that
  one, to its own dashboard on `127.0.0.1`. The dashboard listens on `127.0.0.1` only.
  htmx is bundled in the repo, not loaded from a CDN. Ultralytics telemetry is switched
  off in code, its start-up internet check is switched off (`YOLO_OFFLINE`), and models
  load from an absolute local file path (loading by *name* is what makes Ultralytics
  phone home). OpenVINO's usage-reporting package (`openvino-telemetry`) is deliberately
  left out of the install; OpenVINO runs without it.
- **Google's MediaPipe library is not used, though two of its models are.** The face and
  hand models are Google's and are normally run with that library. When it was tried here
  (version 1.5.0, on Windows) the process opened a connection to a Google address while
  the models ran; the library's program file contains a usage-logging client; and no
  setting was found that switches it off. What was sent was not examined. So the library
  is not installed, and the same model files are run with OpenVINO instead.
- **This was checked, not assumed.** With the final build the tracker — converting its
  models, then running every model on a still photograph — was watched from a separate
  process about twenty times a second for any connection to an address other than this
  computer. There were none.
- The **only** step that uses the network is `deskwatch setup` — and the four model
  files it fetches (two from Ultralytics' releases on GitHub, two from Google's model
  storage) come from fixed addresses and are verified against SHA256 hashes committed in
  this repo, because `.pt` files are pickles and loading a pickle executes code.
- **The dashboard defends itself from your browser.** Binding to localhost does not stop a
  hostile web page from firing cross-origin form POSTs at `127.0.0.1:8752` (or reading it
  via DNS rebinding). Every request is checked: foreign `Host` headers are refused, and
  mutating requests with a cross-origin `Origin`/`Referer` are rejected — so no page you
  visit can pause your tracker, falsify a segment, or delete your history.

**Delete means gone.** Deleting a day, or everything, in Settings also deletes that
time's moments, makes the running tracker drop what it is holding in memory for that time
(otherwise the activity in progress would be written back a moment later), tells an open
Live page to stop showing it, empties the tracker's log, and overwrites
the freed space in the database file rather than just marking it free. That normally
happens on the spot; if the database is busy at that instant, its side file is cleared at
the next routine clean-up instead. What it cannot reach: backups you have made, and
whatever your disk or file system keeps on its own (snapshots, an SSD's spare blocks).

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
2. **Pose model** finds people and their 17 body keypoints. If there is more than one
   person, it follows one: whoever is in one of your zones, and then the same person from
   one second to the next, rather than whoever looks biggest. (It still has no idea *who*
   anyone is.)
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
   If the camera stops seeing you once you are asleep (a blanket over your head is
   enough), the night carries on for as long as nothing moves where you were lying, up to
   30 minutes at a stretch. After that it stops claiming to know.
7. **The state machine** turns noisy per-second guesses into clean segments.

Between those once-a-second looks, while someone is in view, the tracker takes **fast
looks**: the pose model on a smaller picture, then the face model, and a few times a
second the hand model — up to thirty a second while a Live page is open (as fast as a
webcam delivers pictures), about eight a second otherwise, two a second in an empty room.

- **The models** are YOLO26 (pose and objects) and Google's face-landmark and
  hand-landmark models. All of them are run by **OpenVINO**. On a computer with an Intel
  AI chip (NPU) the YOLO models run there; otherwise on Intel graphics, otherwise on the
  processor; and if OpenVINO cannot be used at all, PyTorch runs YOLO as before and the
  face and hand models are simply not there. The AI chip is preferred over the graphics
  chip on purpose: the graphics chip was faster per look (2 ms against 5) but dozed off
  between looks and then took half a second to wake, which a live view cannot afford.
  `"accelerator"` in `config.json` chooses: `"auto"`, `"NPU"`, `"GPU"`, `"CPU"` or `"off"`.
- **Head direction** comes from the nose, eyes and ears: how far the nose sits from the
  middle of the eyes gives left/right, how far it sits below them gives up/down, both
  measured in eye-distances so that sitting nearer or further changes nothing. When one
  eye is hidden the head is in profile; when the face is gone but the shoulders are there
  it is turned away.
- **The eyes**, when the face is near enough and not turned more than about 38° away:
  the face model gives the head's angles from the whole face, where each iris sits
  between the corners of its eye, how closed each eye is and how open the mouth is. Head
  and eyes are added together, so a glance at the other screen with the head held still
  is seen. A face the model cannot really read — too far, too turned, half hidden — is
  left to the five points above; the model has to find the face a second time where its
  own points say it is before any of its numbers are used.
- **Blinks, closed eyes, talking, yawning** come from those numbers: both eyes shut for
  under a second is a blink, for over a second is eyes closed; a mouth that keeps
  opening and closing is talking (or chewing — the camera cannot tell); one held wide
  open for a second is a yawn.
- **Hands**: 21 points a hand, looked for beyond each wrist the pose model can see. Six
  signs are named from which fingers are straight and which are curled — thumbs up,
  thumbs down, open palm, pointing up, peace sign, rock sign — and only on a hand that
  is held up, so hands at rest on a desk are nothing.
- **Your usual direction** starts as the first second's, is followed slowly as you
  slump or shift, and is moved outright if your head points somewhere else for clearly
  longer (one and a half times as long, over the last half hour). So a camera off to one
  side does not read as "looking left" all day, and a wrong first second corrects itself.
- A look has to pass a limit (20° sideways, 16° up or down) and hold for a third of a
  second to count, and must come most of the way back to end. That stops a head resting
  on the edge of a limit from flickering between two names.
- The body points are smoothed so the figure does not shake, without making it lag
  behind a real movement.
- What is stored is **runs**: "looked left from 16:42:07 to 16:42:10" is one row, however
  many looks it took to see it.

The activity record above is unchanged by all this: it is still decided once a second,
by the same rules.

### The state machine

`fsm.py` is **a pure function** — no I/O, no globals, it never even reads the clock. The
same stream of observations always produces exactly the same segments, which is why it can
be tested exhaustively without a camera.

- A new activity commits only after winning **≥70% of the last 10 seconds**. That kills
  flicker.
- **Away** additionally needs a **full minute** of an empty room — walking out of shot for
  20 seconds isn't leaving. One stray one-second "person" in that minute (the model
  mistaking a coat on a chair) does not restart the count; two seconds in a row do.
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

Two of the numbers above are first guesses that have not been tuned on real footage: how
long an unseen sleeper still counts as asleep (30 minutes, `SLEEPER_HOLD_MAX_S`) and how
many stray sightings an empty room forgives (one, `AWAY_IGNORED_SIGHTING_TICKS`).

---

## Reliability

- Three processes: `tracker`, `web`, and a `supervisor` that restarts either if it dies
  (backoff 5 s → 60 s). SQLite (WAL mode) is the only channel between them.
- **A crash never corrupts data.** Every write is a short transaction, and the open segment's
  start is saved every single tick. On restart, the orphaned segment is closed at the last
  heartbeat and the gap shows as "tracker off".
- Camera unplugged? It reopens with exponential backoff and doesn't crash. An outage of
  more than two and a half minutes closes the segment that was open when it began, so the
  outage is never added to it.
- The once-a-second pace runs on a clock that cannot be set, so changing the computer's
  time does not stall the tracker. If the time is set back, the segment in progress is
  closed where it was and a new one starts.
- A Pause or Resume only ever reaches a tracker that is running. One clicked while
  DeskWatch is off is dropped, not saved up for the next start.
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

Measured on one Windows laptop (Intel Core Ultra 7 258V: 8 cores, Intel Arc graphics and
an Intel AI chip), December 2026, with the YOLO models on the AI chip and the face and
hand models on the processor:

| What is happening | Looks a second | Tracker's processor use | Memory |
| --- | --- | --- | --- |
| Empty room | 2 | 4% of one core (0.5% of the processor) | 300 MB |
| Someone in view, no Live page open | 7 | 22% of one core (3%) | 300 MB |
| Someone in view, Live page open | 29 | 66–74% of one core (8–9%) | 300 MB |

One fast look takes about 10 ms from picture to reading: 5 for the pose model, 4 for the
face, the rest for everything else. The once-a-second full look takes about 20 ms. With a
Live page open, a reading reached the page a median of 12 ms after its picture was handed
over by the (stand-in) camera, 14 ms for 95% of them, and readings arrived a median of
34 ms apart.

All three rows are the real tracker loop and the real models with a still photograph
standing in for the webcam, delivered thirty times a second the way a webcam delivers
frames. A real webcam adds its own cost on top (reading and shrinking each picture), and
its own delay before a picture exists at all; neither is in these figures. The one run
with this laptop's real webcam (1920x1080, at night, when the picture was black — a closed
shutter or an unlit room, which DeskWatch cannot tell apart — so there was nobody to read)
shows the size of that: 7–10% of one core instead of 4%, 15% with a Live page open,
445–525 MB of memory instead of 300, and 23–24 ms for the once-a-second look. The rows
with someone in view have not been measured on a real webcam yet. On a computer
without an Intel AI chip or Intel graphics the models run on the processor and cost more:
the same laptop held to its processor measured 8 ms for the pose model instead of 5, and
with PyTorch instead of OpenVINO, 45 ms — which is ten looks a second, not thirty.

If that is more than you want to spend, `config.json` in the data directory has the
dials: `live_fps` (Live page open, default 30), `live_fps_background` (default 8),
`live_fps_empty` (default 2), `live_imgsz` (the size of the fast look, default 384),
`live_face` and `live_hands` (default `true`), `live_hands_fps` (default 6), and
`"live_enabled": false` switches the fast looks off altogether, which leaves the
once-a-second tracker of before.

When PyTorch does the work, the cost depends on one line. The maths library underneath
keeps its worker threads spinning for a fifth of a second after every burst of work,
waiting for more — and at one burst a second that was most of the CPU: the same command
measured 131–155% of one core before `deskwatch tracker` told the library to let them
sleep. If you set `KMP_BLOCKTIME` or `OMP_WAIT_POLICY` yourself, your value is kept.

On macOS an earlier measurement, before the live view existed, was 20–25% of one core,
about half of it simply the cost of having a webcam open there. Neither macOS nor Linux
has been measured with the live view or with OpenVINO. OpenVINO is not built for Intel
Macs, so there the tracker uses PyTorch and reads no eyes or hands.

## Tests

```bash
uv run pytest
```

**619 tests, none of which need a camera or any of the models.** They cover the state
machine (flicker, backdating, minimum segments, both pause kinds, deterministic replay),
posture geometry (including the head-and-shoulders webcam case, which was found by running
against a real camera and finding it broke), the activity rules (every one of them,
including that a phone *on the desk* is not a phone *in your hand*), stillness measured on
the sleeper's own pixels (so a flickering TV across the room cannot mask sleep, and a
sleeper who rolls over is still asleep), rollups (DST days, midnight, tracker-off gaps,
recolour-on-remap), crash recovery, the hotkey firing from a foreign thread, the entire
web dashboard over HTTP (every route, the cross-origin request guard, deletion clipping
midnight-crossing segments, History agreeing with every day page it links to), which of
two people is followed, a sleeper the camera loses sight of, deleting what the tracker
still holds in memory, the clock being set back, the process lifecycle with real processes
(the lock surviving a hard kill, `start` and `stop` across processes, a child that will
not stop), the live view (head direction on a made-up head turned to known angles, looks
that flicker at a limit, focus counted across glances, a reading travelling from the
tracker to a browser over a real connection, the key that guards the feed, a deletion
reaching an open page), the fast engine (which chip is chosen, stepping down from chip to
processor to PyTorch when one fails, a packaged app not trying to convert), the face (a
made-up head turned to known angles read back from its points, an open mouth not counting
as a nod, eyes, blinks told from closed eyes, talking, yawning, a face turned too far
being left alone, a reading being eight numbers and no more), hands (each sign on a
made-up hand, and no sign on a fist, a hand at rest or a hand not held up), and the
privacy guarantee. CI runs the suite on macOS, Linux, and Windows, without the models and
without OpenVINO or PyTorch installed.

---

## Not built, on purpose

No face recognition or per-person tracking. No screen or app tracking. No audio, ever. No
alerts or nudges. No cloud, no accounts, no mobile app. No emotion or mood detection. No
tracking of *what* you look at: DeskWatch knows roughly which way your eyes point, not
which window, line or word they are on.

The Live page does measure where your head and eyes point and adds up the time they
pointed at the screen. That is a fact about your head, not a score of your attention: it
is shown as minutes and counts, never as a grade.

None of the new readings — eye direction, blinks, talking, yawning, hand signs — has been
checked against a person whose real behaviour was written down at the same time. They
were checked on photographs and on made-up faces and hands: that left is left, that a
closed eye reads as closed, that a still picture gives still numbers. How often they are
right on you, in your light, with your glasses, is not known yet.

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
the detector.

The face and hand models are Google's, published with
[MediaPipe](https://ai.google.dev/edge/mediapipe) under Apache-2.0; they are downloaded by
`deskwatch setup`, not shipped in this repo. [OpenVINO](https://github.com/openvinotoolkit/openvino),
which runs them, is Apache-2.0.

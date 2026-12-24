"""The DeskWatch command line.

    deskwatch setup       download the models, create the database (uses the network)
    deskwatch calibrate   pick a camera, draw and name your zones
    deskwatch start       run the supervisor, which runs the tracker and the dashboard
    deskwatch stop        stop a running DeskWatch cleanly
    deskwatch status      is it running, what does it see, how is today going
    deskwatch pause|resume
    deskwatch doctor      check that the install is ready to run
    deskwatch spike       print what the camera sees, once a second (a sanity check)

`tracker` and `web` also exist as subcommands, but they are what `start` spawns.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
import webbrowser
from datetime import date
from pathlib import Path

from . import __version__, control, db, paths
from .config import Config
from .singleton import AlreadyRunning, InstanceLock

#: `deskwatch status` exit code when nothing is running. Same as systemctl's
#: "program is not running", so it composes with the scripts people already write.
EXIT_NOT_RUNNING = 3


def _data_dir(args) -> Path:
    return paths.ensure_data_dir(args.data_dir)


def cmd_setup(args) -> int:
    from . import setup_cmd

    return setup_cmd.run(args.data_dir)


def cmd_calibrate(args) -> int:
    from . import calibrate

    data_dir = _data_dir(args)
    now = control.running(data_dir)
    if now.calibrating:
        print("Calibration is already open in another window.")
        return 1
    if now.supervisor or now.tracking or now.web:
        print(
            "DeskWatch is running, and calibration needs the camera to itself.\n"
            "  uv run deskwatch stop        # stop it\n"
            "  uv run deskwatch calibrate   # draw your zones\n"
            "  uv run deskwatch start       # start it again"
        )
        return 1
    try:
        # The tracker lock as well: it is what stops a tracker from starting
        # and taking the camera halfway through.
        with InstanceLock(data_dir, "calibrate"), InstanceLock(data_dir, "tracker"):
            return calibrate.run(args.data_dir)
    except AlreadyRunning:
        print("DeskWatch started while calibration was opening. Run "
              "`uv run deskwatch stop`, then try again.")
        return 1


def _calm_idle_threads() -> None:
    """Tell the maths library's idle worker threads to sleep, not spin.

    Must run before torch is imported. By default (Intel's OpenMP runtime, which
    is what torch uses on Windows and on Intel Linux) a worker thread that has
    finished its share keeps a core busy for another 200 ms in case more work
    arrives. With one frame a second that is most of every second, on every
    thread: measured here at 130-170% of a core, against 24-32% with the
    threads put to sleep, for the same result. `setdefault`, so a value you
    set yourself wins.
    """
    os.environ.setdefault("KMP_BLOCKTIME", "0")
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")


def cmd_tracker(args) -> int:
    _calm_idle_threads()
    from . import logging_setup, tracker

    data_dir = _data_dir(args)
    log = logging_setup.setup(data_dir, "tracker")
    try:
        with InstanceLock(data_dir, "tracker"):
            tracker.run(data_dir, Config.load(data_dir))
    except AlreadyRunning as exc:
        print("DeskWatch already running")
        log.info("%s", exc)
    return 0


def cmd_web(args) -> int:
    from . import logging_setup
    from .web import app as webapp

    data_dir = _data_dir(args)
    log = logging_setup.setup(data_dir, "web")
    config = Config.load(data_dir)
    try:
        # A lock of its own, so `stop` can find a dashboard that has lost its
        # supervisor instead of leaving it squatting on the port.
        with InstanceLock(data_dir, "web"):
            print(f"Dashboard: http://{config.web_host}:{config.web_port}")
            webapp.run(data_dir, config)
    except AlreadyRunning as exc:
        print("DeskWatch dashboard already running")
        log.info("%s", exc)
    return 0


def cmd_start(args) -> int:
    from . import logging_setup, supervisor

    data_dir = _data_dir(args)
    log = logging_setup.setup(data_dir, "supervisor")
    config = Config.load(data_dir)

    if not (data_dir / config.pose_weights).exists():
        print("Models missing. Run `uv run deskwatch setup` first.")
        return 1

    try:
        with InstanceLock(data_dir, "supervisor"):
            now = control.running(data_dir)
            if now.calibrating:
                print(
                    "Calibration is open and has the camera. Finish it (or close "
                    "it with Ctrl+C), then start DeskWatch."
                )
                return 1
            if now.tracking or now.web:
                # We hold the supervisor lock, so whatever is running has no
                # supervisor: it was left behind by one that was killed. Two
                # trackers cannot share a camera and two dashboards cannot
                # share a port, so the leftovers go first.
                log.warning(
                    "found a tracker or dashboard left by a previous run; "
                    "stopping it before starting"
                )
                control.stop_unsupervised(data_dir)

            if not config.is_calibrated:
                log.warning(
                    "no zones drawn: sitting at the camera counts as being at your "
                    "desk; run `deskwatch calibrate` to tell other places apart"
                )
            url = f"http://{config.web_host}:{config.web_port}"
            print(f"DeskWatch running. Dashboard: {url}")
            print("Stop it with Ctrl+C here, or `uv run deskwatch stop` from anywhere.")
            if getattr(args, "open", False):
                _open_browser_soon(f"{url}/live")
            passthrough = ["--data-dir", str(data_dir)] if args.data_dir else []
            return supervisor.run(data_dir, passthrough)
    except AlreadyRunning:
        print("DeskWatch already running")
        return 0


def _open_browser_soon(url: str) -> None:
    """Open the dashboard once the web process has had a moment to bind.

    supervisor.run() blocks, so the browser is opened from a short-lived daemon
    thread rather than after it returns.
    """
    import threading

    def _later() -> None:
        time.sleep(2.5)
        try:
            webbrowser.open(url)
        except Exception:
            pass

    threading.Thread(target=_later, daemon=True).start()


def cmd_stop(args) -> int:
    data_dir = _data_dir(args)
    now = control.running(data_dir)
    if not (now.supervisor or now.tracking or now.web):
        print("DeskWatch is not running.")
        return 0
    print("Stopping DeskWatch ...")
    if control.stop(data_dir):
        print("DeskWatch stopped.")
        return 0
    print(
        "DeskWatch did not stop. Check the logs in "
        f"{data_dir / 'logs'} and end the remaining python process by hand."
    )
    return 1


def cmd_status(args) -> int:
    """One screen: is it running, what does it see, how is today going."""
    from .web import view

    data_dir = _data_dir(args)
    config = Config.load(data_dir)
    now = control.running(data_dir)
    url = f"http://{config.web_host}:{config.web_port}"

    conn = db.connect(paths.db_path(data_dir))
    try:
        db.init_db(conn)
        live = view.live_status(conn, config.is_calibrated)
        day = view.day_view(conn, date.today())
    finally:
        conn.close()

    if now.tracking:
        who = f"supervisor pid {now.supervisor}" if now.supervisor else (
            f"tracker pid {now.tracker}, no supervisor")
        print(f"DeskWatch is running ({who}).")
        if now.web:
            print(f"  Dashboard: {url}")
        else:
            print("  Dashboard: not running")
        if live.camera == "disconnected":
            print("  Now:       waiting for the camera - nothing is being "
                  "recorded, and none of this counts as away")
        elif live.stale or live.state is None:
            # Up, but it has not committed to a reading yet (models loading).
            print("  Now:       starting up")
        else:
            since = f" since {live.since} ({live.duration})" if live.since else ""
            print(f"  Now:       {live.label}{since}")
        if live.paused:
            print("             The camera is released. Resume with "
                  "`uv run deskwatch resume`.")
        elif live.reason:
            print(f"  Why:       {live.reason} - {live.confidence * 100:.0f}% sure")
        print(f"  Camera:    {live.camera}")
        if not config.is_calibrated:
            print("  Zones:     none drawn - run `uv run deskwatch calibrate`")
    elif now.calibrating:
        print("DeskWatch is not tracking: calibration is open.")
    elif now.supervisor:
        print(f"DeskWatch is starting (supervisor pid {now.supervisor}); "
              "the tracker is not up yet.")
    else:
        print("DeskWatch is not running. Start it with `uv run deskwatch start`.")

    totals = "  ".join(f"{b['name']} {b['human']}" for b in day["buckets"])
    print(f"  Today:     {totals}")
    extras = []
    if day["unknown_s"] > 0:
        extras.append(f"unknown {day['unknown_human']}")
    if day["off_human"] != "0 s":
        extras.append(f"tracker off {day['off_human']}")
    if extras:
        print(f"             {'  '.join(extras)}")

    return 0 if now.tracking else EXIT_NOT_RUNNING


def cmd_doctor(args) -> int:
    """Check that an install is actually ready to run, and say what is wrong."""
    from . import camera as cam
    from .setup_cmd import WEIGHTS_SHA256, _sha256

    fancy = sys.stdout.isatty()
    ok = "  \033[32m✓\033[0m" if fancy else "  [ ok ]"
    warn = "  \033[33m⚠\033[0m" if fancy else "  [warn]"
    bad = "  \033[31m✗\033[0m" if fancy else "  [fail]"

    problems = 0
    warnings = 0

    # 1. Data directory (resolves, not cloud-synced, writable).
    try:
        data_dir = _data_dir(args)
        print(f"{ok} data directory: {data_dir}")
    except paths.DataDirError as exc:
        print(f"{bad} data directory: {exc}")
        return 1

    # 2. Models present and matching the pinned hashes.
    config = Config.load(data_dir)
    for name in (config.pose_weights, config.object_weights):
        path = data_dir / name
        if not path.is_file():
            print(f"{bad} model {name}: missing - run `deskwatch setup`")
            problems += 1
            continue
        expected = WEIGHTS_SHA256.get(name)
        if expected and _sha256(path) != expected:
            print(f"{warn} model {name}: present but not the pinned build "
                  f"(a different version, or altered)")
            warnings += 1
        else:
            print(f"{ok} model {name}: present and verified")

    # 2b. The optional extras: the face and hand models, and what the models
    # run on. None of these is needed to track; each makes the Live page finer.
    for name, gives in (
        (config.face_model, "eye direction and blinks"),
        (config.hand_model, "hands and gestures"),
    ):
        path = data_dir / name
        expected = WEIGHTS_SHA256.get(name)
        if not path.is_file():
            print(f"{warn} model {name}: missing, so no {gives} - run `deskwatch setup`")
            warnings += 1
        elif expected and _sha256(path) != expected:
            print(f"{warn} model {name}: present but not the pinned build")
            warnings += 1
        else:
            print(f"{ok} model {name}: present and verified ({gives})")
    from . import ovrun

    device = ovrun.choose_device(config.accelerator, ovrun.available_devices())
    if device is None:
        print(f"{ok} speed: PyTorch on the processor (OpenVINO is off or not installed)")
    else:
        print(f"{ok} speed: OpenVINO on {device}")

    # 3. Zones.
    zones = config.zone_objects()
    if zones:
        print(f"{ok} zones: {len(zones)} drawn "
              f"({', '.join(z.kind for z in zones)})")
    else:
        print(f"{warn} zones: none drawn - only away/moving/on-phone can be "
              f"detected. Run `deskwatch calibrate`")
        warnings += 1

    now = control.running(data_dir)
    conn = db.connect(paths.db_path(data_dir))
    try:
        db.init_db(conn)
        row = db.read_status(conn)
    finally:
        conn.close()

    # 4. Camera. When the tracker is running it has the camera, and opening it
    # a second time would fail (or, worse, steal it) -- but the tracker already
    # knows whether frames are arriving, so ask it instead.
    index = config.camera_index
    if args.no_camera:
        print(f"{warn} camera: skipped (--no-camera)")
    elif now.tracking:
        status = (row["camera_status"] if row else None) or "unknown"
        if status == cam.CAMERA_OK:
            print(f"{ok} camera {index}: the running tracker is getting frames from it")
        elif status == cam.CAMERA_RELEASED:
            print(f"{warn} camera {index}: released (the tracker is paused)")
            warnings += 1
        else:
            print(f"{bad} camera {index}: the running tracker cannot open it "
                  f"({status}) - grant camera permission, or check the index")
            problems += 1
    elif now.calibrating:
        print(f"{warn} camera: in use by `deskwatch calibrate`")
        warnings += 1
    else:
        try:
            opened = cam.probe(
                index, config.max_capture_width, config.max_capture_height
            )
        except Exception as exc:  # noqa: BLE001 - diagnostics never crash
            print(f"{warn} camera {index}: probe failed ({exc})")
            warnings += 1
        else:
            if opened:
                print(f"{ok} camera {index}: opens and delivers a frame")
            else:
                print(f"{bad} camera {index}: will not open - grant camera "
                      f"permission, check no other app has it, or check the index")
                problems += 1

    # 5. Is DeskWatch running right now?
    if now.tracking:
        state = (row["state"] if row else None) or "starting up"
        print(f"{ok} tracker: running (pid {now.tracker}, state={state})")
    elif row and row["updated_utc"]:
        age = time.time() - row["updated_utc"]
        print(f"{warn} tracker: not running (last seen {_ago(age)} ago)")
        warnings += 1
    else:
        print(f"{warn} tracker: has not run yet")
        warnings += 1

    print()
    if problems:
        print(f"{problems} problem(s), {warnings} warning(s). Not ready to run.")
        return 1
    if warnings:
        print(f"Ready to run, with {warnings} warning(s) above.")
        return 0
    print("All checks passed - DeskWatch is ready.")
    return 0


def _ago(seconds: float) -> str:
    if seconds < 120:
        return f"{seconds:.0f} s"
    if seconds < 2 * 3600:
        return f"{seconds / 60:.0f} min"
    if seconds < 2 * 86400:
        return f"{seconds / 3600:.0f} h"
    return f"{seconds / 86400:.0f} days"


def cmd_command(args) -> int:
    data_dir = _data_dir(args)
    if not control.running(data_dir).tracking:
        # Queueing it anyway would not be harmless: the command would sit in
        # the database and fire the next time the tracker starts.
        print(f"DeskWatch is not running, so there is nothing to {args.name}.")
        return 1
    conn = db.connect(paths.db_path(data_dir))
    try:
        db.init_db(conn)
        db.push_command(conn, args.name)
        print(f"queued: {args.name}")
    finally:
        conn.close()
    return 0


def cmd_demo(args) -> int:
    from . import demo_data

    data_dir = _data_dir(args)
    conn = db.connect(paths.db_path(data_dir))
    try:
        db.init_db(conn)
        n = demo_data.seed(conn)
        config = Config.load(data_dir)
        url = f"http://{config.web_host}:{config.web_port}"
        print(f"Seeded {n} synthetic segments for today. Open {url}")
        if args.open:
            webbrowser.open(url)
    except RuntimeError as exc:
        print(exc)
        return 1
    finally:
        conn.close()
    return 0


def cmd_spike(args) -> int:
    """Sanity check: print what the camera understands, once a second."""
    _calm_idle_threads()
    from . import camera as cam
    from .detector import Perception, resolve_weights
    from .observations import Observer, frame_stats, motion_energy

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    data_dir = _data_dir(args)
    config = Config.load(data_dir)

    now = control.running(data_dir)
    if now.tracking or now.calibrating:
        print(
            "The camera is in use by DeskWatch. Run `uv run deskwatch stop` "
            "first -- two readers cannot share it."
        )
        return 1

    pose = resolve_weights(data_dir, config.pose_weights)
    objects = resolve_weights(data_dir, config.object_weights)
    if pose is None or objects is None:
        print("Models missing. Run `uv run deskwatch setup` first.")
        return 1

    perception = Perception(
        pose, objects, config.person_confidence, config.object_confidence
    )
    perception.load()
    observer = Observer(config)

    if not cam.prime_authorization(config.camera_index):
        print(cam.PERMISSION_HELP)
        return 1

    # Same capture size as the tracker, or `spike` would be debugging a
    # different picture from the one being tracked.
    capture = cam.CaptureThread(
        cam.Camera(
            config.camera_index, config.max_capture_width, config.max_capture_height
        )
    )
    capture.start()

    zones = config.zone_objects()
    print(
        f"camera {config.camera_index} | zones: "
        + (", ".join(f"{z.name}[{z.kind}]" for z in zones) or "NONE (draw some!)")
        + "\nCtrl+C to stop.\n"
    )
    prev = None
    try:
        while True:
            started = time.time()
            frame = capture.latest(timeout=2.0)
            if frame is None:
                print(f"{time.strftime('%H:%M:%S')}  camera: {capture.status}")
                time.sleep(1.0)
                continue
            people, postures, objs = perception.perceive(frame)
            mean, std = frame_stats(frame)
            # motion_energy returns (energy, small_frame, diff). Pass the diff on
            # so `spike` measures stillness on the person's box exactly like the
            # tracker does -- otherwise the two would disagree about sleep.
            motion, prev, diff = motion_energy(frame, prev)
            r = observer.observe(mean, std, people, postures, objs, motion, diff=diff)
            took = (time.time() - started) * 1000
            print(
                f"{time.strftime('%H:%M:%S')}  {r.observation.value:<14} "
                f"{r.confidence * 100:3.0f}%  posture={r.posture:<9} "
                f"zone={'/'.join(r.zones) or '-':<12} "
                f"sees={','.join(r.objects) or '-':<24} "
                f"motion={r.motion:.3f}  ({took:.0f} ms)\n"
                f"          why: {r.reason}"
            )
            time.sleep(max(0.0, 1.0 - (time.time() - started)))
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        capture.stop()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="deskwatch",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--version", action="version", version=f"deskwatch {__version__}")
    p.add_argument(
        "--data-dir",
        help="override the data directory (goes before the command: "
        "`deskwatch --data-dir DIR start`)",
    )
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("setup", help="download models and create the database").set_defaults(
        func=cmd_setup
    )
    sub.add_parser("calibrate", help="pick a camera and draw your zones").set_defaults(
        func=cmd_calibrate
    )
    start = sub.add_parser("start", help="run DeskWatch (tracker + dashboard)")
    start.add_argument(
        "--open", action="store_true", help="open the dashboard in your browser"
    )
    start.set_defaults(func=cmd_start)
    sub.add_parser("stop", help="stop a running DeskWatch cleanly").set_defaults(
        func=cmd_stop
    )
    sub.add_parser(
        "status", help="is it running, what does it see, how is today going"
    ).set_defaults(func=cmd_status)
    sub.add_parser("tracker", help="internal: the tracker process").set_defaults(
        func=cmd_tracker
    )
    sub.add_parser("web", help="internal: the dashboard process").set_defaults(
        func=cmd_web
    )

    demo = sub.add_parser("demo-data", help="seed one synthetic day")
    demo.add_argument("--open", action="store_true", help="open the dashboard after")
    demo.set_defaults(func=cmd_demo)

    sub.add_parser("spike", help="print what the camera sees, once a second").set_defaults(
        func=cmd_spike
    )

    doctor = sub.add_parser(
        "doctor", help="check that the install is ready to run and report problems"
    )
    doctor.add_argument(
        "--no-camera", action="store_true", help="skip the camera probe"
    )
    doctor.set_defaults(func=cmd_doctor)

    for name in ("pause", "resume"):
        sp = sub.add_parser(name, help=f"tell a running tracker to {name}")
        sp.set_defaults(func=cmd_command, name=name)

    return p


def _tolerant_streams() -> None:
    """Never let a character the terminal cannot show crash a command.

    Piped or redirected output on Windows is encoded with the ANSI code page,
    which cannot represent every character -- and Python's default is to raise.
    A `?` in a status line is an annoyance; a traceback from `doctor` is a
    broken install check.

    And under pythonw (how a start-at-logon task runs, so that no console
    window sits on the desktop all day) there are no streams at all: stdout and
    stderr are None, and the first library that writes to one without checking
    takes the process down. uvicorn does exactly that while starting up.
    """
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(errors="replace")
            except (ValueError, OSError):
                pass


def main(argv: list[str] | None = None) -> int:
    _tolerant_streams()
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except paths.DataDirError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())

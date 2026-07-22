"""The DeskWatch command line.

    deskwatch setup       download the models, create the database (uses the network)
    deskwatch calibrate   pick a camera, draw and name your zones
    deskwatch start       run the supervisor, which runs the tracker and the dashboard
    deskwatch spike       print what the camera sees, once a second (a sanity check)
    deskwatch pause|resume

`tracker` and `web` also exist as subcommands, but they are what `start` spawns.
"""

from __future__ import annotations

import argparse
import logging
import sys
import webbrowser
from pathlib import Path

from . import db, paths
from .config import Config
from .singleton import AlreadyRunning, InstanceLock


def _data_dir(args) -> Path:
    return paths.ensure_data_dir(args.data_dir)


def cmd_setup(args) -> int:
    from . import setup_cmd

    return setup_cmd.run(args.data_dir)


def cmd_calibrate(args) -> int:
    from . import calibrate

    data_dir = _data_dir(args)
    try:
        with InstanceLock(data_dir, "tracker"):
            return calibrate.run(args.data_dir)
    except AlreadyRunning:
        print(
            "The tracker is running and holds the camera.\n"
            "Stop DeskWatch first, then run `uv run deskwatch calibrate` again."
        )
        return 1


def cmd_tracker(args) -> int:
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
    logging_setup.setup(data_dir, "web")
    config = Config.load(data_dir)
    print(f"Dashboard: http://{config.web_host}:{config.web_port}")
    webapp.run(data_dir, config)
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
            if not config.is_calibrated:
                log.warning(
                    "no zones drawn: most activities cannot be detected until you "
                    "run `deskwatch calibrate`"
                )
            print(
                f"DeskWatch running. Dashboard: "
                f"http://{config.web_host}:{config.web_port}"
            )
            passthrough = ["--data-dir", str(data_dir)] if args.data_dir else []
            return supervisor.run(data_dir, passthrough)
    except AlreadyRunning:
        print("DeskWatch already running")
        return 0


def cmd_command(args) -> int:
    data_dir = _data_dir(args)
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
    import time

    from . import camera as cam
    from .detector import Perception, resolve_weights
    from .observations import Observer, frame_stats, motion_energy

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    data_dir = _data_dir(args)
    config = Config.load(data_dir)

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

    capture = cam.CaptureThread(cam.Camera(config.camera_index))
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
    p = argparse.ArgumentParser(prog="deskwatch", description=__doc__)
    p.add_argument("--data-dir", help="override the data directory")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("setup", help="download models and create the database").set_defaults(
        func=cmd_setup
    )
    sub.add_parser("calibrate", help="pick a camera and draw your zones").set_defaults(
        func=cmd_calibrate
    )
    sub.add_parser("start", help="run DeskWatch (tracker + dashboard)").set_defaults(
        func=cmd_start
    )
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

    for name in ("pause", "resume"):
        sp = sub.add_parser(name, help=f"tell a running tracker to {name}")
        sp.set_defaults(func=cmd_command, name=name)

    return p


def main(argv: list[str] | None = None) -> int:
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

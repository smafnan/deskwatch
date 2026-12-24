# Packaging & distribution

DeskWatch has two distribution paths. Pick by audience.

## Path A — one-command install (recommended)

For anyone comfortable opening a terminal. This is the supported, tested path.

```bash
# macOS / Linux
./install.sh                            # install + verify
./install.sh --calibrate --autostart    # also draw your zones, then start at login (and now)

# Windows (PowerShell)
powershell -ExecutionPolicy Bypass -File install.ps1
powershell -ExecutionPolicy Bypass -File install.ps1 -Calibrate -Autostart
```

The installer ensures `uv` is present, runs `uv sync`, downloads the
SHA256-pinned models, and runs `deskwatch doctor` to confirm the install is
sound. It is idempotent — safe to re-run. Calibration always runs before the
start-at-login step, because that step starts tracking immediately and
calibration needs the camera to itself. After a plain install:

```bash
uv run deskwatch calibrate      # draw your zones, once
uv run deskwatch start --open   # run it and open the dashboard
```

`deskwatch doctor` is the health check to reach for any time something seems
off — it verifies the data directory, the model hashes, your zones, the camera,
and whether the tracker is currently running. `deskwatch status` says what it is
doing right now, and `deskwatch stop` stops it (needed before re-calibrating).

## Path B — standalone app (experimental)

A frozen `.app` / executable for users **without** Python or `uv`. The scaffold
is in this directory (`entry.py`, `deskwatch.spec`); the build is not yet a
turnkey artifact and is honestly marked experimental for three concrete reasons:

1. **Size.** The bundle contains torch, ultralytics, OpenVINO and OpenCV —
   expect 1.5–2.5 GB. There is no getting around it while the detector is
   Ultralytics YOLO. A packaged build also runs the YOLO models with PyTorch,
   not on the Intel chips: converting them for OpenVINO is done by a small
   Python child process, and a packaged app has no Python to start. (The face
   and hand models need no conversion and run with OpenVINO either way.)
2. **Dynamic imports.** torch/ultralytics/cv2 import modules and load data files
   at runtime that PyInstaller cannot see statically. The spec already uses
   `collect_all` for the worst offenders, but the first build will likely still
   surface a missing module or data file to add to the spec. This needs a build
   machine and a few iterations; it has not been run to completion here.
3. **Signing.** For distribution outside your own machine, macOS requires
   codesigning + notarization with **your** Apple Developer ID, and Windows a
   code-signing certificate, or users hit Gatekeeper / SmartScreen. That step is
   inherently yours and cannot be committed to a repo.

To attempt a build:

```bash
uv pip install pyinstaller
uv run pyinstaller packaging/deskwatch.spec
# result: dist/deskwatch/ (and dist/DeskWatch.app on macOS)
```

The model weights are intentionally **not** bundled: `deskwatch setup` downloads
and hash-verifies them on first run, so the app ships small(er) and the
supply-chain guarantee is identical to a source install.

### Recommendation

Ship Path A now. Treat Path B as a follow-up that pairs naturally with the
MediaPipe detector swap — doing both together turns a 2 GB signed bundle into a
small one and is the point at which a standalone app becomes worth maintaining.

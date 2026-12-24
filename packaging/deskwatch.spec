# PyInstaller spec for a standalone DeskWatch build.
#
#   uv pip install pyinstaller
#   uv run pyinstaller packaging/deskwatch.spec
#
# STATUS: experimental. torch + ultralytics + opencv are large and have many
# dynamic imports; expect to add to `hiddenimports`/`datas` after the first
# build reports a missing module at runtime. See packaging/README.md. The model
# weights are deliberately NOT bundled -- they are downloaded and SHA256-checked
# by `deskwatch setup` on first run, exactly as in a source install.

from PyInstaller.utils.hooks import collect_all, collect_submodules

datas, binaries, hiddenimports = [], [], []

# The web UI ships templates + static assets that must ride along.
datas += [
    ("../src/deskwatch/web/templates", "deskwatch/web/templates"),
    ("../src/deskwatch/web/static", "deskwatch/web/static"),
]

# Packages that resolve modules/data dynamically -- collect them wholesale.
# OpenVINO runs the face and hand models. (The YOLO models stay on PyTorch in
# a packaged build: converting them for OpenVINO needs a Python to run the
# conversion in, and a packaged app has none.)
for pkg in ("ultralytics", "cv2", "openvino"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

hiddenimports += collect_submodules("torch")
hiddenimports += ["uvicorn", "fastapi", "jinja2", "multipart", "pynput"]

a = Analysis(
    ["entry.py"],
    pathex=["../src"],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "matplotlib", "pandas"],  # not used at runtime
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="deskwatch",
    console=True,   # DeskWatch is a CLI/daemon; the UI is the localhost dashboard
)
coll = COLLECT(exe, a.binaries, a.datas, name="deskwatch")

# On macOS, wrap the collection as a .app bundle.
app = BUNDLE(
    coll,
    name="DeskWatch.app",
    bundle_identifier="com.deskwatch.app",
    info_plist={
        # Required so macOS shows a camera-permission prompt instead of silently
        # denying: a bundle with no usage description never gets camera access.
        "NSCameraUsageDescription":
            "DeskWatch reads your webcam locally to detect your activity. "
            "No image is ever saved or sent anywhere.",
        "LSUIElement": True,  # background agent, no Dock icon
    },
)

"""`deskwatch setup` -- the one and only step that touches the network.

It downloads the model files into the data directory and initialises the
database and config. After this, nothing in DeskWatch makes a non-localhost
network call: the tracker always loads its models from these local files.
"""

from __future__ import annotations

import hashlib
import logging
import ssl
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from . import db, paths
from .config import Config
from .detector import OBJECT_WEIGHTS, POSE_WEIGHTS
from .face import FACE_MODEL
from .hands import HAND_MODEL

log = logging.getLogger(__name__)

# Pinned, never `latest`. The YOLO weights are pickle files, and loading a
# pickle executes code: a moving `latest` would mean whatever is published next
# (by Ultralytics, or by an attacker in their release pipeline) lands on the
# user's disk and runs. So each file names one fixed address and one SHA256,
# and anything that does not match is refused.
_ULTRALYTICS = "https://github.com/ultralytics/assets/releases/download"
_MEDIAPIPE = "https://storage.googleapis.com/mediapipe-models"
TIMEOUT_S = 120


@dataclass(frozen=True)
class ModelFile:
    name: str
    url: str
    sha256: str
    what: str


MODEL_FILES: dict[str, ModelFile] = {
    m.name: m
    for m in (
        ModelFile(
            "yolo26n-pose.pt",
            f"{_ULTRALYTICS}/v8.4.0/yolo26n-pose.pt",
            "eb3bb8268828aeaf515cec23a4bfafd793944a86fe9af94ba7823609c14522a9",
            "people and their posture",
        ),
        ModelFile(
            "yolo26n.pt",
            f"{_ULTRALYTICS}/v8.4.0/yolo26n.pt",
            "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef",
            "phone, laptop, book and other objects",
        ),
        ModelFile(
            "face_landmarker.task",
            f"{_MEDIAPIPE}/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
            "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
            "eye direction, blinks and head angle",
        ),
        ModelFile(
            "gesture_recognizer.task",
            f"{_MEDIAPIPE}/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
            "97952348cf6a6a4915c2ea1496b4b37ebabc50cbbf80571435643c455f2b0482",
            "hands and hand gestures",
        ),
        # The models DeskWatch used before. No longer downloaded, but an
        # install that still has them in its config can re-verify them.
        ModelFile(
            "yolo11n-pose.pt",
            f"{_ULTRALYTICS}/v8.3.0/yolo11n-pose.pt",
            "869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0",
            "people and their posture (older model)",
        ),
        ModelFile(
            "yolo11n.pt",
            f"{_ULTRALYTICS}/v8.3.0/yolo11n.pt",
            "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
            "objects (older model)",
        ),
    )
}


#: The table every download and every check is held to: file name to SHA256.
WEIGHTS_SHA256: dict[str, str] = {m.name: m.sha256 for m in MODEL_FILES.values()}


def _ssl_context() -> ssl.SSLContext:
    """Verify certificates against certifi's bundle.

    A python.org install has no system CA bundle until you run its
    Install Certificates command, and this is the only network call we make --
    so bring our own roots rather than fail, and never fall back to unverified.
    """
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(name: str, data_dir: Path, context) -> Path:
    model = MODEL_FILES[name]
    expected = WEIGHTS_SHA256[name]
    target = paths.weights_path(data_dir, name)
    if target.is_file() and target.stat().st_size > 0:
        if _sha256(target) == expected:
            print(f"  already present and verified: {name}")
            return target
        print(f"  {name} exists but does not match the pinned hash; re-downloading")
        target.unlink()

    tmp = target.with_name(target.name + ".part")
    try:
        print(f"  downloading {name} ({model.what}) ...")
        with urllib.request.urlopen(model.url, timeout=TIMEOUT_S, context=context) as resp:
            if resp.status != 200:
                raise urllib.error.HTTPError(
                    model.url, resp.status, "bad status", resp.headers, None
                )
            tmp.write_bytes(resp.read())
        actual = _sha256(tmp)
        if actual != expected:
            raise RuntimeError(
                f"{name}: SHA256 mismatch.\n  expected {expected}\n  got      {actual}\n"
                "The download is corrupt or has been tampered with. Nothing was kept."
            )
        tmp.replace(target)  # atomic: a half-downloaded file is never usable
        print(f"  saved and verified {name} ({target.stat().st_size / 1e6:.1f} MB)")
        return target
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def download_weights(data_dir: Path) -> tuple[Path, Path]:
    """Fetch both YOLO models: pose (for posture) and detection (for objects)."""
    context = _ssl_context()
    pose = _download(POSE_WEIGHTS, data_dir, context)
    objects = _download(OBJECT_WEIGHTS, data_dir, context)
    return pose, objects


def download_extras(data_dir: Path) -> tuple[Path, Path]:
    """Fetch the face and hand models behind the Live page's finer detail."""
    context = _ssl_context()
    face = _download(FACE_MODEL, data_dir, context)
    hands = _download(HAND_MODEL, data_dir, context)
    return face, hands


def run(data_dir_override: str | None = None) -> int:
    data_dir = paths.ensure_data_dir(data_dir_override)
    print(f"DeskWatch setup\n  data directory: {data_dir}")

    conn = db.connect(paths.db_path(data_dir))
    try:
        db.init_db(conn)
        n = len(db.activity_map(conn))
    finally:
        conn.close()
    print(f"  database ready ({n} activities mapped)")

    pose, objects = download_weights(data_dir)
    face, hands = download_extras(data_dir)

    config = Config.load(data_dir)
    config.pose_weights = pose.name
    config.object_weights = objects.name
    config.face_model = face.name
    config.hand_model = hands.name
    config.save(data_dir)
    print(f"  config written: {paths.config_path(data_dir)}")

    print(
        "\nSetup complete. That was the last step that uses the network.\n"
        "Next: uv run deskwatch calibrate"
    )
    return 0

"""`deskwatch setup` -- the one and only step that touches the network.

It downloads the YOLO weights into the data directory and initialises the
database and config. After this, nothing in DeskWatch makes a non-localhost
network call: the tracker always loads the model from this local file path.
"""

from __future__ import annotations

import hashlib
import logging
import ssl
import urllib.error
import urllib.request
from pathlib import Path

from . import db, paths
from .config import Config
from .detector import OBJECT_WEIGHTS, POSE_WEIGHTS

log = logging.getLogger(__name__)

# Pinned release, never `latest`: these weights are pickle files, and loading a
# pickle executes code. A moving `latest` would mean whatever Ultralytics (or an
# attacker in their release pipeline) publishes next lands on the user's disk
# and runs. Pin the tag, verify the hash, refuse anything else.
WEIGHTS_RELEASE = "v8.3.0"
BASE_URL = (
    f"https://github.com/ultralytics/assets/releases/download/{WEIGHTS_RELEASE}"
)
WEIGHTS_SHA256 = {
    "yolo11n.pt": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
    "yolo11n-pose.pt": "869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0",
}
TIMEOUT_S = 120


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
    expected = WEIGHTS_SHA256[name]
    target = paths.weights_path(data_dir, name)
    if target.is_file() and target.stat().st_size > 0:
        if _sha256(target) == expected:
            print(f"  already present and verified: {name}")
            return target
        print(f"  {name} exists but does not match the pinned hash; re-downloading")
        target.unlink()

    url = f"{BASE_URL}/{name}"
    tmp = target.with_suffix(".pt.part")
    try:
        print(f"  downloading {name} ({WEIGHTS_RELEASE}) ...")
        with urllib.request.urlopen(url, timeout=TIMEOUT_S, context=context) as resp:
            if resp.status != 200:
                raise urllib.error.HTTPError(
                    url, resp.status, "bad status", resp.headers, None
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
    """Fetch both models: pose (for posture) and detection (for objects)."""
    context = _ssl_context()
    pose = _download(POSE_WEIGHTS, data_dir, context)
    objects = _download(OBJECT_WEIGHTS, data_dir, context)
    return pose, objects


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

    config = Config.load(data_dir)
    config.pose_weights = pose.name
    config.object_weights = objects.name
    config.save(data_dir)
    print(f"  config written: {paths.config_path(data_dir)}")

    print(
        "\nSetup complete. That was the last step that uses the network.\n"
        "Next: uv run deskwatch calibrate"
    )
    return 0

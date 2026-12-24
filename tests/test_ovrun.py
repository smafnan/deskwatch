"""The OpenVINO path, checked without OpenVINO: its arithmetic, its choices and
its way of giving up. None of this needs a model, a chip or the library."""

from __future__ import annotations

import json
import subprocess

import numpy as np
import pytest

from deskwatch import detector, ovrun
from deskwatch.detector import Perception

# -- picture sizes ------------------------------------------------------------


@pytest.mark.parametrize(
    "frame,size,expected",
    [
        ((720, 1280), 640, (384, 640)),  # a 16:9 webcam, the once-a-second look
        ((720, 1280), 384, (224, 384)),  # the same camera, the fast look
        ((480, 640), 640, (480, 640)),  # a 4:3 webcam
        ((480, 640), 384, (288, 384)),
        ((1080, 810), 640, (640, 480)),  # a camera on its side
    ],
)
def test_the_model_is_built_for_the_cameras_own_shape(frame, size, expected):
    shape = ovrun.input_shape(frame, size)
    assert shape == expected
    assert shape[0] % ovrun.STRIDE == 0 and shape[1] % ovrun.STRIDE == 0


def test_each_size_of_a_model_has_its_own_folder(tmp_path):
    weights = tmp_path / "yolo26n-pose.pt"
    small = ovrun.model_dir(weights, (224, 384))
    full = ovrun.model_dir(weights, (384, 640))
    assert small != full
    assert small.parent == tmp_path and small.name.endswith("_openvino_model")
    assert "224x384" in small.name


# -- which chip ---------------------------------------------------------------


def test_auto_prefers_the_steady_chip():
    assert ovrun.choose_device("auto", ["CPU", "GPU", "NPU"]) == "NPU"
    assert ovrun.choose_device("auto", ["CPU", "GPU"]) == "GPU"
    assert ovrun.choose_device("auto", ["CPU"]) == "CPU"
    assert ovrun.choose_device("", ["CPU", "GPU.0", "GPU.1"]) == "GPU"


def test_a_named_chip_is_used_and_a_missing_one_falls_back_to_the_processor():
    assert ovrun.choose_device("gpu", ["CPU", "GPU", "NPU"]) == "GPU"
    assert ovrun.choose_device("CPU", ["CPU", "GPU"]) == "CPU"
    assert ovrun.choose_device("npu", ["CPU", "GPU"]) == "CPU"


def test_off_or_no_openvino_means_pytorch():
    assert ovrun.choose_device("off", ["CPU", "GPU"]) is None
    assert ovrun.choose_device("auto", []) is None


# -- fitting the picture ------------------------------------------------------


def test_a_wide_frame_is_shrunk_and_padded_top_and_bottom():
    frame = np.full((720, 1280, 3), 200, np.uint8)
    picture, scale, left, top = ovrun.letterbox(frame, (384, 640))
    assert picture.shape == (384, 640, 3)
    assert scale == pytest.approx(0.5)
    assert (left, top) == (0, 12)
    assert (picture[:12] == ovrun.PAD_VALUE).all() and (picture[-12:] == ovrun.PAD_VALUE).all()
    assert (picture[12:372] == 200).all()


def test_a_frame_that_already_fits_is_not_padded():
    frame = np.zeros((480, 640, 3), np.uint8)
    picture, scale, left, top = ovrun.letterbox(frame, (480, 640))
    assert picture.shape == (480, 640, 3)
    assert (scale, left, top) == (1.0, 0, 0)


def _row(box, conf, cls=0, keypoints=()):
    row = [*box, conf, cls]
    for x, y, c in keypoints:
        row += [x, y, c]
    return row


def test_answers_come_back_as_fractions_of_the_frame():
    # A 1280x720 frame in a 640x384 picture: half size, 12 rows of padding.
    rows = np.array([[_row((160, 12 + 90, 480, 12 + 270), 0.9)]], dtype=np.float32)
    out = ovrun.decode(rows, (720, 1280), 0.5, 0, 12, confidence=0.5)
    assert out.shape == (1, 6)
    assert out[0, :4] == pytest.approx([0.25, 0.25, 0.75, 0.75])
    assert out[0, 4] == pytest.approx(0.9)


def test_keypoints_follow_the_same_road_back():
    points = [(320 + i, 12 + 180 + i, 0.8) for i in range(17)]
    rows = np.array([_row((0, 12, 640, 372), 0.9, 0, points)], dtype=np.float32)
    out = ovrun.decode(rows, (720, 1280), 0.5, 0, 12, confidence=0.5)
    kp = out[0, 6:].reshape(17, 3)
    assert kp[0] == pytest.approx([0.5, 0.5, 0.8], abs=1e-4)
    assert kp[16, 0] == pytest.approx((320 + 16) / 640, abs=1e-4)
    assert kp[16, 1] == pytest.approx((180 + 16) / 360, abs=1e-4)


def test_a_point_survives_the_round_trip():
    frame = np.zeros((480, 640, 3), np.uint8)
    _, scale, left, top = ovrun.letterbox(frame, (288, 384))
    # A point at (400, 120) in the frame, as the model would report it.
    px, py = 400 * scale + left, 120 * scale + top
    rows = np.array([_row((px - 5, py - 5, px + 5, py + 5), 0.9, 0, [(px, py, 1.0)] * 17)])
    out = ovrun.decode(rows, (480, 640), scale, left, top, confidence=0.5)
    assert out[0, 6] == pytest.approx(400 / 640, abs=1e-3)
    assert out[0, 7] == pytest.approx(120 / 480, abs=1e-3)


def test_weak_and_unwanted_answers_are_dropped_and_the_surest_comes_first():
    rows = np.array(
        [
            _row((0, 0, 10, 10), 0.30, 67),  # too unsure
            _row((0, 0, 10, 10), 0.60, 67),
            _row((0, 0, 10, 10), 0.95, 5),  # not a class that was asked for
            _row((0, 0, 10, 10), 0.80, 63),
        ],
        dtype=np.float32,
    )
    out = ovrun.decode(rows, (100, 100), 1.0, 0, 0, confidence=0.5, classes=(63, 67))
    assert [int(r[5]) for r in out] == [63, 67]
    assert [float(r[4]) for r in out] == pytest.approx([0.80, 0.60])


def test_boxes_are_kept_inside_the_frame_and_nothing_found_is_empty():
    rows = np.array([_row((-20, -5, 700, 400), 0.9)], dtype=np.float32)
    out = ovrun.decode(rows, (360, 640), 1.0, 0, 12, confidence=0.5)
    assert out[0, :4] == pytest.approx([0.0, 0.0, 1.0, 1.0])
    assert len(ovrun.decode(np.zeros((1, 300, 6), np.float32), (360, 640), 1, 0, 0, 0.5)) == 0


# -- what is on disk ----------------------------------------------------------


def _converted(folder, end_to_end=True):
    folder.mkdir(parents=True)
    (folder / "model.xml").write_text("<net/>")
    (folder / "model.bin").write_bytes(b"\0")
    (folder / "metadata.yaml").write_text(
        "task: pose\nend2end: true\n" if end_to_end else "task: pose\nend2end: false\n"
    )
    return folder


def test_only_end_to_end_models_are_taken(tmp_path):
    assert ovrun.is_end_to_end(_converted(tmp_path / "new"))
    assert not ovrun.is_end_to_end(_converted(tmp_path / "old", end_to_end=False))
    assert not ovrun.is_end_to_end(tmp_path / "missing")


def test_a_model_without_its_weights_file_is_not_a_model(tmp_path):
    folder = _converted(tmp_path / "m")
    assert ovrun.find_xml(folder) is not None
    (folder / "model.bin").unlink()
    assert ovrun.find_xml(folder) is None


def test_a_model_already_converted_is_not_converted_again(tmp_path, monkeypatch):
    weights = tmp_path / "yolo26n-pose.pt"
    _converted(ovrun.model_dir(weights, (224, 384)))

    def boom(*a, **k):
        raise AssertionError("no child process is needed for a model that exists")

    monkeypatch.setattr(subprocess, "run", boom)
    assert ovrun.export_model(weights, (224, 384)) == ovrun.model_dir(weights, (224, 384))


def test_a_failed_conversion_is_reported_as_none_not_raised(tmp_path, monkeypatch):
    seen = {}

    def fail(command, **kwargs):
        seen["command"], seen["env"] = command, kwargs["env"]
        return subprocess.CompletedProcess(command, 1, "", "ModuleNotFoundError: torch")

    monkeypatch.setattr(subprocess, "run", fail)
    assert ovrun.export_model(tmp_path / "yolo26n.pt", (384, 640)) is None
    # The child is told the same thing the tracker is: nothing from the network.
    assert seen["env"]["YOLO_OFFLINE"] == "true"
    assert seen["env"]["YOLO_AUTOINSTALL"] == "false"
    assert "deskwatch.ovexport" in seen["command"]


def test_a_conversion_that_hangs_is_given_up_on(tmp_path, monkeypatch):
    def hang(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", hang)
    assert ovrun.export_model(tmp_path / "yolo26n.pt", (384, 640)) is None


def test_a_packaged_app_does_not_try_to_start_a_python_it_does_not_have(tmp_path, monkeypatch):
    """In a packaged build the "Python" is the app's own program file: asking
    it to run the conversion would start a second DeskWatch instead."""

    def boom(*a, **k):
        raise AssertionError("a packaged app must not start a child to convert")

    monkeypatch.setattr(subprocess, "run", boom)
    monkeypatch.setattr(ovrun.sys, "frozen", True, raising=False)
    assert ovrun.export_model(tmp_path / "yolo26n.pt", (384, 640)) is None


def test_model_sizes_are_remembered_for_the_next_start(tmp_path):
    cache = tmp_path / "cache"
    assert ovrun.remembered(cache) == []
    ovrun.remember(cache, "yolo26n-pose.pt", (224, 384))
    ovrun.remember(cache, "yolo26n-pose.pt", (224, 384))  # once is enough
    ovrun.remember(cache, "yolo26n.pt", (384, 640))
    assert ovrun.remembered(cache) == [["yolo26n-pose.pt", 224, 384], ["yolo26n.pt", 384, 640]]


def test_a_damaged_note_of_model_sizes_is_ignored(tmp_path):
    (tmp_path / ovrun.KNOWN_FILE).write_text("{not json")
    assert ovrun.remembered(tmp_path) == []
    (tmp_path / ovrun.KNOWN_FILE).write_text(
        json.dumps([["a.pt", 224, 384], ["b.pt", "big", 1], ["c.pt", 99999, 1], "x", None])
    )
    assert ovrun.remembered(tmp_path) == [["a.pt", 224, 384]]
    assert ovrun.remembered(None) == []


# -- the detector choosing between the two ways --------------------------------


class _FakeQuick:
    """Stands in for ovrun.OvModel: one person, or an error, as told."""

    made: list[tuple[str, str]] = []
    broken_on: set[str] = set()

    def __init__(self, folder, device, cache_dir=None):
        if device in self.broken_on:
            raise RuntimeError(f"{device} would not compile it")
        self.devices, self.device_name = [device], f"a pretend {device}"
        self.made.append((folder.name, device))

    def run(self, frame, confidence, classes=None):
        points = [(0.5, 0.2 + i * 0.02, 0.9) for i in range(17)]
        return np.array([_row((0.2, 0.1, 0.8, 0.9), 0.88, 0, points)], dtype=np.float32)


@pytest.fixture()
def quick(tmp_path, monkeypatch):
    _FakeQuick.made, _FakeQuick.broken_on = [], set()
    for name in ("pose.pt", "objects.pt"):
        (tmp_path / name).write_bytes(b"weights")
    monkeypatch.setattr(ovrun, "available_devices", lambda: ["CPU", "GPU", "NPU"])
    monkeypatch.setattr(ovrun, "export_model", lambda weights, shape: ovrun.model_dir(weights, shape))
    monkeypatch.setattr(ovrun, "OvModel", _FakeQuick)
    torch_loads = []

    def load_torch(self):
        torch_loads.append(1)
        self._pose = self._objects = _TorchStandIn()
        self.backend = "PyTorch on the processor"

    monkeypatch.setattr(detector.Perception, "_load_torch", load_torch)
    return tmp_path, torch_loads


class _TorchStandIn:
    def predict(self, *a, **k):
        return []


def _perception(folder, accelerator="auto"):
    return Perception(
        folder / "pose.pt", folder / "objects.pt", accelerator=accelerator, cache_dir=folder / "c"
    )


FRAME = np.zeros((720, 1280, 3), np.uint8)


def test_the_quick_way_is_used_and_pytorch_is_never_loaded(quick):
    folder, torch_loads = quick
    p = _perception(folder)
    p.load()
    people, postures = p.pose(FRAME, 384)
    assert len(people) == 1 and len(postures) == 1
    assert people[0].confidence == pytest.approx(0.88)
    assert len(people[0].keypoints) == 17
    assert people[0].keypoints[0].x == pytest.approx(0.5)
    assert _FakeQuick.made == [("pose_224x384_openvino_model", "NPU")]
    assert "NPU" in p.backend
    assert torch_loads == []


def test_a_chip_that_fails_hands_over_to_the_processor(quick):
    folder, torch_loads = quick
    _FakeQuick.broken_on = {"NPU"}
    p = _perception(folder)
    people, _ = p.pose(FRAME, 384)
    assert len(people) == 1
    assert _FakeQuick.made == [("pose_224x384_openvino_model", "CPU")]
    assert "CPU" in p.backend and torch_loads == []


def test_when_openvino_fails_everywhere_pytorch_takes_over(quick):
    folder, torch_loads = quick
    _FakeQuick.broken_on = {"NPU", "CPU"}
    p = _perception(folder)
    assert p.pose(FRAME, 384) == ([], [])
    assert p.objects(FRAME) == []
    assert torch_loads == [1, 1] or torch_loads == [1]
    assert p.backend == "PyTorch on the processor"


def test_a_model_that_breaks_while_running_is_replaced_mid_stream(quick, monkeypatch):
    folder, torch_loads = quick
    p = _perception(folder, "cpu")
    assert len(p.pose(FRAME, 384)[0]) == 1

    def breaks(self, frame, confidence, classes=None):
        raise RuntimeError("the device went away")

    monkeypatch.setattr(_FakeQuick, "run", breaks)
    assert p.pose(FRAME, 384) == ([], [])  # answered by PyTorch, not an exception
    assert torch_loads == [1]


def test_off_goes_straight_to_pytorch(quick):
    folder, torch_loads = quick
    p = _perception(folder, "off")
    p.load()
    assert torch_loads == [1] and _FakeQuick.made == []


def test_models_met_before_are_ready_before_the_first_frame(quick):
    folder, _ = quick
    ovrun.remember(folder / "c", "pose.pt", (224, 384))
    ovrun.remember(folder / "c", "someone-elses.pt", (224, 384))
    p = _perception(folder)
    p.load()
    assert _FakeQuick.made == [("pose_224x384_openvino_model", "NPU")]


def test_missing_weights_are_reported_before_anything_else(tmp_path):
    p = Perception(tmp_path / "pose.pt", tmp_path / "objects.pt")
    with pytest.raises(FileNotFoundError, match="deskwatch setup"):
        p.load()

import json
import runpy
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
ae = runpy.run_path(str(ROOT / "scripts/export_after.py"))
demo = ROOT / "examples/demo.areas.json"


def test_after_projection():
    d = json.loads(demo.read_text())
    d["areas"]["Camera"]["zoom"] = np.linspace(1, 2, 90)
    s = ae["scene"](d, "demo.mp4")
    track = next(t for t in s["tracks"] if t["name"] == "Cup_1")
    r = Rotation.from_euler("XYZ", s["rot"], degrees=True).inv()
    p = r.apply(np.subtract(track["pos"], s["pos"]))
    q = np.array(d["areas"]["Cup_1"]["t"])
    np.testing.assert_allclose(p[:, :2] / p[:, 2:] * np.array(s["zoom"])[:, None], q[:, :2] / q[:, 2:] * d["focal_px"], atol=1e-5)
    np.testing.assert_allclose((r * Rotation.from_euler("XYZ", track["rot"], degrees=True)).as_matrix(), d["areas"]["Cup_1"]["R"], atol=1e-6)


def test_after_timing():
    d = json.loads(demo.read_text())
    d["tempo"]["segundos"] = [5 + i / 30 for i in range(90)]
    s = ae["scene"](d, "x.mp4")
    assert s["start"] == 5 and s["times"][0] == 0
    d["tempo"]["segundos"][1] = 4
    with pytest.raises(ValueError):
        ae["scene"](d, "x.mp4")


def test_after_exclusive(tmp_path):
    path = tmp_path / "test.jsx"
    video = tmp_path / 'test"你好.mp4'
    video.touch()
    ae["export"](demo, video, path)
    assert "addCamera" in path.read_text() and r"\u4f60" in path.read_text()
    with pytest.raises(FileExistsError):
        ae["export"](demo, video, path)
    with pytest.raises(ValueError):
        ae["export"](demo, video, path.with_suffix(".blend"))

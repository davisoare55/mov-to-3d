"""Outside macOS bodies and hands get their second reading from RTMO and RTMPose."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src/mov_to_3d_engine"))
import areas_hand
import areas_second
import areas_sensor
from mov_to_3d import models


def without_apple(monkeypatch):
    for name in ("Vision", "objc", "Foundation"):
        monkeypatch.setitem(sys.modules, name, None)


def test_catalog_brings_the_replacements_only_where_they_are_used():
    names = {areas_second.BODY, areas_second.HAND}
    assert names <= {m["path"] for m in models.catalog("win32")}
    assert not names & {m["path"] for m in models.catalog("darwin")}


def test_body_reads_people_without_apple(monkeypatch):
    without_apple(monkeypatch)
    im = np.zeros((40, 30, 3), np.uint8)
    monkeypatch.setattr(areas_second, "there", lambda name: False)
    assert areas_sensor.body_mac([im]) is None
    monkeypatch.setattr(areas_second, "there", lambda name: name == areas_second.BODY)
    monkeypatch.setattr(areas_second, "body", lambda im: np.ones((1, 8, 3)))
    assert [p.shape for p in areas_sensor.body_mac([im, im])] == [(1, 8, 3)] * 2


def test_hand_reads_points_without_apple(monkeypatch):
    without_apple(monkeypatch)
    frame, m = np.zeros((200, 200, 3), np.uint8), np.zeros((1, 200, 200), bool)
    m[0, 60:140, 60:140] = True
    monkeypatch.setattr(areas_second, "there", lambda name: False)
    assert not len(areas_hand.read_mac([frame], m)["af"])
    grid = np.stack([np.linspace(.3, .7, 21), np.linspace(.35, .65, 21)], 1)
    monkeypatch.setattr(areas_second, "there", lambda name: name == areas_second.HAND)
    monkeypatch.setattr(areas_second, "hand", lambda im: (grid, np.ones(21)))
    d = areas_hand.read_mac([frame], m)
    assert len(d["af"]) >= 2 and d["ap"].shape[1:] == (21, 2) and (d["ap"] > 40).all() and (d["ap"] < 160).all()

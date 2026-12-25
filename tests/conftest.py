"""Synthetic video and a stand-in engine, so agent tests need no models and no real footage."""
import sys

import cv2
import numpy as np
import pytest

FAKE = """#!{python}
import json, pathlib, sys, time
args = [a for a in sys.argv[1:] if a != "-u"]
pathlib.Path("argv.json").write_text(json.dumps(sys.argv))
import os
pathlib.Path("pid").write_text(str(os.getpid()))
pathlib.Path("env.json").write_text(json.dumps(sorted(os.environ)))
print("STUDIO_STAGE=2", flush=True)
if "slow" in args:
    time.sleep(60)
if "broken" in args:
    print("no texture to follow"); sys.exit(3)
json.dump({{"formato": "track-anything-areas/1", "video": args[1], "tamanho": [64, 48], "fps": 30, "primeiro_quadro": 0, "quadros": 3,
  "focal_px": 60, "mundo": {{"rotacao_camera": [[[1, 0, 0], [0, 1, 0], [0, 0, 1]]] * 3, "origem_camera": [[0, 0, 0]] * 3,
  "focal_px": [60] * 3, "tomada": [0] * 3}}, "avisos": ["one camera"], "areas": {{"Camera": {{"tipo": "camera",
  "R": [[[1, 0, 0], [0, 1, 0], [0, 0, 1]]] * 3, "t": [[0, 0, 0]] * 3, "estado": ["medida", "estimada", "medida"],
  "erro_px": [0.2, None, 0.4]}}}}}}, open(args[2], "w"))
"""


@pytest.fixture
def clips(tmp_path):
    """Allowed folder with one readable three-frame video."""
    folder = tmp_path / "clips"
    folder.mkdir()
    out = cv2.VideoWriter(str(folder / "clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    for i in range(3):
        out.write(np.full((48, 64, 3), 60 * i, np.uint8))
    out.release()
    return folder


@pytest.fixture
def fake_engine(tmp_path, monkeypatch):
    path = tmp_path / "engine"
    path.write_text(FAKE.format(python=sys.executable))
    path.chmod(0o755)
    monkeypatch.setenv("TRACK_ANYTHING_PYTHON", str(path))
    monkeypatch.setenv("SECRET_TOKEN", "must-not-leak")
    return path

"""Compares a result of the demo clip with the scene that generated it, after aligning scale, rotation and position.

uv run python examples/check_accuracy.py examples/demo.areas.json
"""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/mov_to_3d_engine"))
from areas_place import place


def truth(n):
    """The same camera and cup paths used by make_demo.py."""
    u = np.arange(n) / (n - 1)
    turn = np.radians(-24 + 48 * u)
    camera = np.c_[2.5 * np.sin(turn), -2.5 * np.cos(turn), 1.45 + .15 * np.sin(3 * u)]
    return camera, np.c_[.05 + .45 * u, -.22 + .10 * np.sin(np.pi * u), np.full(n, .85)]


def align(source, target):
    """Best scale, rotation and translation (Umeyama)."""
    a, b = source.mean(0), target.mean(0)
    left, s, right = np.linalg.svd((target - b).T @ (source - a))
    sign = np.diag([1, 1, np.sign(np.linalg.det(left @ right))])
    turn = left @ sign @ right
    scale = (s * np.diag(sign)).sum() / ((source - a) ** 2).sum()
    return scale, turn, b - scale * turn @ a


def main(path):
    data = place(json.loads(Path(path).read_text()))
    world = data["mundo"]
    origin, rotation = np.array(world["origem_camera"]), np.array(world["rotacao_camera"])
    camera, cup = truth(len(origin))
    scale, turn, shift = align(origin, camera)
    error = np.linalg.norm(scale * origin @ turn.T + shift - camera, axis=1)
    length = np.linalg.norm(np.diff(camera, axis=0), axis=1).sum()
    out = {"camera_error_cm": {"median": round(np.median(error) * 100, 3), "max": round(error.max() * 100, 3)},
           "camera_path_m": round(length, 2), "focal_px": round(float(np.median(world["focal_px"])), 1), "true_focal_px": round(32 / 36 * 960, 1)}
    if found := data["areas"].get("Cup_1"):
        local = np.array(found.get("centro") or found["t"], float)
        there = scale * (np.einsum("tij,tj->ti", rotation, local) + origin) @ turn.T + shift
        out["moving_cup_error_cm"] = round(float(np.median(np.linalg.norm(there - cup, axis=1))) * 100, 1)
    return out


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1]), indent=1))

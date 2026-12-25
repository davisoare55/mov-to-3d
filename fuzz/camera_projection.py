"""Check camera geometry on synthetic points. No media, model or network access."""
from pathlib import Path
import sys

import atheris
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/mov_to_3d_engine"))
from areas_polish import project  # noqa: E402


@atheris.instrument_func
def check_projection(data):
    values = atheris.FuzzedDataProvider(data)
    x, y = (values.ConsumeIntInRange(-4096, 4096) for _ in range(2))
    z = values.ConsumeIntInRange(1, 8192)
    focal = values.ConsumeIntInRange(1, 4096)
    scale = values.ConsumeIntInRange(2, 64)
    center = np.array([960., 540.])
    point = np.array([x, y, z], dtype=float)
    # Points on the same camera ray must coincide, including the optical axis.
    pixels = project(np.stack([point, point * scale]), focal, center)
    expected = np.array([960 + x * focal / z, 540 + y * focal / z])
    if pixels.shape != (2, 2) or not np.isfinite(pixels).all():
        raise AssertionError("Invalid projected points")
    if np.max(np.abs(pixels - expected)) > 1e-7:
        raise AssertionError("Inconsistent pinhole projection")
    if x == 0 and y == 0 and not np.array_equal(pixels[0], center):
        raise AssertionError("Optical axis moved")


if __name__ == "__main__":
    atheris.Setup(sys.argv, check_projection)
    atheris.Fuzz()

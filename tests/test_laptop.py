import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mov_to_3d_engine"))
from areas_laptop import fit


def test_empty_and_tiny():
    m = np.zeros((100, 100), np.uint8)
    assert fit(m) is None
    m[40:43, 40:43] = 255
    assert fit(m) is None


def test_oblique():
    m = np.zeros((600, 720), np.uint8)
    cv2.fillPoly(m, [np.array([[12, 31], [117, 326], [326, 556], [671, 405],
                              [508, 240], [334, 184], [165, 207]])], 1)
    m[2:12, 700:710] = 1
    before = m.copy()
    points = fit(m)
    assert points.shape == (6, 2)
    np.testing.assert_allclose(points[[0, 2, 3, 5]], [[12, 31], [117, 326],
                                                   [326, 556], [671, 405]], atol=3)
    assert np.all(points[::2, 0] < points[1::2, 0])
    np.testing.assert_array_equal(m, before)


def test_front():
    m = np.zeros((300, 420), np.uint8)
    cv2.fillPoly(m, [np.array([[60, 20], [360, 20], [360, 190], [400, 260],
                              [20, 260], [60, 190]])], 255)
    np.testing.assert_allclose(fit(m), [[60, 20], [360, 20], [60, 190], [360, 190],
                                        [20, 260], [400, 260]], atol=2)

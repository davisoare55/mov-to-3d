import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mov_to_3d_engine"))
from screen_edges import phone_evidence


def test_defocused_display():
    mask = np.zeros((640, 320), np.uint8)
    mask[60:560, :210] = 1
    image = mask * 160
    image[65:104, :188] = 10
    image[104:530, :188] = 75
    for blur in (1, 3, 5):
        line = phone_evidence(cv2.GaussianBlur(image, (0, 0), blur), mask, .5)
        np.testing.assert_allclose(line, [0, 207, 0, 375], atol=1)
    assert phone_evidence(image*0, mask, 1) is None
    assert phone_evidence(image, mask*0, 1) is None
    assert phone_evidence(image, mask, 0) is None
    assert phone_evidence(image, mask[:, ::-1], 1) is None


def test_smoothing_respects_cuts_and_missing_frames():
    from screen_edges import stable_lines
    rows = [[i, 0, 80, 0, 140 + i] for i in range(7)]
    rows[3][-1] += 4
    tail = [[7, 0, 15, 0, 37], [8, 0, 14, 0, 36], [10, 0, 90, 0, 180]]
    result = stable_lines(rows + tail, [7])
    assert result[7:] == tail
    assert 143 <= result[3][-1] < 145
    assert rows[3][-1] == 147
    assert stable_lines([]) == []


def test_banded_matches_dense_on_short_runs_cuts_and_outliers():
    from screen_edges import stable_lines
    rng = np.random.default_rng(123)
    rows = []
    expected = []
    for start, n in [(0, 3), (3, 4), (10, 24)]:
        x = rng.normal(360, 3, n)
        x[1] += 41
        rows.extend([[start+i, 0., 75., 0., v] for i, v in enumerate(x)])
        second = np.diff(np.eye(n), n=2, axis=0)
        z = x
        for _ in range(6):
            w = 1 / np.sqrt(1 + ((z-x)/6.)**2)
            z = np.linalg.solve(6 * second.T @ second + np.diag(w), w*x)
        expected.extend(z)
    result = stable_lines(rows, [3], 1/3)
    np.testing.assert_allclose(np.array(result)[:, 4], expected, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(np.array(result)[:, 0], np.array(rows)[:, 0])

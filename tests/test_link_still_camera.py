from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src/mov_to_3d_engine"))
import areas_link

cv2 = pytest.importorskip("cv2")


def feats(n=200):
    r = np.random.default_rng(3)
    d = r.normal(size=(n, 64)).astype(np.float32)
    return r.uniform(20, 900, (n, 2)).astype(np.float32), d / np.linalg.norm(d, axis=1, keepdims=True)


def test_opencv_error_on_a_still_camera_keeps_the_matches(monkeypatch):
    def fail(*a):
        raise cv2.error("(-215:Assertion failed) !model.empty() in function 'setModelParameters'")
    monkeypatch.setattr(areas_link.cv2, "findFundamentalMat", fail)
    p, d = feats()
    q = p.copy()
    q[:20] += 60  # Something that moved in front of the still camera.
    got = areas_link.pair((p, d), (q, d))
    assert set(got[:, 0]) == set(range(20, 200)) and (got[:, 0] == got[:, 1]).all()


def test_unrelated_points_give_no_link_after_the_error(monkeypatch):
    def fail(*a):
        raise cv2.error("degenerate")
    monkeypatch.setattr(areas_link.cv2, "findFundamentalMat", fail)
    p, d = feats()
    q = np.random.default_rng(9).uniform(20, 900, p.shape).astype(np.float32)
    assert len(areas_link.pair((p, d), (q, d))) == 0

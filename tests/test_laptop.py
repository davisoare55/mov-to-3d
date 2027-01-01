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


def test_scene_model_uses_both_panels_instead_of_outer_hull():
    from types import SimpleNamespace
    from areas_profiles import laptop
    from areas_static import scene_model, _project
    from areas_target import shape_of
    from scipy.spatial.transform import Rotation
    n = 48
    lens = SimpleNamespace(f=300., c=np.array([160., 140.]), cuts=[])
    C = np.zeros((n, 3))
    C[:, 0] = np.linspace(-.31, .31, n)
    Q = np.tile(np.eye(3), (n, 1, 1))
    _, v, faces = laptop()
    V = (v-v.mean(0)) @ Rotation.from_euler('x', 25, degrees=True).as_matrix().T + [0, 0, 2.5]
    masks = np.zeros((n, 280, 320), np.uint8)
    for m, uv in zip(masks, _project(V,C,Q,np.full(n,lens.f),lens.c)):
        for face in faces:
            cv2.fillConvexPoly(m, np.rint(uv[face]).astype(np.int32), 1)
    row = dict(nome="laptop", m=masks, escala=1., tem=np.ones(n,bool), medidas=shape_of(masks,1.))
    solved = scene_model(row, dict(R=Q, t=-C), lens)
    assert solved is not None
    hinge = solved[0][2] - solved[0][3]
    assert abs(hinge[0]) > .9*np.linalg.norm(hinge)

"""Objeto coberto e descoberto: os pontos antigos voltam no lugar certo, e sem perda nada muda."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/mov_to_3d_engine"))
import areas_again as A
from areas_target import trails

T, SIDE = 60, 120


def place(f):
    """Desloca, gira e cresce aos poucos."""
    a, s = np.radians(.4 * f), 1 + .003 * f
    M = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * s
    return np.c_[M, np.array([150 + 2. * f, 130 + .5 * f]) - M @ [SIDE / 2, SIDE / 2]]


def film(cover=(), texture=True):
    r = np.random.default_rng(1)
    skin = cv2.GaussianBlur((r.uniform(0, 255, (SIDE, SIDE))).astype(np.float32), (0, 0), 2)
    skin = cv2.normalize(skin, None, 20, 235, cv2.NORM_MINMAX) if texture else np.full((SIDE, SIDE), 120, np.float32)
    grays, masks = [], []
    for f in range(T):
        M = place(f)
        m = cv2.warpAffine(np.ones((SIDE, SIDE), np.uint8), M, (480, 320), flags=cv2.INTER_NEAREST) > 0
        g = np.where(m, cv2.warpAffine(skin, M, (480, 320)), 60)
        if f in cover:
            g, m = np.full_like(g, 90), np.zeros_like(m)
        grays.append(g.astype(np.uint8))
        masks.append(m)
    return grays, np.array(masks)


class AgainTest(unittest.TestCase):
    def test_covered_points_return_to_their_place(self):
        grays, m = film(range(20, 32))
        O, _ = trails(grays, m, 1.)
        new, done, lost = A.again(grays, m, O, 1.)
        self.assertEqual((done, lost), (1, 1))
        old = np.isfinite(O[:, 19, 0]) & np.isfinite(new[:, 32:, 0]).any(1)
        self.assertGreater(old.sum(), 30)
        e = []
        for j in np.flatnonzero(old):
            M, x = place(19), new[j, 19]
            home = np.linalg.solve(M[:, :2], x - M[:, 2])
            e += [np.linalg.norm(place(f)[:, :2] @ home + place(f)[:, 2] - new[j, f]) for f in range(32, T) if np.isfinite(new[j, f, 0])]
        self.assertLess(np.percentile(e, 95), 1.)

    def test_nothing_changes_without_a_loss(self):
        grays, m = film()
        O, _ = trails(grays, m, 1.)
        new, done, lost = A.again(grays, m, O, 1.)
        self.assertEqual((done, lost), (0, 0))
        np.testing.assert_array_equal(new, O)

    def test_cut_is_never_crossed(self):
        grays, m = film(range(20, 32))
        O, _ = trails(grays, m, 1.)
        new, done, _ = A.again(grays, m, O, 1., cuts=[25])
        self.assertEqual(done, 0)
        np.testing.assert_array_equal(new, O)

    def test_another_object_is_refused(self):
        grays, m = film(range(20, 32))
        other = np.random.default_rng(9).permutation(256).astype(np.uint8)
        grays = grays[:32] + [cv2.GaussianBlur(other[np.roll(g, 37, 1)], (5, 5), 0) for g in grays[32:]]
        O, _ = trails(grays, m, 1.)
        self.assertEqual(A.again(grays, m, O, 1.)[1], 0)


if __name__ == "__main__":
    unittest.main()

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


def test_recent_cut_does_not_block_new_shot():
    grays, masks = film(range(20, 23))
    obs, _ = trails(grays, masks, 1.)
    out, done, _ = A.again(grays, masks, obs, 1., cuts=[12])
    assert done == 1
    assert np.isnan(out[:, 20:23]).all()
    assert A.again(grays, masks, obs, 1., cuts=[21])[1] == 0


def test_short_return_without_descriptors(monkeypatch):
    grays, masks = film(range(20, 23))
    obs, _ = trails(grays, masks, 1.)
    monkeypatch.setattr(A, "move", lambda a, b: None)
    out, done, _ = A.again(grays, masks, obs, 1.)
    assert done == 1 and np.isnan(out[:, 20:23]).all()
    ids = np.isfinite(out[:, 19, 0]) & np.isfinite(out[:, 23, 0])
    transform = place(23) @ np.linalg.inv(np.vstack([place(19), [0, 0, 1]]))
    expected = out[ids, 19] @ transform[:, :2].T + transform[:, 2]
    assert ids.sum() >= 6
    assert np.percentile(np.linalg.norm(out[ids, 23] - expected, axis=1), 95) < 1
    assert A.again(grays, masks, obs, 1., cuts=[22])[1] == 0
    grays[23:] = [255 - g for g in grays[23:]]
    assert A.again(grays, masks, obs, 1.)[1] == 0


def test_invalidated_reference_is_skipped(monkeypatch):
    grays, masks = film(range(20, 23))
    obs, _ = trails(grays, masks, 1.)
    holes = A.breaks(obs)
    ref, lost, back = holes[0]
    obs[:, :lost + 1] = np.nan
    monkeypatch.setattr(A, "breaks", lambda *_: [(ref, lost, back)])
    out, done, total = A.again(grays, masks, obs, 1.)
    assert (done, total) == (0, 1)
    np.testing.assert_array_equal(out, obs)


def test_hidden_projection_rotating_rigid_body():
    poses = np.repeat(np.eye(4)[None], 5, axis=0)
    poses[:, 2, 3] = 4
    poses[1, :3, :3] = [[0, 0, -1], [0, 1, 0], [1, 0, 0]]
    poses[2, 0, 3] = 1
    poses[4, 0, 0] = -1
    K = np.array([[100, 0, 50], [0, 100, 50], [0, 0, 1]])
    flags = np.ones((5, 2), bool)
    flags[0] = False
    p = A.hidden_projection([[1, 0, 0], [0, 0, -5]], poses, K,
                            [True, True, True, False, True], flags, (100, 100))
    np.testing.assert_allclose(p[1, 0], [50, 50])
    assert np.isnan(p[[0, 2, 3, 4]]).all()
    assert np.isnan(p[:, 1]).all()


def test_two_losses_each_probe_only_its_own_return():
    grays, masks = film([*range(12, 20), *range(26, 32)])
    # A different object crosses the middle interval. The original print returns
    # only after the second loss, so it cannot validate the first return.
    rng = np.random.default_rng(370)
    artwork = cv2.GaussianBlur(rng.integers(0, 255, (SIDE, SIDE), dtype=np.uint8), (5, 5), 0)
    for frame in range(20, 26):
        middle = cv2.warpAffine(artwork, place(frame), grays[frame].shape[::-1])
        grays[frame][masks[frame]] = middle[masks[frame]]
    tracks, _ = trails(grays, masks, 1.)
    holes = A.breaks(tracks)
    assert [(lost, back[0]) for _, lost, back in holes] == [(11, 20), (25, 32)]

    out, report = A.reconnect(grays, masks, tracks, 1.)

    assert report["ligadas"] == 0, report
    assert all("metodo" not in event for event in report["eventos"])
    np.testing.assert_array_equal(out, tracks)


def test_same_print_after_two_losses_preserves_observations():
    missing = [*range(12, 20), *range(26, 32)]
    grays, masks = film(missing)
    tracks, _ = trails(grays, masks, 1.)

    out, report = A.reconnect(grays, masks, tracks, 1.)

    assert report["ligadas"] == 2, report
    assert np.isnan(out[:, missing]).all()
    original = np.isfinite(tracks)
    np.testing.assert_array_equal(out[original], tracks[original])
    for reference, returned in [(11, 20), (25, 32)]:
        ids = np.isfinite(tracks[:, reference, 0]) & np.isfinite(out[:, returned, 0])
        assert ids.sum() >= A.FEW
        transform = place(returned) @ np.linalg.inv(np.vstack([place(reference), [0, 0, 1]]))
        expected = tracks[ids, reference] @ transform[:, :2].T + transform[:, 2]
        assert np.percentile(np.linalg.norm(out[ids, returned] - expected, axis=1), 95) < 1

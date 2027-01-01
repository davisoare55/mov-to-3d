"""Testes sem mídia, rede ou Blender."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mov_to_3d_engine"))
import areas_solve as S


def scene(speed=20.):
    lens = S.Lens((640, 480), 600)
    rng = np.random.default_rng(88)
    O = np.repeat(rng.uniform([60, 40], [540, 400], (100, 1, 2)), 24, 1)
    O[60:, :, 0] += np.linspace(0, speed, 24)
    return lens, dict(tracks=O, cls=np.full(len(O), S.FUNDO))


def test_fixed_graphic_removed_only_with_moving_background():
    lens, D = scene()
    C = S.camera_background(D, lens, None)
    assert np.isnan(C["tracks"][:60]).all()
    assert np.isfinite(D["tracks"]).all()
    lens, D = scene(0)
    assert S.camera_background(D, lens, None) is D


def test_partial_camera_mount_and_held_out_samples():
    lens, D = scene(70)
    O = D["tracks"]
    O[:60, :, 0] = 20 + np.linspace(0, 4, 24)
    O[60:, :, 0] += 150
    hold = np.zeros(O.shape[:2], bool)
    hold[:, 0] = True
    O[:60, 0, 0] = 500

    class Deep:
        D = True
        f = np.array([1, 12, 20])

        def raw(self, i, uv):
            return np.where(uv[:, 0] < 100, .5, 5.)

    C = S.camera_background(D, lens, Deep(), hold)
    assert np.isnan(C["tracks"][:60]).all()
    np.testing.assert_equal(C["tracks"][60:], O[60:])


def test_camera_does_not_discard_only_visible_points_or_cross_cuts():
    lens, D = scene()
    lens.cuts = [12]
    D["tracks"][60:, :12] = np.nan
    C = S.camera_background(D, lens, None)
    assert np.isfinite(C["tracks"][:60, :12]).all()
    assert np.isnan(C["tracks"][:60, 12:]).all()


def test_collapsed_tracks_do_not_throw_or_emit_invalid_zoom():
    lens, D = scene()
    D["tracks"][:] = 20
    c = S.solve_camera(D, lens)
    assert np.isfinite(c["zoom"]).all()


def test_large_unproven_zoom_requires_common_background():
    z = np.linspace(1., .77, 100)
    e = np.ones(100)
    assert S.prefer_fixed_zoom(z, e, e*1.05)
    assert not S.prefer_fixed_zoom(z, e, e*2)
    assert not S.prefer_fixed_zoom(z, e, np.r_[e[:80], np.full(20,np.nan)])
    assert not S.prefer_fixed_zoom(z, e, np.r_[e[:80], e[:20]*3])


def test_scale_challenge_requires_coherent_background_in_one_shot():
    rng = np.random.default_rng(93)
    points = rng.uniform(-300, 300, (100, 1, 2))
    scale = np.linspace(1., 1.5, 9)[None, :, None]
    drift = np.arange(9)[None, :, None] * np.array([9., -4.])
    shots = np.zeros(9)
    moving = points * scale + drift
    assert S.coherent_scale_change(moving, shots)
    assert S.coherent_scale_change(moving[:, ::-1], shots)
    assert not S.coherent_scale_change(points + drift, shots)
    assert not S.coherent_scale_change(moving, np.arange(9) >= 4)
    assert not S.coherent_scale_change(moving[:23], shots)
    moving[:80, -1] = np.nan
    assert not S.coherent_scale_change(moving, shots)

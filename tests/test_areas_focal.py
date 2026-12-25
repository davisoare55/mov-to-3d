"""A prova da lente: acha a focal errada e não mexe na certa."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/mov_to_3d_engine"))
import areas_solve as S


def scene(true):
    rng = np.random.default_rng(1)
    n, size = 120, (1080, 1920)
    X = np.c_[rng.uniform(-2, 2, 260), rng.uniform(-3, 3, 260), rng.uniform(3, 9, 260)]
    s = np.linspace(0, 1, n)
    R = S.rodrigues(np.c_[.15 * np.sin(3 * s), .5 * s, .05 * s])
    t = np.c_[-1.6 * s, .4 * np.sin(4 * s), .8 * s]
    P = np.einsum("tij,pj->pti", R, X) + t
    O = P[..., :2] / P[..., 2:] * true + np.array(size) / 2 + rng.normal(size=(260, n, 2)) * .2
    O[((O < 0) | (O > size)).any(-1) | (P[..., 2] < .2)] = np.nan
    f = np.arange(0, n, 6)
    E = np.concatenate([R, t[..., None]], 2)[f]
    lens = S.Lens(size, 1000.)
    depth = S.Depth(dict(depth_frames=f, depth=np.full((len(f), 32, 18), 6.), depth_E=E), lens, n)
    return dict(tracks=O, cls=np.zeros(260, int), size=size, n=n), depth


def test_prova_da_lente():
    for true in (780., 1000.):
        D, depth = scene(true)
        found = S.proven_focal(D, S.Lens(D["size"], 1000.), depth, log=lambda *_: None)
        if true == 1000.:
            assert found is None
        else:
            assert abs(found / true - 1) < .06
    assert S.proven_focal(D, S.Lens(D["size"], 1000.), None) is None

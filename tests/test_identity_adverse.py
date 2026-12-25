"""Identidades em máscaras sintéticas, sem carregar modelos."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mov_to_3d_engine"))
from areas_solve import Lens, world_objects


def track(rows, *, cuts=(), tracks=None, thumbs=True, limit=8):
    # f, x, estilo, largura, brilho
    size = np.array([128, 64])
    n = max(r[0] for r in rows) + 1
    images = np.zeros((n, 64, 128, 3), np.uint8)
    objects, masks = [], []
    for f, x, style, side, shift in rows:
        m = np.zeros((64, 128), np.uint8)
        m[10:10+side, x:x+side] = 1
        images[f, m > 0] = 50 + shift
        if style == 'v':
            images[f, 10:10+side, x:x+side//2] = 180 + shift
        if style == 'h':
            images[f, 10:10+side//2, x:x+side] = 180 + shift
        objects.append([f, 0, .95, x, 10, x+side, 10+side])
        masks.append(np.packbits(m))
    d = dict(shape=size[::-1], frames=np.arange(n), obj=np.array(objects), obj_masks=masks)
    if thumbs:
        d["thumbs"] = images
    lens = Lens(size)
    lens.cuts = cuts
    if tracks is None:
        tracks = np.zeros((0, n, 2))
    return world_objects(dict(size=size, tracks=tracks, n=n), dict(names=[("cup", d)]), lens, most=limit)


def test_reentry_other_position_scale_exposure():
    groups, _ = track([(0, 4, 'v', 20, 0), (2, 80, 'v', 30, 40)])
    assert len(groups) == 1
    assert [a["associacao"] for a in groups[0]] == ["nova", "aparencia"]


def test_identical_candidates_no_arbitrary_winner():
    for rows in [[(0, 4, 'v', 20, 0), (0, 70, 'v', 20, 0), (2, 40, 'v', 20, 0)],
                 [(0, 4, 'v', 20, 0), (2, 40, 'v', 20, 0), (2, 70, 'v', 20, 0)]]:
        groups, _ = track(rows)
        assert len(groups) == 3
        assert groups[-1][0]["associacao"] == "ambigua"


def test_crossing_uses_appearance_instead_of_nearest_position():
    groups, _ = track([(0, 4, 'v', 20, 0), (0, 80, 'h', 20, 0),
                       (1, 4, 'h', 20, 0), (1, 80, 'v', 20, 0)])
    assert sorted([(g[0]["box"][0], g[-1]["box"][0]) for g in groups]) == [(4, 80), (80, 4)]


def test_tracks_override_identical_appearance():
    left = np.array([[10+i, 18] for i in range(6)])
    right = left + [76, 0]
    tr = np.stack([np.vstack((left, right)), np.vstack((right, left))], 1)
    groups, _ = track([(0, 4, 'v', 20, 0), (0, 80, 'v', 20, 0),
                       (1, 4, 'v', 20, 0), (1, 80, 'v', 20, 0)], tracks=tr)
    assert all(len(g) == 2 and g[1]["associacao"] == "pontos" and g[0]["box"][0] != g[1]["box"][0] for g in groups)


def test_no_return_without_texture_or_after_cut():
    rows = [(0, 4, 'v', 20, 0), (2, 4, 'v', 20, 0)]
    assert len(track(rows, cuts=(1,))[0]) == 2
    assert len(track(rows, thumbs=False)[0]) == 2
    assert len(track([(0, 4, '', 20, 0), (2, 4, '', 20, 0)])[0]) == 2
    assert len(track([(0, 4, 'v', 20, 0), (2, 4, 'h', 20, 0)])[0]) == 2


def test_legacy_cache_and_limit():
    groups, extra = track([(0, 4, '', 20, 0), (1, 5, '', 20, 0),
                           (3, 80, '', 10, 0)], thumbs=False, limit=1)
    assert len(groups) == extra == 1
    assert groups[0][-1]["associacao"] == "sobreposicao"


def test_crossing_without_evidence_stays_ambiguous():
    groups, _ = track([(0, 4, '', 20, 0), (0, 80, '', 20, 0),
                       (1, 4, '', 20, 0), (1, 80, '', 20, 0)])
    assert len(groups) == 4
    assert all(g[0]["associacao"] == "ambigua" for g in groups[2:])


def test_long_return_requires_reverse_consistency():
    from areas_identity import dense_returns
    import pytest
    m=np.zeros((60,100),bool)
    m[10:40,10:30]=True
    target=np.roll(m,50,axis=1)
    f=np.full((60,100,3),[50.,0.,1.])
    r=np.full_like(f,[-50.,0.,1.])
    def run(reverse,targets=(target,),cuts=()):
        return dense_returns(0,65,[m],targets,f,reverse,cuts)
    assert run(r)[0]["apoio"]==1.
    assert not run(f)
    assert not run(r,[target,target])
    assert not run(r,cuts=[30])
    assert not run(r*0)
    with pytest.raises(ValueError):
        run(r[:5])
    f[:]=np.nan
    assert not run(r)

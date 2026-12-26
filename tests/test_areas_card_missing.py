from types import SimpleNamespace
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mov_to_3d_engine"))
from areas_card import Edges


def test_missing_mask_is_excluded_and_finite():
    mask = np.zeros((2, 64, 64), np.uint8)
    mask[1, 12:50, 12:50] = 1
    edges = Edges(mask, 1., None, SimpleNamespace(c=np.array([32., 32.])))
    with np.errstate(all="raise"):
        distance, gradient, ok = edges.read(np.full((2, 1, 2), 32.), np.arange(2))
    assert np.isfinite(distance).all() and np.isfinite(gradient).all()
    assert ok.tolist() == [[False], [True]]


def test_partial_depth_requires_isolated_shrink_and_same_shot():
    from areas_polish import partial_depth
    for shots, width, expected in [([0,0,0], 5, 4), ([0,1,1], 5, 8), ([0,0,0], 10, 8)]:
        a = dict(tipo="objeto", estado=["medida"]*3, mundo=dict(centro=[[1,0,4],[2,0,8],[1,0,4]]),
                 caixas=[[i,0,0,w,w] for i,w in enumerate([10,width,10])])
        partial_depth(dict(areas=dict(obj=a), mundo=dict(tomada=shots, origem_camera=[[0,0,0]]*3)))
        x, _, z = a["mundo"]["centro"][1]
        assert z == expected and x/z == .25


def test_partial_burst_respects_absence_and_real_motion():
    from areas_polish import partial_depth
    for missing, last, expected in [(False, 4, 4), (True, 4, 7), (False, 7, 7)]:
        a = dict(tipo="objeto", estado=["medida"]*9,
                 caixas=np.array([[i,0,0,w,w] for i,w in enumerate([10]*3+[7,9,7]+[10]*3)]),
                 mundo=dict(centro=[[0,0,z] for z in [4]*3+[7,5,7]+[last]*3]))
        if missing:
            a["estado"][4] = "ausente"
        partial_depth(dict(areas=dict(obj=a), mundo=dict(tomada=[0]*9, origem_camera=[[0,0,0]]*9)))
        assert a["mundo"]["centro"][3][2] == expected

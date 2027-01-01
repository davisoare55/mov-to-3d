"""Contracts recovered from the pre-MOV.3D Track Anything tests.

Keep the behavior of the old lens cache, visibility gate, independent zoom
check and per-shot skeleton anchor when changing the automatic route. The
edge-fit and watertight rigid-mesh contracts now live in
test_areas_rigid_geometry; test_areas_learn checks both CPU and Metal.
"""
import numpy as np
import pytest
import areas_solve as S
import areas_splats as A



@pytest.mark.parametrize("answer", [120., None])
def test_focal_cache_tracks_and_recovery(tmp_path, monkeypatch, answer):
    from types import SimpleNamespace
    import areas
    import areas_solve
    calls = []
    def solve(*args, **kwargs):
        calls.append(1)
        return answer
    monkeypatch.setattr(areas_solve, "proven_focal", solve)
    bg = dict(n=3, tracks=np.zeros((3, 2, 2)), cls=np.zeros(2), size=(80, 60))
    lens = SimpleNamespace(f=100., c=np.array([40., 30.]), cuts=[])
    depth = SimpleNamespace(E=np.ones(3))
    def run(cache):
        assert areas.focal_once(bg, lens, depth, cache) == answer
    run(tmp_path)
    run(tmp_path)
    assert len(calls) == 1
    next(tmp_path.glob("focal-*.npz")).write_bytes(b"PK")
    run(tmp_path)
    bg["tracks"][0, 0, 0] += 1
    run(tmp_path)
    run(None)
    assert len(calls) == 4


def test_zoom_gap_requires_agreement_and_stays_in_shot():
    frames = np.arange(30)
    walk = dict(estado=["medida"]*5 + ["estimada"]*20 + ["medida"]*5,
                zoom=np.linspace(1., .6, 30))
    spin = dict(zoom=np.linspace(1., 2.5, 30))
    assert S.conflicting_zoom(walk, spin, spin, frames)
    assert not S.conflicting_zoom(walk, spin, walk, frames)
    assert not S.conflicting_zoom(walk, spin, spin, frames[:18])
    assert not S.conflicting_zoom(walk, spin, spin, frames[18:])
    assert not S.conflicting_zoom(dict(walk, zoom=spin["zoom"]), spin, spin, frames)
    assert not S.conflicting_zoom(dict(walk, estado=["medida"]*30), spin, spin, frames)


def test_zoom_refinement_needs_independent_gain(monkeypatch):
    data = dict(tracks=np.ones((8, 10, 2)), cls=np.full(8, S.FUNDO))
    hold = np.ones((8, 10), bool)
    spin = dict(R=np.tile(np.eye(3), (10, 1, 1)), zoom=np.ones(10),
                estado=["estimada"]*10, d=np.zeros((8, 10)))
    spin["d"][0, 1:] = 15
    spin["d"][1, 2:] = 15
    blind = dict(spin, guardado=np.ones(80))
    def run(error, scale=1., measured=10):
        def fit(d, lens, reserved, **kwargs):
            assert np.isfinite(d["tracks"][0]).all()
            assert np.isnan(d["tracks"][1, 2:]).all()
            if reserved is not None:
                return dict(blind, guardado=error)
            return dict(spin, zoom=np.full(10, scale), estado=["medida"]*measured)
        monkeypatch.setattr(S, "solve_camera", fit)
        return S.refine_zoom_background(data, None, spin, blind, hold)
    assert run(np.full(80, .7))["validacao_zoom_px"] == [1., .7]
    assert run(np.full(80, .99)) is spin
    assert run(np.r_[np.full(79, .5), np.nan]) is spin
    assert run(np.full(80, .5), scale=2.) is spin
    assert run(np.full(80, .5), measured=0) is spin


def test_skeleton_anchor_is_local_and_requires_measurements():
    d = dict(primeiro_quadro=0, mundo=dict(tomada=[0, 1, 1], focal_px=[100]*3,
             origem_camera=[[0,0,1]]*3, rotacao_camera=[np.eye(3)]*3),
             areas=dict(Camera={}, Cenario={}, Corpo=dict(inicio=1, estado=["medida", "estimada"],
             pontos2d=[[[5,6]]*10]*2, mundo=dict(pontos3d=[[[0,0,4]]*10]*2))))
    assert "pessoa" not in A.segment(d, 0, 1)
    anchor = A.segment(d, 1, 3)["pessoa"]
    assert anchor["quadros"] == [0] and anchor["meio"] == [3.]
    d["areas"]["Corpo"]["visivel"] = [[0]*10]*2
    assert "pessoa" not in A.segment(d, 1, 3)


def test_organic_points_and_saved_shape():
    from areas_target import organic_track
    from areas_solve import Lens
    from areas_place import bake_solids
    lens=Lens((200,300),200)
    points=np.full((8,5,2),50.)
    points[1,2]=np.nan
    cat=organic_track(dict(centro=np.zeros((5,3)),tipo="objeto",nome="cat"),lens,points,
                       np.ones((8,5)),np.ones(5),np.ones(5,bool))
    assert cat["movimento"]=="organico" and not cat["visivel"][2,1]
    box=dict(tipo="objeto",nome="tool",movimento="rigido",recorte={"parte":"m0"},
             pontos=np.random.default_rng(6).normal(size=(90,3)).tolist())
    data=dict(areas=dict(cat=cat,box=box))
    bake_solids(data)
    assert "geometria" not in cat and box["geometria"]["metodo"]=="envoltoria_3d_do_recorte"
    assert all(len(face)==3 for face in box["geometria"]["faces"])

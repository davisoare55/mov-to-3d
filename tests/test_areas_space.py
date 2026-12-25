import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mov_to_3d_engine"))
from areas_space import space
from areas import save


def fixture():
    R = np.array([np.eye(3), [[0,-1,0],[1,0,0],[0,0,1]]])
    return dict(quadros=2, tamanho=[100,200], focal_px=80, fps=25, primeiro_quadro=10,
                cortes=[1], areas=dict(Camera=dict(tipo="camera", R=R, t=[[0,0,0],[1,2,0]],
                      zoom=[1,2], estado=["medida"]*2),
                    Mao=dict(tipo="mao", inicio=1, pontos3d=[[[3,4,5]]], estado=["medida"]),
                    Plano=dict(tipo="superficie", R=R, t=[[0,0,1],[3,4,5]], estado=["medida"]*2)))


def test_inverse_zoom_and_offset(tmp_path):
    r = space(fixture(), dict(repeated=[False,True]))
    a = r["areas"]
    np.testing.assert_allclose(a["Mao"]["mundo"]["pontos3d"][0,0], [2,-2,10])
    np.testing.assert_allclose(a["Plano"]["mundo"]["origem"][1], [2,-2,10])
    assert a["Mao"]["estado"] == ["estimada"]
    p = tmp_path/"test.json"
    save(r,p)
    d = json.loads(p.read_text())
    assert d["tempo"]["medido"] == [False,False]
    assert d["mundo"]["tomada"] == [0,1]


def test_bad_zoom():
    r = fixture()
    r["areas"]["Camera"]["zoom"][1] = 0
    with pytest.raises(ValueError):
        space(r, {})


def test_local():
    r = fixture()
    del r["areas"]["Camera"]
    assert space(r, {})["mundo"]["referencial"] == "camera local"


def test_mirror_mask_does_not_leak_across_cut():
    from areas_space import static_only
    d = dict(n=4, tracks=np.zeros((3,4,2)), size=np.array([4,4]), cls=np.array([0,0,1]))
    d["tracks"][1] = 3
    mask = np.zeros((4,4),np.uint8)
    mask[0,0]=1
    w = dict(names=[("mirror",dict(shape=[4,4],obj=[[0,0,.9]],obj_masks=[np.packbits(mask)],frames=[1]))])
    out = static_only(d,w,[2],[])
    assert np.isnan(out["tracks"][0,:2]).all()
    assert np.isfinite(out["tracks"][0,2:]).all()
    assert np.isfinite(out["tracks"][1:]).all() and np.isfinite(d["tracks"]).all()


def test_place_return_requires_static_support():
    from areas_space import revisits
    a,b = np.random.default_rng(6).integers(0,255,(2,220,320),dtype=np.uint8)
    data = dict(place_frames=[0,10,20],place_gray=[a,b,np.roll(a,5,1)],place_mask=np.full((3,220,320),255,np.uint8))
    assert [h["quadros"] for h in revisits(data,[8,18])] == [[0,20]]
    data["place_mask"][2]=0
    assert not revisits(data,[8,18])


def test_blank_point_without_tracks():
    import areas_solve as S
    l=S.Lens([100,100])
    l.cuts=[4]
    p=S.solve_point(dict(n=8, size=[100,100],tracks=np.empty((0,8,2)),cls=np.empty(0,int)),l,[(1,33,27)])
    assert p["estado"] == ["estimada","marcada","estimada","estimada"]+["ausente"]*4
    np.testing.assert_allclose(p["pontos2d"][0],[33,27])


def test_scale_ignores_absent_face_and_zero_depth():
    import areas_solve as S
    l=S.Lens([100,100])
    l.cuts=[2]
    face=dict(vertices=np.zeros((468,3)),t=np.array([[0,0,2.]]*4),R=np.stack([np.eye(3)]*4),
              estado=["medida","estimada","ausente","ausente"])
    w=dict(depth_frames=np.arange(4),depth=np.stack([np.full((4,4),z) for z in (4,8,0,0)]))
    depth=S.Depth(w,l,4,face)
    np.testing.assert_allclose(depth.scale,[.5,.5,1,1])
    assert np.isnan(depth.along(np.full((1,4,2),50.))[0,2:]).all()


def test_cloud_does_not_leak_across_cut():
    import areas_solve as S
    lens = S.Lens([100, 100], 80)
    lens.cuts = [6]
    tracks = np.zeros((3, 12, 2))
    tracks[0, 6:] = tracks[1, :6] = np.nan
    d = dict(n=12, tracks=tracks, cls=np.full(3, S.FUNDO))
    cam = dict(t=True, X=np.eye(3), d=np.zeros((3, 12)))
    a = S.solve_scene(d, lens, cam, None)
    assert a["tomada_por_ponto"].tolist() == [0, 1]
    np.testing.assert_allclose(a["pontos"], np.eye(3)[:2])
    cam["X"][1, 2] = np.nan
    assert S.solve_scene(d, lens, cam, None)["estado"] == ["medida"]*6 + ["ausente"]*6


def test_reference_plane_world_coordinates():
    r = fixture()
    r["areas"]["Plano"]["vertices"] = [[0,0,0],[1,0,0],[1,1,0],[0,1,0]]
    planes = space(r, dict(black=[True,False]))["mundo"]["planos_origem"]
    assert len(planes) == 1 and planes[0]["tomada"] == 1
    np.testing.assert_allclose(planes[0]["vertices"][0], [2,-2,10])
    r = fixture()
    r["areas"]["Plano"]["vertices"] = [[0,0,0]]*4
    assert space(r, {})["mundo"]["planos_origem"] == []


def test_surface_stops_at_cut():
    import areas_solve as S
    lens = S.Lens([320,240], 300)
    lens.cuts = [10]
    xy = np.mgrid[80:180:10,60:160:10].reshape(2,-1).T
    tracks = np.repeat(xy[:,None,:],20,axis=1).astype(float)
    d = dict(tracks=tracks, cls=np.full(len(xy), S.FUNDO))
    a = S.solve_surface(d, lens, 2, [70,50,120,120])
    assert a["estado"][2] == "medida"
    assert a["estado"][10:] == ["ausente"]*10
    assert np.isnan(a["obs"][:,10:]).all()

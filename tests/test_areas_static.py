import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mov_to_3d_engine"))
from areas_static import classify

SQUARE = np.array([[-.2, -.1, 2], [.2, -.1, 2.1], [.2, .1, 2.1], [-.2, .1, 2.]])


def scene(move=0., walk=.3, wrong_depth=1., noise=.3, n=40):
    """Câmera andando em X. A marca é lida na profundidade errada, como no motor."""
    rng = np.random.default_rng(1)
    C = np.c_[np.linspace(0, walk, n), np.zeros((n, 2))]
    W = SQUARE[None] + np.linspace(0, 1, n)[:, None, None] * [0, move, 0]
    q = W - C[:, None]
    uv = q[..., :2] / q[..., 2:] * 1000 + rng.normal(0, noise, (n, 4, 2))
    P = np.concatenate([uv / 1000, np.ones((n, 4, 1))], -1) * q[..., 2:] * wrong_depth
    areas = dict(Camera=dict(tipo="camera"))
    for j in range(4):
        areas[f"Ponto_{j}"] = dict(tipo="ponto", centro=P[:, j], estado=["medida"] * n)
    return dict(tamanho=[1920, 1080], focal_px=1000, quadros=n, areas=areas, mundo=dict(
        origem_camera=C, rotacao_camera=np.tile(np.eye(3), (n, 1, 1)), focal_px=np.full(n, 1000.), tomada=np.zeros(n, int)))


def states(r):
    return {a["fixo"][0]["estado"] for a in r["areas"].values() if "fixo" in a}


def test_fixed_recovers_position_despite_wrong_depth():
    r = classify(scene(wrong_depth=.7))
    assert states(r) == {"fixo"}
    X = np.array([r["areas"][f"Ponto_{j}"]["fixo"][0]["vertices"][0] for j in range(4)])
    assert np.abs(X - SQUARE).max() < .02


def test_moving_object_is_not_fixed():
    assert states(classify(scene(move=.3))) == {"movel"}


def test_still_camera_is_undefined():
    assert states(classify(scene(walk=0.))) == {"indefinido"}


def test_surface_has_one_flat_pose_and_keeps_measurement():
    r = scene(noise=0)
    C = r["mundo"]["origem_camera"]
    R, t = np.tile(np.eye(3), (40, 1, 1)), -C
    r["areas"]["Superficie_1"] = dict(tipo="superficie", vertices=SQUARE, R=R, t=t, estado=["medida"] * 40)
    row = classify(r)["areas"]["Superficie_1"]["fixo"][0]
    assert row["estado"] == "fixo"
    np.testing.assert_allclose(row["vertices"], SQUARE, atol=1e-6)
    assert r["areas"]["Superficie_1"]["t"] is t


def test_shots_are_decided_separately():
    r = scene(n=40)
    r["mundo"]["tomada"][20:] = 1
    r["areas"]["Ponto_0"]["centro"][20:, 1] += np.linspace(0, .5, 20)
    assert [x["estado"] for x in classify(r)["areas"]["Ponto_0"]["fixo"]] == ["fixo", "movel"]


def test_moving_faster_than_camera_is_moving():
    """Anda na mesma direção da câmera e mais rápido: o ponto parado cairia atrás dela."""
    r = scene(noise=.05)
    for j in range(4):
        r["areas"][f"Ponto_{j}"]["centro"][:, 0] += np.linspace(0, .9, 40)
    out = classify(r)
    assert states(out) == {"movel"}
    assert all("vertices" not in a["fixo"][0] for a in out["areas"].values() if "fixo" in a)


def test_object_attached_and_walking_and_override():
    from areas_static import apply_fixed
    d=scene()
    C=d["mundo"]["origem_camera"]
    for name,move in [("preso",0.),("anda",.15)]:
        t=-C.copy()
        t[:,1]+=np.linspace(0,move,len(C))
        R=d["mundo"]["rotacao_camera"].copy()
        d["areas"][name]=dict(tipo="objeto",pontos=SQUARE,R=R,t=t,estado=["medida"]*40,
                              mundo=dict(base=R.copy(),origem=t.copy()))
    a=classify(d)["areas"]
    assert a["preso"]["fixo"][0]["estado"]=="fixo"
    assert a["anda"]["fixo"][0]["estado"]=="movel"
    apply_fixed(d)
    assert np.ptp(a["preso"]["mundo"]["origem"],axis=0).max()==0
    classify(d,{"preso":"movel","anda":"fixo"})
    assert a["preso"]["fixo"][0]["estado"]=="movel"
    assert a["anda"]["fixo"][0]["automatico"]=="movel"
    assert a["anda"]["fixo"][0]["estado"]=="fixo"


def test_independent_camera_support():
    from areas_static import anchor_camera
    from areas_sensor import FUNDO
    for bias in (0.,.003):
        d=scene(noise=0)
        C=d["mundo"]["origem_camera"]
        X=np.tile([1.,0.,3.],(100,1))
        q=X[:,None]-C
        obs=q[:,:,:2]/q[:,:,2:]*1000+[960,540]
        d["areas"]["wall"]=dict(tipo="superficie",R=d["mundo"]["rotacao_camera"],t=-C,
            vertices=SQUARE,estado=["medida"]*40,fixo=[dict(tomada=0,estado="fixo",vertices=SQUARE)])
        C[1:,0]+=bias
        d["areas"]["Camera"].update(X=X,t=-C,teste_px=1.)
        bg=dict(cls=np.full(len(X),FUNDO),tracks=obs)
        assert anchor_camera(d,bg)==bool(bias)
        bg["tracks"][:]=[960,540]
        assert not anchor_camera(d,bg)


def test_depth_correction_relative_to_moving_camera():
    from areas_static import calibrate
    d=scene()
    C=d["mundo"]["origem_camera"]
    d["areas"]["Cenario"]=dict(tipo="cenario",pontos=np.tile([1.,0.,3.],(32,1)))
    class Depth:
        f=np.arange(8)
        def raw(self,i,uv):
            return np.where(uv[:,0]>1100,3.,2.)
    for kind,key in [("rosto","origem"),("corpo","pontos3d"),("mao","pontos3d"),("objeto","pontos_vivos")]:
        p=C+[0.,0.,1.]
        d["areas"][kind]=dict(tipo=kind,mundo={key:p if kind=="rosto" else p[:,None]},estado=["medida"]*40)
    calibrate(d,Depth())
    for kind in ("rosto","corpo","mao","objeto"):
        a=d["areas"][kind]
        assert a["ajuste_cenario"][0]["aplicado"]
        np.testing.assert_allclose(next(iter(a["mundo"].values())).reshape(-1,3),C+[0.,0.,2.])


def test_surface_conflicting_with_background_and_static_override():
    d=scene()
    d["areas"]["Cenario"]=dict(tipo="cenario",pontos=np.tile([0.,0.,4.],(32,1)))
    d["areas"]["wall"]=dict(tipo="superficie",R=d["mundo"]["rotacao_camera"],t=-d["mundo"]["origem_camera"],
            vertices=SQUARE,estado=["medida"]*40)
    assert classify(d)["areas"]["wall"]["fixo"][0]["estado"]=="indefinido"
    row=classify(d,{"wall":"fixo"})["areas"]["wall"]["fixo"][0]
    assert np.isclose(np.median(row["vertices"][:,2]),4.)


def test_foot_support_respects_gaps_and_reprojection():
    from areas_static import refine_feet
    d=scene(walk=0.)
    P=np.zeros((40,33,3))
    P[:,:,2]=2
    P[:,0,1]=-1
    P[:,:,2]+=(.005*(-1.)**np.arange(40))[:,None]
    p=P.copy()
    vis=np.ones((40,33),int)
    vis[19:23]=0
    d["areas"]["body"]=a=dict(tipo="corpo",estado=["medida"]*40,visivel=vis,mundo=dict(pontos3d=P))
    d["mundo"]["alinhamento"]=[dict(estado="automatico",tomada=0,origem=np.zeros(3),rotacao=np.eye(3))]
    refine_feet(d)
    assert len(a["apoio_pes"])==2 and a["apoio_pes"][0]["aplicado"]
    np.testing.assert_allclose(P[19:23],p[19:23])
    np.testing.assert_allclose(P/P[:,:,2:],p/p[:,:,2:])


def test_negative_static_depth_has_reason():
    d=scene(noise=0)
    p=d["areas"]["Ponto_0"]["centro"]
    p[:,0]+=np.linspace(0,.9,len(p))
    row=classify(d)["areas"]["Ponto_0"]["fixo"][0]
    assert row["estado"]=="movel" and "atrás" in row["motivo"]
    assert row["teste_px"] is None


def test_reproject_after_camera_update():
    from areas_space import space
    from areas_static import calibrate
    d=scene(noise=0)
    d.update(primeiro_quadro=0,fps=30,cortes=[])
    cam=d["areas"]["Camera"]
    cam.update(R=d["mundo"]["rotacao_camera"],t=-d["mundo"]["origem_camera"],estado=["medida"]*40)
    d["areas"]["Cenario"]=dict(tipo="cenario",pontos=np.tile([1.,0.,3.],(32,1)))
    local=np.tile([[0.,0.,1.],[.025,.05,1.]],(40,1,1))
    local[:,:,1]+=np.arange(40)[:,None]*.001
    for kind,key in [("objeto","pontos_vivos"),("corpo","pontos3d"),("mao","pontos3d")]:
        d["areas"][kind]=dict(tipo=kind,estado=["medida"]*40,**{key:local.copy()})
    class Depth:
        f=np.arange(8)
        def raw(self,i,uv):
            return np.where(uv[:,0]>1100,3.,2.)
    for dy in (0.,.025):
        cam["t"][1:,1]=dy
        calibrate(space(d,{}),Depth())
        for kind,key in [("objeto","pontos_vivos"),("corpo","pontos3d"),("mao","pontos3d")]:
            a=d["areas"][kind]
            np.testing.assert_allclose(a["mundo"][key],2*local-cam["t"][:,None],atol=1e-9)
            np.testing.assert_array_equal(a[key],local)


def test_texture_validates_static_scene_and_rejects_motion():
    from areas_static import fixed_texture
    r = scene()
    w = r["mundo"]
    C, R, f = (w[k] for k in ("origem_camera", "rotacao_camera", "focal_px"))
    c = np.array([960., 540.])
    xyz = np.random.default_rng(22).uniform([-1, -1, 2], [1, 1, 4], (50, 3))
    q = xyz[:, None] - C
    tracks = q[..., :2] / q[..., 2:] * 1000 + c
    args = np.arange(40), C, R, f, c, 4
    assert fixed_texture(tracks, *args) is not None
    assert fixed_texture(tracks[:3], *args) is None
    assert fixed_texture(None, *args) is None
    tracks[:, 20:, 1] += 80
    assert fixed_texture(tracks, *args) is None

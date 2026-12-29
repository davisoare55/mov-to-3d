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


def test_scene_model_stationary_zoom_occlusion_pickup_and_cut():
    from types import SimpleNamespace
    from areas_static import static_target, apply_fixed
    from areas_space import space
    from areas_zoom import flat_rows, to_contract
    import cv2
    n=48
    lens=SimpleNamespace(c=np.array([160.,120.]),f=300.,cuts=[])
    camera=dict(tipo="camera",R=np.tile(np.eye(3),(n,1,1)),t=np.zeros((n,3)),
                zoom=np.linspace(.9,1.2,n),estado=["medida"]*n)
    camera["t"][:,0]=np.linspace(-.47,.47,n)
    grid=np.array([[x,y,2.] for x in (-.24,0,.24) for y in (-.5,0,.5)])
    p=grid[None]+camera["t"][:,None]
    uv=lens.c+p[:,:,:2]*lens.f*camera["zoom"][:,None,None]/p[:,:,2:]
    masks=np.zeros((n,240,320),np.uint8)
    for m,u in zip(masks,uv):
        cv2.fillConvexPoly(m,cv2.convexHull(u.astype(np.int32)),1)
    sizes=np.c_[masks.sum((1,2)),uv.mean(1),uv.min(1),uv.max(1)]
    visible=np.ones(n,bool)
    visible[16:21]=False
    uv[~visible]=np.nan
    masks[~visible]=0
    raw=dict(nome="cell phone",m=masks,escala=1.,tem=visible,medidas=sizes,
             trilhas=uv.transpose(1,0,2),recorte={},conferencia={})
    row=flat_rows([raw],camera["zoom"],lens.c)[0]
    from areas_static import local_anchors
    locks=local_anchors(raw,camera,lens)
    assert [(x["inicio"],x["fim"]) for x in locks]==[(0,n)]
    assert not local_anchors(raw,None,lens)
    assert not local_anchors(dict(raw,nome="hand"),camera,lens)
    lens.cuts=[21]
    assert all(x["inicio"]>=21 for x in local_anchors(raw,camera,lens))
    lens.cuts=[]
    fixed=static_target(raw,row,camera,lens)
    assert fixed and set(fixed["estado"])=={"estimada"}
    a=to_contract(fixed,camera["zoom"],lens.c)
    data=dict(quadros=n,fps=30,primeiro_quadro=0,cortes=[],focal_px=lens.f,
              tamanho=[320,240],areas={"Camera":camera,"Phone":a})
    apply_fixed(classify(space(data,{})))
    assert a["fixo"][0]["estado"]=="fixo"
    np.testing.assert_allclose(np.ptp(a["mundo"]["origem"],axis=0),0,atol=1e-8)
    lens.cuts=[21]
    assert static_target(raw,row,camera,lens) is None
    lens.cuts=[]
    assert static_target(raw,row,None,lens) is None
    raw["trilhas"][:,35:,1]+=65
    assert static_target(raw,row,camera,lens) is None
    assert not local_anchors(raw,camera,lens)


def test_anchor_rejects_contradictory_silhouettes_and_bridges_only_missing():
    from types import SimpleNamespace
    from areas_static import select_anchors
    n = 42
    camera = dict(R=np.tile(np.eye(3),(n,1,1)),t=np.zeros((n,3)))
    lens = SimpleNamespace(c=np.array([32.,32.]),f=20.,cuts=[])
    masks = np.zeros((n,64,64),np.uint8)
    masks[:,22:43,22:43] = 1
    masks[:5] = masks[16:19] = masks[30:32] = 0
    seen = np.ones(n,bool)
    seen[16:19] = False
    raw = dict(nome="phone",tem=seen,m=masks,escala=1.)
    v = np.array([[-1,-1,2],[1,-1,2],[1,1,2],[-1,1,2]],float)
    a = dict(inicio=0,fim=n,vertices=v,faces=[[0,1,2,3]])
    locks = select_anchors([a,dict(a,vertices=v+[2,0,0])],raw,camera,lens)
    assert [(x["inicio"],x["fim"]) for x in locks] == [(5,30),(32,42)]
    assert all(np.array_equal(x["vertices"],v) for x in locks)
    lens.cuts = [25]
    assert not select_anchors([a],raw,camera,lens)


def test_static_view_residual_keeps_world_vertices_and_stops_on_loss():
    from areas_static import _continue_static
    n=5
    v=np.array([[-1.,-1,2],[1,-1,2],[1,1,2],[-1,1,2]])
    a=dict(inicio=0,fim=3,vertices=v.copy(),faces=[[0,1,2,3]])
    C=np.zeros((n,3));C[3:,0]=.5
    masks=np.zeros((n,64,64),np.uint8)
    masks[:4,22:43,22:43]=1
    tracks=np.repeat(np.array([[x,y] for x in (23.,27.,32.,39.) for y in (23.,29.,39.)])[:,None],n,axis=1)
    raw=dict(trilhas=tracks,tem=np.ones(n,bool),m=masks,escala=1.)
    _continue_static([a],raw,C,np.tile(np.eye(3),(n,1,1)),np.full(n,20.),np.array([32.,32.]),0,n)
    assert a["fim"]==4 and set(a["vista_estimada"])=={"3"}
    assert np.array_equal(v,a["vertices"])
    np.testing.assert_allclose(a["vista_estimada"]["3"]-C[3],v,atol=1e-6)


def test_view_handoff_preserves_rigid_shape_and_respects_cut():
    from areas_static import ease_anchor_edges
    v=SQUARE.copy()
    run=dict(inicio=2,fim=12,vertices=v.tolist(),faces=[[0,1,2,3]])
    g=dict(vertices=v.tolist(),faces=run["faces"],R=[np.eye(3).tolist()]*12,t=[[.1,0,0]]*12)
    data=dict(mundo=dict(origem_camera=np.zeros((12,3)),rotacao_camera=g["R"]),
              areas=dict(item=dict(geometria=g,ancoras_locais=[run])),cortes=[2])
    ease_anchor_edges(data)
    assert not run["vista_estimada"]
    data["cortes"]=[]
    ease_anchor_edges(data)
    np.testing.assert_allclose(run["vista_estimada"]["2"],v+[.1,0,0],atol=1e-6)
    np.testing.assert_allclose(run["vertices"],v)
    for p in run["vista_estimada"].values():
        np.testing.assert_allclose(np.diff(p,axis=0),np.diff(v,axis=0),atol=1e-6)


def test_cropped_missing_extension_is_bounded():
    from areas_static import _edge_support
    n=20
    run=dict(inicio=0,fim=2,vertices=SQUARE+[6,0,0],faces=[[0,1,2,3]])
    raw=dict(m=np.zeros((n,64,64)),tem=np.zeros(n,bool),escala=1.)
    _edge_support(run,raw,np.zeros((n,3)),np.tile(np.eye(3),(n,1,1)),np.full(n,20.),np.array([32.,32.]),0,n,1,"fim")
    assert run["fim"]==10


def test_clipped_entry_respects_cut_and_keeps_observations(tmp_path):
    from areas_static import recover_entry
    masks=np.zeros((6,100,100),np.uint8)
    masks[:,30:71,70:]=1
    np.savez(tmp_path/'m.npz',m=np.packbits(masks.reshape(6,-1),axis=1))
    rotations=[np.eye(3).tolist()]*6
    g=dict(vertices=[[.4,-.4,2],[1.4,-.4,2],[1.4,.4,2],[.4,.4,2]],
           faces=[[0,1,2,3]],R=rotations,t=[[0,0,0]]*6,sem_suporte=[0,1,2])
    a=dict(geometria=g,recorte=dict(arquivo='m.npz',parte='m',lados=[100,100]),
           ancoras_locais=[dict(inicio=4,fim=6)])
    d=dict(areas=dict(obj=a),tamanho=[100,100],mundo=dict(origem_camera=[[0,0,0]]*6,
           rotacao_camera=rotations,focal_px=[100]*6,centro_px=[50,50],tomada=[0,1,1,1,1,1]))
    recover_entry(d,tmp_path)
    recover_entry(d,tmp_path)
    assert [(r['inicio'],r['fim']) for r in a['ancoras_locais']]==[(1,3),(4,6)]
    assert g['sem_suporte']==[0,1,2]


def test_rigid_view_refinement_preserves_world_and_cut(tmp_path):
    from areas_static import refine_anchor_views
    n=21
    v=[[x,y,z] for z in [2.,2.01] for x,y in [(-.5,-.4),(.5,-.4),(.5,.4),(-.5,.4)]]
    run=dict(inicio=0,fim=n,vertices=v,faces=[[0,1,2,3],[4,5,6,7]])
    a=dict(recorte=dict(arquivo='m.npz',parte='m',lados=[200,200]),ancoras_locais=[run])
    data=dict(tamanho=[200,200],areas=dict(phone=a),cortes=[10],
              mundo=dict(origem_camera=[[0,0,0]]*n,rotacao_camera=[np.eye(3).tolist()]*n,
                         focal_px=[200]*n,centro_px=[100,100]))
    masks=np.zeros((n,200,200),np.uint8)
    masks[:,60:141,55:156]=1
    masks[8:13]=0
    np.savez(tmp_path/'m.npz',m=np.packbits(masks.reshape(n,-1),axis=1))
    refine_anchor_views(data,tmp_path)
    assert 'vista_estimada' not in run
    data['cortes']=[]
    refine_anchor_views(data,tmp_path)
    assert run['vista_estimada'] and all(str(i) not in run['vista_estimada'] for i in range(8,13))
    for p in run['vista_estimada'].values():
        assert np.allclose(np.linalg.norm(np.diff(p,axis=0),axis=1),np.linalg.norm(np.diff(v,axis=0),axis=1))
    assert run['vertices']==v


def test_laptop_depth_only_with_consistent_full_views(tmp_path):
    from areas_static import refine_anchor_views
    n = 20
    v = [[x,y,z] for xy in [[(-.5,-.4),(.5,-.4),(.5,0),(-.5,0)],
                            [(-.5,0),(.5,0),(.5,.5),(-.5,.5)]]
         for z in [2.,2.01] for x,y in xy]
    run = dict(inicio=0, fim=n, vertices=v, faces=[list(range(j,j+4)) for j in range(0,16,4)])
    a = dict(nome="laptop", recorte=dict(arquivo="m.npz",parte="m",lados=[200,200]), ancoras_locais=[run])
    data = dict(tamanho=[200,200], areas=dict(laptop=a),
                mundo=dict(origem_camera=[[0,0,0]]*n, rotacao_camera=[np.eye(3).tolist()]*n,
                           focal_px=[200]*n, centro_px=[100,100]))
    masks = np.zeros((n,200,200),np.uint8)
    masks[:,57:154,47:154] = 1
    masks[:6] = 0
    np.savez(tmp_path/"m.npz", m=np.packbits(masks.reshape(n,-1),axis=1))
    refine_anchor_views(data,tmp_path)
    views = run["vista_estimada"]
    assert not any(str(i) in views for i in range(6))
    assert np.mean(np.array(views["19"])[:,2]) < 2
    assert np.allclose(np.linalg.norm(np.diff(views["19"],axis=0),axis=1),
                       np.linalg.norm(np.diff(v,axis=0),axis=1))

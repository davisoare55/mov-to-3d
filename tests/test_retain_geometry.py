from copy import deepcopy

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from areas_place import bake_solids, fallback_solid, physical_rigid_pose, place
from areas_quality import audit
from areas_round import shared_axis
import export_after
import export_fusion


def scene(moving=False):
    n, start, end = 16, 5, 10
    R = np.repeat(np.eye(3)[None], n, axis=0)
    zoom = np.linspace(1., 1.15, n)
    Rc = np.zeros((n,3))
    contracted = R.copy()
    contracted[:,2] /= zoom[:,None]
    points, form = fallback_solid("can", .07, .14)
    cam = dict(tipo="camera",estado=["medida"]*n,R=R.tolist(),zoom=zoom.tolist())
    live = dict(tipo="objeto",nome="can",movimento="rigido",estado=["medida"]*n,origem_rotacao=["estampa"]*n,
                caixas=[[i,10,20,40,60] for i in range(n) if i<start or i>=end],
                R=contracted.tolist(),pontos=points.tolist(),forma_rigida=form,
                recuperacao=dict(modo="auto",eventos=[dict(estado="aceita",perda=start,retorno=end,referencia=3)]))
    areas = dict(Camera=cam,Can_1=live)
    t = np.zeros((n,3))
    t[:,2] = 1.6
    if not moving:
        Rc[start:end,0] = 1.9
        live["fixo"] = [dict(estado="fixo",vertices=(points + [0,0,1.6]).tolist(),
                             tomada=0,quadros_teste=9,teste_px=1.,teste_p90_px=1.5)]
    else:
        Rc[:,0] = np.arange(n)*.002
        t[:,0] = np.arange(n)*.007
        palm = t + [.04, .02, 0]
        palm[:,2] /= zoom
        areas["Hand_1"] = dict(tipo="objeto",nome="hand",movimento="rigido",estado=["medida"]*n,
                               origem_rotacao=["textura"]*n, R=contracted.tolist(),t=palm.tolist(),
                               caixas=[[i,30,20,60,90] for i in range(n)])
    cam["t"] = (-Rc).tolist()
    t[:,2] /= zoom
    t[start:end] = 0
    live["t"]=t.tolist()
    for i in range(start,end):
        live["estado"][i]="ausente"
        live["origem_rotacao"][i]="ligacao"
        live["R"][i]=np.zeros((3,3)).tolist()
    return dict(formato="mov-to-3d-areas/1",areas=areas,quadros=n,fps=30.,focal_px=900.,tamanho=[1280,720],primeiro_quadro=500,
                mundo=dict(tomada=[0]*n,origem_camera=Rc.tolist(),rotacao_camera=R.tolist(),focal_px=(900*zoom).tolist()))


@pytest.mark.parametrize("moving", [False,True])
def test_real_and_estimated_geometry_are_separate_in_image_and_world(moving):
    d = scene(moving)
    a = d["areas"]["Can_1"]
    original = deepcopy(a)
    bake_solids(d)
    assert {k:v for k,v in a.items() if k!="geometria"} == original
    q = a["validacao"] = audit(a)
    assert (q["medidos"],q["estimados"],q["retomados"],q["ausentes"]) == (10,5,1,0)
    assert q["apoio_mao" if moving else "fora_da_tela"] == 5
    baked=deepcopy(d)
    surface = place(d,retain_offscreen=False)["areas"]["Can_1"]
    world = place(d)["areas"]["Can_1"]
    assert world["estado"][5:10] == ["estimada"]*5
    assert world["estado"][10] == "recuperada"
    assert surface["estado"][5:10] == ["ausente"]*5
    r,t = physical_rigid_pose(world,np.array(d["areas"]["Camera"]["zoom"]))
    np.testing.assert_allclose(r, np.tile(np.eye(3), (16,1,1)), atol=1e-7)
    C = np.array(t) + d["mundo"]["origem_camera"]
    np.testing.assert_allclose(C[:,2],1.6,atol=1e-7)
    np.testing.assert_allclose(C[:,0], np.arange(16)*(.009 if moving else 0.),atol=1e-7)
    assert d == baked
    ae = export_after.scene(d, "clip.mov")
    track = next(k for k in ae["tracks"] if k["name"]=="Can_1")
    assert track["sampleFrames"] == list(range(16))
    assert track["states"][5:10] == ["estimada"]*5
    ids = next(frames for key,_,frames,_ in export_fusion.projections(d) if key=="Can_1")
    assert ids.tolist() == list(range(5))+list(range(10,16))
    continued = next(frames for key,_,frames,_ in export_fusion.projections(d, estimates=True)
                     if key.startswith("Can_1"))
    assert continued.tolist() == (list(range(16)) if moving else ids.tolist())
    assert d == baked


@pytest.mark.parametrize("change",["cut","shot","camera","off","manual","ambiguous","in_frame","moves","residual","end","short","no_consensus"])
def test_do_not_synthesize_unsupported_static_pose(change):
    d=scene()
    a=d["areas"]["Can_1"]
    row=a["fixo"][0]
    if change=="cut": d["cortes"]=[8]
    if change=="shot": d["mundo"]["tomada"][9:]=[1]*7
    if change=="camera": d["areas"]["Camera"]["estado"][6]="estimada"
    if change=="off": d["opcoes"]={"recuperacao":"off"}
    if change=="manual": row["forcado"]=True
    if change=="ambiguous": a["recuperacao"]["eventos"][0]["estado"]="sem_acordo"
    if change=="in_frame": d["mundo"]["origem_camera"][6]=[0.,0.,0.]
    if change=="moves": row["movel_desde"]=10
    if change=="residual": row["teste_px"]=float("nan")
    if change=="end": a["estado"][10:]=["ausente"]*6
    if change=="short": a["estado"][3]="estimada"
    if change=="no_consensus": row["quadros_teste"]=2
    bake_solids(d)
    assert all("quadros_fora" not in item for item in a["geometria"]["fixos"])
    assert place(d)["areas"]["Can_1"]["estado"][5:10]==["ausente"]*5


@pytest.mark.parametrize("change",["cut","off","source","contact","guess","unknown","swap","wrist","spin","scale","ambiguous","camera"])
def test_hand_is_a_hint_only_with_one_consistent_grip(change):
    d=scene(True)
    palm=d["areas"]["Hand_1"]
    a=d["areas"]["Can_1"]
    if change=="cut": d["cortes"]=[9]
    if change=="off": d["opcoes"]={"apoios":False}
    if change=="source": palm["origem_rotacao"][6]="ligacao"
    if change=="contact": palm["caixas"][4]=[4,100,100,200,200]
    if change=="guess": palm["estado"][9]="estimada"
    if change=="unknown": a["recuperacao"]["eventos"]=[]
    if change=="swap": d["areas"]["Hand_2"]=deepcopy(palm)
    if change=="wrist": palm["t"][8][0]+=3
    if change=="spin": palm["R"][6]=Rotation.from_euler("z",80,degrees=True).as_matrix().tolist()
    if change=="scale": a["fator_apoio"]=[1.]*8+[.2]*8
    if change=="ambiguous": a["t"][10][0]+=1.5
    if change=="camera": d["areas"]["Camera"]["estado"][6]="ausente"
    bake_solids(d)
    assert "apoio_mao" not in a["geometria"]
    assert place(d)["areas"]["Can_1"]["estado"][5:10]==["ausente"]*5


def test_camera_breaks_cylinder_tie_only_if_three_views_agree():
    camera = np.tile(np.eye(3), (3,1,1))
    t = np.zeros((3,3))
    t[:,0] = np.arange(3)*.1
    poses = t/.1+[0,0,5]
    wrong = (100.,0,Rotation.from_euler("x",39,degrees=True).as_matrix(),poses[0])
    options = [wrong]+[(99.,f,camera[f],poses[f]) for f in range(3)]
    assert shared_axis(options,camera,t,[]) is options[1]
    assert shared_axis(options,camera,t,[1]) is wrong
    assert shared_axis(options,camera,t*0,[]) is wrong
    assert shared_axis(options[:-1],camera,t,[]) is wrong

import copy

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from areas import clean
from areas_continuity import bridge_ball, bridge_marks
from areas_place import place
from areas_quality import audit


@pytest.mark.parametrize("kind", ["ponto","superficie"])
def test_fusion_preserves_estimate_choice_without_false_observations(kind):
    import export_fusion
    d, area, _, _ = marks(kind)
    d.update(formato="mov-to-3d-areas/1", primeiro_quadro=0)
    d["areas"]["Camera"]["zoom"] = d["mundo"]["focal_px"]/d["focal_px"]
    bridge_marks(d,area)
    area["validacao"] = audit(area)
    raw = clean(d)
    original = copy.deepcopy(raw)
    title, _, ids, uv = next(export_fusion.projections(raw, estimates=True))
    direct, _, seen, on_screen = next(export_fusion.projections(raw, estimates=False))
    assert title == "mark_with_estimates" and direct == "mark"
    assert ids.tolist() == list(range(16))
    assert seen.tolist() == list(range(5))+list(range(11,16))
    np.testing.assert_allclose(uv[seen],on_screen)
    assert raw == original


def scene(n=16):
    w = dict(tomada=np.zeros(n, int), centro_px=np.array([160., 120.]), focal_px=np.full(n,360.),
             rotacao_camera=np.tile(np.eye(3), (n,1,1)), origem_camera=np.zeros((n,3)))
    return dict(tamanho=[320,240], fps=24., focal_px=360., mundo=w, quadros=n, cortes=[],
                areas=dict(Camera=dict(tipo="camera", estado=["medida"]*n)))


def marks(kind):
    d = scene()
    w = d["mundo"]
    # A panning shot with simultaneous zoom and camera translation.
    n=d["quadros"]
    time=np.arange(n)
    w["rotacao_camera"]=Rotation.from_euler("y",.013*time[:,None]).as_matrix()
    w["origem_camera"][:,0]=.004*time
    zoom=np.linspace(.8,1.25,n)
    w["focal_px"] *= zoom
    xyz=np.c_[.003*time,.01*time,2+time*.002]
    r=Rotation.from_euler("z", 173+time[:,None], degrees=True).as_matrix()
    inv=w["rotacao_camera"].transpose(0,2,1)
    t=(inv@(xyz-w["origem_camera"])[...,None])[...,0]
    t[:,2]/=zoom
    rows=["textura"]*5+["ausente"]*6+["recuperada"]+["medida"]*4
    area=dict(tipo=kind,estado=rows,recuperacao=dict(metodo="textura_marcada",
              eventos=[dict(estado="aceita",retorno=11,pontos=25)]))
    t[5:11]=np.nan
    if kind=="ponto":
        area.update(pontos3d=t,pontos2d=t[:,:2])
    else:
        rot=inv@r
        rot[:,2]/=zoom[:,None]
        rot[5:11]=0.
        area.update(R=rot,t=t,vertices=np.eye(3),estado_2d=rows)
    d["areas"]["mark"]=area
    return d,area,xyz,r


@pytest.mark.parametrize("kind", ["ponto","superficie"])
def test_measured_marks_preserved_separately_from_3d_continuity(kind):
    d,area,xyz,r=marks(kind)
    original=clean(copy.deepcopy(area))
    bridge_marks(d,area)
    assert {k:v for k,v in clean(area).items() if k!="continuidade"}==original
    assert len(area["continuidade"])==6
    bridge_marks(d,area)
    report=audit(area)
    assert report["oclusao"]==report["estimados"]==report["observacoes_2d"]["ausentes"]==6
    assert report["medidos"]==9 and report["retornos"]==[11]
    image=place(clean(d),retain_offscreen=False)["areas"]["mark"]
    assert image["estado"][5:11]==["ausente"]*6
    out=place(clean(d))["areas"]["mark"]
    assert out["estado"][5:11]==["estimada"]*6
    p=np.array(out["t" if kind=="superficie" else "pontos3d"])
    w=d["mundo"]
    p[:,2]*=w["focal_px"]/360
    np.testing.assert_allclose((w["rotacao_camera"]@p[...,None])[...,0]+w["origem_camera"],xyz,atol=1e-7)
    if kind=="superficie":
        rot=np.array(out["R"])
        rot[:,2]*=w["focal_px"][:,None]/360
        np.testing.assert_allclose(w["rotacao_camera"]@rot,r,atol=1e-7)


@pytest.mark.parametrize("reason",["cut","wrong","ambiguous","missing-camera","disabled","unstable","invalid"])
def test_bad_mark_reentry_is_not_smoothed_over(reason):
    d,area,_,_=marks("ponto")
    if reason=="cut":d["cortes"]=[8]
    if reason=="wrong":area["pontos3d"][11:,0]+=1.
    if reason=="ambiguous":area["recuperacao"]["eventos"][0]["estado"]="sem_acordo"
    if reason=="missing-camera":d["areas"]["Camera"]["estado"][8]="ausente"
    if reason=="disabled":d["opcoes"]=dict(recuperacao="off")
    if reason=="unstable":area["estado"][4]="estimada"
    if reason=="invalid":area["pontos3d"][11,0]=np.nan
    bridge_marks(d,area)
    assert "continuidade" not in area


def example():
    d=scene()
    n=d["quadros"]
    masks=np.zeros((n,240,320),np.uint8)
    x=142+np.arange(n)*2
    body=np.tile(np.array([[105,50],[205,200]]),(n,1,1))
    for i in range(4,12):
        cv2.circle(masks[i],(int(x[i]),120),18,1,-1)
        masks[i,:110]=0
    masks[7:9]=0
    area=dict(tipo="objeto",forma_rigida="esfera",caixas=[],R=np.tile(np.eye(3),(n,1,1)),
              geometria=dict(raio=.1,quadros_ajustados=[0,1,2,3,12,13,14,15]),
              t=np.c_[(x-160)/180,np.zeros(n),np.full(n,2.)],erro_px=[.2]*n,
              estado=["detectada"]*4+["ausente"]*8+["detectada"]*4)
    area["t"][4:12]=0
    d["areas"].update(Ball=area,Body=dict(tipo="corpo",pontos2d=body,estado=["medida"]*n))
    return d,area,dict(m=masks,escala=1.)


def test_arc_constraints_bridge_occlusion_without_creating_image_observations():
    d,a,row=example()
    a["estado"][6]="detectada"
    a["t"][6]=[0.,0.,7.]
    a["geometria"]["quadros_ajustados"].append(6)
    bridge_ball(d,a,row)
    bridge_ball(d,a,row)
    report=audit(a)
    assert report["oclusao"]==8 and report["reaparecimentos"]==[12]
    assert report["residuos"]["deteccoes"]["amostras"]==7
    assert a["estado"][4:12]==["ausente"]*8
    assert len(a["geometria"]["ajustes_parciais"])==1
    out=place(clean(d))["areas"]["Ball"]
    assert out["estado"][4:12]==["estimada"]*8
    assert place(clean(d),retain_offscreen=False)["areas"]["Ball"]["estado"][4:12]==["ausente"]*8
    poses=np.array(out["t"])
    assert np.max(abs(np.diff(poses[:,0],2)))<.003
    np.testing.assert_allclose(poses[:,2],2.)


@pytest.mark.parametrize("reason",["cut","camera","no-arc","no-occluder","second-body","another-ball","no-return","real-fit"])
def test_sphere_cannot_bridge_without_support(reason):
    d,a,row=example()
    if reason=="cut":d["cortes"]=[7]
    if reason=="camera":d["areas"]["Camera"]["estado"][7]="estimada"
    if reason=="no-arc":row["m"][:]=0
    if reason=="no-occluder":d["areas"]["Body"]["pontos2d"]+=300
    if reason=="second-body":d["areas"]["other"]=d["areas"]["Body"]
    if reason=="another-ball":d["areas"]["other"]=copy.deepcopy(a)
    if reason=="no-return":a["estado"][12:]=["ausente"]*4
    if reason=="real-fit":
        a["estado"][7]="detectada"
        a["t"][7]=[0.,0.,2.]
    before=clean(copy.deepcopy(a))
    bridge_ball(d,a,row)
    assert clean(a)==before


@pytest.mark.parametrize('block', [None, 'cut','no-share','two-planes','different-point','edge','other-scale','invalid'])
def test_measured_plane_supports_a_point_only_after_two_sided_validation(block):
    d=scene(20)
    x=np.arange(20)
    p=np.c_[.005*x,.0005*(x-9)**2,np.ones(20)*2]
    f=p.copy()
    f[4:16]=np.nan
    mark=dict(tipo='ponto',estado=['textura']*4+['ausente']*12+['recuperada']+['textura']*3,
              pontos3d=f,recuperacao=dict(metodo="textura_marcada",eventos=[dict(retorno=16,estado='aceita',pontos=20)]))
    corners=np.array([[-1.,-1,0],[1.,-1,0],[1.,1,0],[-1.,1,0]])
    plane=dict(tipo='superficie',t=p.copy(),R=np.tile(np.eye(3),(20,1,1)),estado=['medida']*20,
               vertices=corners,recuperacao=dict(metodo="textura_marcada"))
    planes=[('plane',plane)]
    if block=='cut':d['cortes']=[10]
    if block=='two-planes':planes.append(('another',copy.deepcopy(plane)))
    if block=='no-share':planes=[]
    if block=='different-point':mark['pontos3d'][16:,0]+=.04
    if block=='other-scale':plane['t'][16:,2]*=2
    if block=='invalid':plane['estado'][10]='ausente'
    if block=='edge':corners[:,0]+=1.1
    bridge_marks(d,mark,planes=planes)
    if block:
        assert 'continuidade' not in mark
        return
    assert len(mark['continuidade'])==12
    assert all(v['apoio_superficie']=='plane' for v in mark['continuidade'])
    np.testing.assert_allclose([q['t'] for q in mark['continuidade']],p[4:16],atol=1e-9)
    assert np.isnan(mark['pontos3d'][4:16]).all()


def test_supported_head_joins_without_moving_evidence_or_crossing_a_cut():
    from areas_continuity import ease_anatomy
    degrees=np.array([172,173,-176,-175,176,177])
    pose=Rotation.from_euler('z',degrees[:,None],degrees=True).as_matrix()
    t=np.c_[np.arange(6)*.01,np.zeros(6),[1.98,1.99,2.1,2.1,2.02,2.03]]
    face=dict(tipo='rosto',R=pose.copy(),t=t.copy(),estado=['detectada']*2+['estimada']*2+['detectada']*2,
              apoio_cabeca=[2,3])
    separate=copy.deepcopy(face)
    ease_anatomy(separate,[2,4],500)
    assert clean(separate)==clean(face)
    ease_anatomy(face,[],500)
    measured=[0,1,4,5]
    np.testing.assert_array_equal(face['R'][measured],pose[measured])
    np.testing.assert_array_equal(face['t'][measured],t[measured])
    spin=lambda R:np.max(Rotation.from_matrix(R[:-1]@R[1:].transpose(0,2,1)).magnitude())
    assert spin(face['R'])<spin(pose)
    assert np.max(abs(np.diff(face['t'][:,2])))<np.max(abs(np.diff(t[:,2])))
    assert face['transicoes_estimadas']==[2,3]
    former=clean(face)
    ease_anatomy(face,[],500)
    assert clean(face)==former


@pytest.mark.parametrize("kind,joints",[('mao',21),('corpo',33)])
def test_anatomical_seams_keep_bones_and_leave_smooth_motion_alone(kind,joints):
    from areas_continuity import ease_anatomy
    xyz=np.zeros((8,joints,3))
    xyz[:,:,2]=2
    xyz[:,:,0]=np.linspace(-.08,.08,joints)+.01*np.arange(8)[:,None]
    states=['medida']*3+['estimada']*2+['medida']*3
    area=dict(tipo=kind,estado=states.copy(),pontos3d=xyz.copy(),inicio=2,pontos2d=xyz[:,:,:2]*250)
    initial=clean(area)
    ease_anatomy(area,[],500)
    assert clean(area)==initial
    area["pontos3d"][3:5,:,0]+=.018
    area["pontos2d"][3:5,:,0]+=.018*250
    p=area['pontos3d']
    visible=np.array(states)=='medida'
    ease_anatomy(area,[],500)
    np.testing.assert_equal(p[visible],xyz[visible])
    np.testing.assert_allclose(np.diff(p,axis=1),np.diff(xyz,axis=1),atol=1e-10)
    np.testing.assert_allclose(p[:,:,:2]*250,area["pontos2d"],atol=1e-8)
    assert np.max(abs(p-xyz))<.018
    assert area['estado']==states and area['transicoes_estimadas']==[5,6]

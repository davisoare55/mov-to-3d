"""Planar tracks are independent measurements, with optional relative coordinates."""
from copy import deepcopy
import json
import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import areas_planar as P
import areas_planar_track as T
import areas_panel_edges as E
import areas_panels as A

WH=(480,320)
Q=np.array([[76,54],[404,54],[404,266],[76,266]],float)
I=np.eye(3)
GRID=P.project(np.array(np.meshgrid(np.linspace(.09,.91,9),np.linspace(.1,.9,8))).reshape(2,-1).T,
               P.square(Q))
IDS=np.arange(len(GRID))
def doc(n=12):
    return dict(quadros=n,opcoes=dict(automatico=True,apoios=True),tamanho=list(WH),focal_px=410,
                areas={"Camera":dict(estado=['medida']*n,tipo='camera')},
                mundo=dict(focal_px=np.linspace(410,465,n).tolist(),tomada=[0]*n,
                           origem_camera=[[i/100,0,0] for i in range(n)],
                           rotacao_camera=[I.tolist() for _ in range(n)]))
def obs(q,v):
    src=P.project(GRID,P.square(q)@np.linalg.inv(P.square(Q)))
    return P.measure(q,src,P.project(src,P.square(v)@np.linalg.inv(P.square(q))),IDS,WH)

@pytest.mark.parametrize("bad",[Q[::-1],Q*0,Q[:2],Q*90,Q-[500,0],Q*np.nan,Q[[1,0,2,3]]])
def test_degenerate_quad(bad):
    assert not P.quad_ok(bad,WH)

def test_perspective_check_and_holdouts():
    H=np.array([[1,.05,-5],[.02,.99,3],[.0007,-.0002,1.]])
    y=P.project(GRID,H)
    y[::10]+=[33,16]
    item=P.measure(Q,GRID,y,IDS,WH)
    assert item and item.error<1e-3 and item.control.sum()==(IDS%5==2).sum()
    np.testing.assert_allclose(P.project(Q,item.H),P.project(Q,H),atol=1e-3)
    y[IDS%5==2]+=[24,0]
    assert P.measure(Q,GRID,y,IDS,WH) is None
    assert P.measure(Q,GRID,GRID,IDS*5,WH) is None
    assert P.measure(Q,GRID[:9],GRID[:9],IDS[:9],WH) is None
    assert P.measure(Q,GRID*.02,GRID*.02,IDS,WH) is None
    with pytest.raises(ValueError):P.project(Q,np.array([[1,0,0],[0,1,0],[0,1,-155]]))

def sample(cal,q=Q,origin=None,manual=False,skip=(),spin=.013):
    K=cal[0]
    points=P.rays(q,K[0])*3
    center=points.mean(0)
    measures={}
    for t,k in enumerate(K):
        if t in skip:continue
        r=Rotation.from_euler('y',t*spin).as_matrix()
        xyz=(points-center)@r.T+center+[.005*t,0,-.005*t]
        p=xyz@k.T
        measures[t]=obs(q,p[:,:2]/p[:,2:])
        assert measures[t] is not None
    poses,model=P.decompose(measures,K,0,q,3)
    assert len(poses)==len(measures)
    return A.Panel(A.Mark(0,q,origin,manual=manual),measures,poses,model,"relativa")


def test_relative_pose_and_missing_parent_do_not_change_rigidity():
    d=doc();cal=A.calibration(d,WH)
    a=sample(cal,origin="movel",manual=True,skip=(6,7))
    b=sample(cal,Q*.56+[100,55],"gaveta",True,skip=(2,3),spin=-.012)
    pa,ch=A.network([b,a],{"Plano_1"})
    assert pa.id!="Plano_1" and ch.parent==pa.id and ch.reason=="contencao_visual"
    out=A.as_area(ch,{pa.id:pa},cal)
    assert out["estado"][4]=="recuperada" and out["estado"][0]=="marcada"
    m=out['planar']
    assert m["relativo"][2] is m["relativo"][7] is None and m["mundo"][7] is not None
    assert m['homografias'][2] is None and m['controles'][3] is None
    for j,(r,c,p,uv,_) in ch.poses.items():
        assert m["controles"][j]>=3
        np.testing.assert_allclose(P.project(np.array(out["pontos2d"][0]),np.array(m["homografias"][j])),uv,atol=1e-4)
        record=np.array(out["R"][j]);shift=np.array(out['t'][j])
        np.testing.assert_allclose(np.array(out["vertices"])@record.T+shift,out["pontos3d"][j],atol=1e-7)
        record[2]*=cal[2][j];shift[2]*=cal[2][j]
        np.testing.assert_allclose(record,r,atol=1e-8)
        np.testing.assert_allclose(shift,c,atol=1e-8)
        np.testing.assert_allclose(m["mundo"][j]["t"],c+cal[4][j],atol=1e-8)
        if j in pa.poses:
            e=m["relativo"][j]
            R,x=pa.poses[j][:2]
            np.testing.assert_allclose(R@e["R"],r,atol=1e-8)
            np.testing.assert_allclose(R@e["t"]+x,c,atol=1e-8)
    assert not np.allclose(m["relativo"][0]["R"],m["relativo"][11]["R"])
    json.dumps(out,allow_nan=False)


def test_edge_sharing_requires_geometry_and_multiple_observations():
    cal=A.calibration(doc(),WH)
    x=Q*[.5,.8]+[38,32]
    l=sample(cal,x,spin=0);r=sample(cal,x+[164,0],spin=0)
    v=A.network([l,r],[])
    assert v[1].reason=="borda_compartilhada"
    assert A.seam(l,r,[0,1,2,3]) is None
    gap=sample(cal,x+[175,0],spin=0)
    assert A.seam(l,gap,list(range(12))) is None
    assert not A.rescale(gap,float("nan"),"teste")
    assert not A.rescale(gap,0,"teste")


def test_incompatible_labels_have_independent_poses():
    cal=A.calibration(doc(),WH)
    l=sample(cal,Q,'screen')
    r=sample(cal,Q*.61+[83,51],'paper')
    assert all(v.parent is None for v in A.network([l,r],[]))

def test_camera_cuts_and_rotation_integrity():
    d=doc()
    d["cortes"]=[4,4,9];d['mundo']['tomada']=[0]*6+[1]*6
    assert A.spans(d)==[(0,4),(4,6),(6,9),(9,12)]
    d["mundo"]["rotacao_camera"][1][1][1]=-1.
    d["areas"]["Camera"]["estado"][7]="estimada"
    assert np.nonzero(~A.calibration(d,WH)[-1])[0].tolist()==[1,7]
    d["areas"]["Camera"]["travada"]=True
    assert A.calibration(d,WH)[-1] is None
    with pytest.raises(ValueError):A.calibration(d,(480,700))
    d["mundo"]["focal_px"][2]=0
    with pytest.raises(ValueError):A.calibration(d,WH)

@pytest.mark.parametrize('condition',["off","no_floor","not_auto","already","locked"])
def test_disabled_and_locked_marks_are_immutable(monkeypatch,condition):
    d=doc()
    if condition=="off":d["opcoes"]["recuperacao"]="off"
    if condition=="no_floor":d["opcoes"]["apoios"]=False
    if condition in ("not_auto","locked"):d["opcoes"]["automatico"]=False
    if condition=="already":d["rastreamento_planar"]={"planos":1}
    if condition=="locked":
        d['areas']['locked']=dict(tipo="superficie",travada=True,marca=dict(quadro=0,caixa=[20,20,80,80]))
    def read(*args):
        assert condition=="locked"
        return [np.zeros(WH[::-1],np.uint8)]*12
    monkeypatch.setattr(A,"read",read)
    before=deepcopy(d)
    A.attach(d,"input.mp4")
    assert d==before

@pytest.mark.parametrize('exception',[OSError,ValueError,TimeoutError,IndexError])
def test_aborted_pass_can_resume_without_partial_areas(monkeypatch,exception):
    d=doc()
    def fail(*a):raise exception("probe")
    old=deepcopy(d)
    monkeypatch.setattr(A,"read",fail)
    A.attach(d,"video")
    assert d.pop('avisos') and old==d
    monkeypatch.setattr(A,"read",lambda *a: [np.zeros(WH[::-1],np.uint8)]*12)
    s=sample(A.calibration(d,WH))
    monkeypatch.setattr(A,"candidates",lambda *a: ([s.mark],lambda t: []))
    monkeypatch.setattr(A,"solve",lambda *a: deepcopy(s))
    A.attach(d,"video")
    assert d["rastreamento_planar"]["planos"]==1
    second=deepcopy(d)
    A.attach(d,"video")
    assert d==second
    with pytest.raises(ValueError):A.process(d,[])


def test_duplicate_proposal_does_not_override_user_marks(monkeypatch):
    d=doc();cal=A.calibration(d,WH)
    old=deepcopy(d)
    s=sample(cal)
    marks=[A.Mark(0,Q,k,crop=Q,manual=v) for k,v in (("a",True),("b",True),(None,False))]
    monkeypatch.setattr(A,"candidates",lambda *a: (marks,lambda t: []))
    def solve(clip,mark,*a):
        patch=deepcopy(s);patch.mark=mark
        return patch
    monkeypatch.setattr(A,"solve",solve)
    out,lost=A.process(d,[np.zeros(WH[::-1],np.uint8)]*12)
    assert not lost and old==d and sorted(a["planar"]["origem"] for a in out.values())==["a","b"]


def test_low_texture_paper_must_have_real_edges_not_just_a_mask():
    n=12;d=doc(n);d['mundo']['focal_px']=[410]*n
    K=A.calibration(d,WH)[0]
    frames=[];masks={};quads={}
    for t in range(n):
        q=Q+[t,0]
        mask=np.zeros(WH[::-1],np.uint8)
        cv2.fillConvexPoly(mask,q.astype("i"),1)
        gray=cv2.GaussianBlur(41+mask*153,(5,5),.85)
        if t==8:gray[:]=100
        frames.append(gray)
        masks[t]=mask
        quads[t]=q
    mark=A.Mark(2,quads[2],"page",mask=masks.get,hints=quads)
    item=E.select(T.Frames(frames),mark,K,0,n)
    assert item and len(item[2])>=6 and 8 not in item[2] and max(item[2])<8
    for t,view in item[2].items():
        assert np.max(np.linalg.norm(view[3]-quads[t],axis=1))<2
    assert E.select(T.Frames([frames[8]]*n),mark,K,0,n) is None
    assert E.select(T.Frames(frames),A.Mark(2,Q,None),K,0,n) is None


def test_two_manual_crops_use_shared_boundary_without_moving_the_marks():
    cal=A.calibration(doc(),WH)
    x=Q*[.5,.8]+[38,32]
    p=sample(cal,x,origin="a",manual=True,spin=0)
    q=sample(cal,x+[164,0],origin="b",manual=True,spin=0)
    xy=[]
    for s in (p,q):
        outer=s.poses
        cut=s.mark.q*.6+.4*s.mark.q.mean(0)
        s.poses,s.model=P.region(s.poses,s.model,0,cut,cal[0])
        s.mark.crop=cut
        s.enclosure=outer
        xy.append(s.poses[0][3].copy())
    a,b=A.network([p,q],[])
    assert b.parent==a.id and b.reason=='borda_compartilhada'
    for v,before in zip((p,q),xy):
        np.testing.assert_allclose(v.poses[0][3],before,atol=1e-8)

def test_merged_rectangle_only_suppressed_for_verified_folding_siblings():
    cal=A.calibration(doc(),WH)
    x=Q*[.5,1.]+[38,0]
    p=sample(cal,x,spin=0)
    q=sample(cal,x+[164,0],spin=0)
    extra=sample(cal,skip=(6,7,8,9,10,11),spin=0)
    assert not A.composite_surface(extra,[extra,p,q])
    for i,(r,c,pts,uv,e) in list(q.poses.items()):
        # Fold around the left edge. The seam is fixed for both leaves.
        a=Rotation.from_euler("y",.052*i).as_matrix()
        turned=(pts-pts[0])@a.T+pts[0]
        new=turned@cal[0][i].T
        q.poses[i]=(a@r,turned.mean(0),turned,new[:,:2]/new[:,2:],e)
    assert A.composite_surface(extra,[extra,p,q])
    assert len(A.network([extra,p,q],[]))==2
    extra.mark.manual=True
    assert not A.composite_surface(extra,[extra,p,q])
    extra.mark.manual=False;extra.fixed=True
    assert not A.composite_surface(extra,[extra,p,q])


def test_mask_sightings_cannot_exhaust_budget_before_independent_faces():
    manual=A.Mark(6,Q,"surface",manual=True)
    independent=[A.Mark(0,Q+i,None) for i in range(5)]
    fragmented=[A.Mark(i,Q,"sheet",limits=(i,i+3)) for i in range(6)]
    other=A.Mark(8,Q,"screen",limits=(6,12))
    queue=A.queue_marks(fragmented+independent+[other],[manual],0,8)
    assert [id(j) for j in queue]==[id(j) for j in [manual,*independent,fragmented[0],other]]
    assert A.queue_marks(fragmented,[],5,1)[0] is fragmented[0]


def test_previously_solved_sighting_requires_matching_observed_span():
    parent=sample(A.calibration(doc(),WH),origin="book")
    hints={i:r[3] for i,r in parent.poses.items()}
    m=A.Mark(5,hints[5],"book",limits=(0,12),hints=hints)
    assert A.covered(m,[parent])
    m.origin="same_color"
    assert not A.covered(m,[parent])
    m.origin="book";m.manual=True
    assert not A.covered(m,[parent])
    m.manual=False
    m.hints={i:q+[120,40] for i,q in hints.items()}
    assert not A.covered(m,[parent])
    m.hints=hints
    del parent.poses[5]
    assert not A.covered(m,[parent])

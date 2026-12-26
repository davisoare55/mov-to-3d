import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/mov_to_3d_engine"))
import areas_solve as S
from areas_mesh import visible_boxes
from areas_polish import bridge_mesh


def test_reentry():
    x=np.zeros((6,3))
    x[2]=2
    x[5]=9
    y=S.bridge_object(x,np.array([True,False,True,False,False,True]),np.zeros_like(x),np.array([0,0,0,0,1,1]))
    np.testing.assert_allclose(y[:,0],[0,1,2,2,9,9])


def test_hidden():
    x=np.array([[[1,1],[3,4],[6,6],[8,9],[10,10],[50,50],[3000,3000]]])
    boxes,ok=visible_boxes(x,[[1,1,1,1,1,0,1]],(100,100))
    assert ok[0] and boxes.tolist()==[[1,1,10,10]]
    assert not visible_boxes(x,[[0]*7],(100,100))[1].any()


def test_gap():
    z=dict(linhas=np.array([[0.],[2.]]),pose=np.zeros((2,1,8)))
    z["pose"][:,:,6]=1
    for key in ["malha","juntas","origin"]:
        z[key]=np.array([[[1.]],[[3.]]])
    states=["medida","estimada","medida"]
    assert bridge_mesh(z,[0,1,1],states)[1]==[]
    assert bridge_mesh(z,[0]*3,["ausente"]*3)[1]==[]
    out,missing=bridge_mesh(z,[0]*3,states)
    assert missing==[1] and out["malha"][1,0,0]==2


def test_zoom():
    rng=np.random.default_rng(10)
    p=rng.uniform([-340,-600],[340,600],(100,2))
    for z in [np.exp(np.linspace(0,.32,40)),np.r_[np.ones(15),np.full(15,1.4),np.ones(10)]]:
        d=dict(cls=np.full(100,S.FUNDO),tracks=p[:,None,:]*z[None,:,None]+[540,960]+rng.normal(0,.1,(100,40,2)))
        r=S.solve_camera(d,S.Lens((1080,1920),4300))
        assert max(abs(r["zoom"]/z-1))<.002


def test_contact_preserves_jump_and_bones():
    from areas_align import supported_motion
    v=np.array([[[0.,-1,0],[0,.1,0]],[[0,-2,0],[0,-.9,0]]])
    y=v+supported_motion(v,[0,1,0],[True,False])[:,None]
    assert y[0,1,1]==0 and np.array_equal(y[1],v[1])
    np.testing.assert_allclose(np.diff(y,axis=1),np.diff(v,axis=1))


def test_bridge_velocity_and_cut():
    frames=np.array([0,1,3,4])
    z=dict(linhas=frames[:,None].astype(float),pose=np.zeros((4,1,8)))
    z["pose"][:,:,6]=1
    v=np.zeros((4,2,3))
    v[:,1,1]=2
    v[:,:,0]=(.02*frames**2)[:,None]
    for key in ("malha","origin","juntas"):
        z[key]=v.copy()
    states=["medida","medida","estimada","medida","medida"]
    for shots, expected in [([0]*5,.08),([0,1,1,1,1],.10)]:
        out,missing=bridge_mesh(z,shots,states)
        assert missing==[2]
        for key in ("malha","origin","juntas"):
            np.testing.assert_allclose(out[key][2,:,0],expected)
            np.testing.assert_array_equal(out[key][frames],v)


def test_audit_order_and_zero_lifetime():
    from areas_polish import audit
    d=dict(focal_px=1,mundo=dict(tomada=[0]*3,rotacao_camera=[np.eye(3)]*3,
        focal_px=[1]*3,origem_camera=[[0,0,0]]*3),areas=dict(A=dict(
        estado=["medida"]*3,centro=[[0,0,1]]*3)))
    for born in ([0,1,2],[2,0,1]):
        cloud=dict(born=np.array(born),life=np.zeros(3),opacity=np.ones(3),
            label=np.ones(3),xyz=np.array([[0.,0.,1.]]*3),v=np.zeros((3,3)))
        assert audit(d,dict(brief=cloud),0,3)==dict(quadros=3,distancia_mediana=0.,divergencias=0)

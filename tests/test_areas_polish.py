import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"/"mov_to_3d_engine"))
from areas_polish import refine,mesh,spikes,audit
from areas_solve import Lens
N=24
L=Lens((100,100),100)
@pytest.mark.parametrize('duration',[1,2])
def test_joint_and_camera(duration):
    s=slice(10,10+duration)
    p=np.tile([0.,0.,3.],(N,33,1));p[s,15,0]=.4
    body=dict(estado=['medida']*N,pontos3d=p,pontos2d=np.full((N,33,2),50.))
    X=np.tile([0.,0.,3.],(20,1))
    t=np.zeros((N,3));t[s,0]=.5
    cam=dict(estado=['medida']*N,R=np.tile(np.eye(3),(N,1,1)),t=t,X=X,d=np.zeros((20,N)),erro_px=[0]*N)
    obj=dict(estado=['medida']*N,R=cam['R'],t=t+[0,0,3],centro=t+[0,0,3],caixas=[[i,45,45,55,55] for i in range(N)])
    bg=dict(tracks=np.full((20,N,2),50.),cls=np.zeros(20))
    out={'Camera':cam,'Corpo':body,'Can':obj}
    assert len(refine(out,L,bg))==duration*3
    assert not np.any(cam['t']) and not np.any(body['pontos3d'][:,:,0]) and not np.any(obj['centro'][:,0])
    assert not refine(out,L,bg)
def test_cut_missing_and_short():
    x=np.zeros((N,3));x[10]=1
    assert not list(spikes(x,np.ones(N,bool),np.arange(N)>=10))
    assert not list(spikes(x,np.arange(N)!=10,np.zeros(N)))
    assert not list(spikes(x[:7],np.ones(7,bool),np.zeros(7)))
def test_mesh():
    z=dict(linhas=np.arange(N)[:,None],pose=np.zeros((N,127,8)),juntas=np.zeros((N,70,3)),origin=np.zeros((N,1,3)),malha=np.zeros((N,15,3)))
    z['pose'][:,:,6]=1
    z['juntas'][10:12]=1
    z['malha'][10:12]=2
    assert mesh(z,[0]*N)==[10,11]
    assert not np.any(z['malha'])
    assert audit({}, {},0,1)=={'quadros':0}

def test_4d_support():
    d=dict(focal_px=100,mundo=dict(focal_px=[100],rotacao_camera=[np.eye(3)],origem_camera=[np.zeros(3)]),
           areas={'Can':dict(estado=['medida'],centro=[[0,0,2]])})
    b=dict(brief=dict(xyz=np.array([[0.,0.,2],[0,0,1]]),v=np.zeros((2,3)),born=np.zeros(2),life=np.ones(2),label=np.array([1,-1]),opacity=np.ones(2)))
    assert audit(d,b,0,1)==dict(quadros=1,distancia_mediana=0,divergencias=0)

def test_rotation():
    from scipy.spatial.transform import Rotation
    x=np.zeros((N,3));x[10:12,1]=.6
    a=dict(estado=['estimada']*N,R=Rotation.from_rotvec(x).as_matrix(),t=np.zeros((N,3)))
    assert len(refine({'Rosto':a},L,None))==2
    assert np.allclose(a['R'],np.eye(3))

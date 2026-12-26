import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parents[1]/"src/mov_to_3d_engine"))
from areas_consensus import consensus, refine, anchors
from areas_splats import linked_mesh


def test_smooth():
    x=np.linspace(5,7,25)
    d=x+(-1.)**np.arange(25)*.03
    obs=x.copy()
    obs[7]=100
    y=d*consensus(d,[obs],[1])
    assert np.max(abs(y-x))<.02
    assert np.array_equal(consensus(x[:3],[],[]),np.ones(3))


def test_cut_and_occlusion():
    n=20
    Z=np.repeat([5.,9.],10)
    Z[2]+=.02
    z=dict(linhas=np.arange(n)[:,None],juntas=np.zeros((n,16,3)),malha=np.zeros((n,4,3)),origin=np.zeros((n,1,3)))
    for k in ('juntas','malha','origin'):
        z[k][:,:,2]=Z[:,None]
    d=dict(areas={},mundo=dict(origem_camera=np.zeros((n,3)),rotacao_camera=np.tile(np.eye(3),(n,1,1)),tomada=np.arange(n)//10,focal_px=np.full(n,1000)))
    refine(d,z,{i:(Z[i],Z[i]) for i in range(n) if i!=8})
    assert np.allclose(z['origin'][10:,:,2],9)
    assert z['origin'][2,0,2]<5.02 and z['origin'][8,0,2]==5
    assert np.allclose(z['malha'],z['origin'])


def test_link(tmp_path):
    import hashlib
    path=tmp_path/'a.mhr.npz'
    np.savez(path,linhas=[[0]],malha=np.ones((1,3,3)),faces=[[0,1,2]])
    meta=dict(arquivo=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    d=dict(areas=dict(Corpo=dict(mhr=meta)),quadros=1)
    assert 0 in linked_mesh(tmp_path/'a.json',d)
    meta['sha256']='wrong'
    assert not linked_mesh(tmp_path/'a.json',d)
    assert anchors(d,0,1)==[[]]

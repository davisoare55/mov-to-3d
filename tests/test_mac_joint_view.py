import numpy as np
import pytest
import cv2
from scipy.spatial.transform import Rotation as R
import areas_joint_view as joint
from areas_options import Options
from areas_solve import Lens


def scene(seed=2):
    rng=np.random.default_rng(seed)
    n=21
    lens=Lens([1280,720],950)
    xyz=rng.uniform([-1.8,-1,3.5],[1.8,1.,7.],(142,3))
    spin=R.from_rotvec(np.linspace([0,0,0],[.01,.03,0],n)).as_matrix()
    t=np.linspace([0.,0.,0.],[-.08,.01,0.],n)
    zoom=np.linspace(.95,1.20,n)
    uv=(lens.project(np.einsum('tij,pj->pti',spin,xyz)+t)-lens.c)*zoom[None,:,None]+lens.c
    uv+=rng.normal(0,.15,uv.shape)
    uv[::15,10]+=50.
    cam=dict(X=xyz,t=t.copy(),R=spin.copy(),zoom=zoom,estado=['medida']*n,erro_px=[.2]*n,d=np.zeros((len(xyz),n)),movimento='anda')
    cam["R"][10]=R.from_euler('xyz',[.005,-.009,.002]).as_matrix()@spin[10]
    cam["t"][10]+=[-.015,.009,.003]
    bg=dict(tracks=uv,cls=np.zeros(len(xyz),int))
    return cam,bg,lens,t,spin


@pytest.mark.parametrize('seed',[2,60,45,917])
def test_solve_joint_before_zoom(seed):
    c,b,l,t,spin=scene(seed)
    a=joint.when_supported(c,b,l,Options(),dict(compartilhar=True),False,lambda s:None)
    assert a is not c and a['estado'][10]=='estimada' and c['estado'][10]=='medida'
    assert [r['quadro'] for r in a['ajuste_conjunto']]==[10]
    assert a['ajuste_conjunto'][0]['controle']>=9 and a['ajuste_conjunto'][0]['depois_px']<.6
    assert np.linalg.norm(a['t'][10]-t[10]) < .004
    assert R.from_matrix(a['R'][10]@spin[10].T).magnitude()<.001
    for k in ('t','R'):
        np.testing.assert_array_equal(a[k][np.arange(len(t))!=10],c[k][np.arange(len(t))!=10])
    assert joint.polish_camera(a,b,l) is a
    np.testing.assert_array_equal(c['zoom'],a['zoom'])


@pytest.mark.parametrize('kind',['absent','rotation','fixed','manual','disabled','without_share','cut','warning','sparse','near_line','invalid','missing','small','no_spike','outliers','cv_error','control'])
def test_no_false_positive(kind,monkeypatch):
    c,b,l,t,spin=scene()
    opt=Options()
    if kind=='absent':c['estado'][10]='ausente'
    if kind=='rotation':c['movimento']='gira'
    if kind=='fixed':c['travada']=True
    if kind=='manual':c['manual']=True
    if kind=='disabled':opt=Options(recovery='off')
    if kind=='without_share':opt=Options(share=False)
    if kind=='cut':l.cuts=[10]
    if kind=='warning':c['tomadas']=[dict(quadros=[0,20],movimento='anda',ressalva='incerta')]
    if kind=='sparse':b['tracks'][10:,10]=np.nan
    if kind=='near_line':b['tracks'][:,10,1]=361.
    if kind=='invalid':c['zoom'][10]=np.nan
    if kind=='missing':c.pop('X')
    if kind=='small':b['tracks']=b['tracks'][5:]
    if kind=='no_spike':c['R'],c['t']=spin,t
    if kind=='outliers':b['tracks'][:,10]=[8000,8000]
    if kind=='cv_error':
        def fail(*a,**k):raise cv2.error('unsupported')
        monkeypatch.setattr(cv2,'solvePnPRefineLM',fail)
    if kind=='control':
        # Independently bad control observations forbid the fit.
        hold=np.random.default_rng(41).permutation(np.delete(np.arange(len(b['tracks'])),np.arange(0,len(b['tracks']),15)))[::4]
        uv=(l.project(c['X']@c['R'][10].T+c['t'][10])-l.c)*c['zoom'][10]+l.c
        b['tracks'][hold,10]=uv[hold]
    assert joint.when_supported(c,b,l,opt,None,True,lambda s:None) is c


def test_both_median_and_tail_must_pass():
    old=np.full(50,4.)
    assert not joint._improves(old,np.r_[np.zeros(42),np.full(8,7.)])
    assert not joint._improves(old,np.ones(50)*3.98)


def test_missing_corners_do_not_vote_or_receive_fictitious_error():
    c,b,l,_,_=scene(4)
    b['tracks'][:11,10]=[-1.,-1.]
    b['tracks'][11:18,10]=[1299.,440.]
    b['tracks'][18:20,10]=np.nan
    c['d'][:20,10]=np.nan
    a=joint.polish_camera(c,b,l)
    assert a is not c and np.isnan(a['d'][:20,10]).all()
    assert np.nanmedian(a['d'][:,10])<.5

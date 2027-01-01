from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"/"mov_to_3d_engine"))
import areas_recheck as Q
from areas_solve import Lens


def test_no_recheck_over_cut_or_missing_frames():
    valid=np.ones(200,bool)
    weak=np.zeros(200,bool)
    weak[70:90]=True
    assert list(Q.gaps(weak,valid,[]))==[(0,200,70,90)]
    assert not list(Q.gaps(weak,valid,[80]))
    valid[80]=False
    assert not list(Q.gaps(weak,valid,[]))


def test_no_evidence_no_change():
    n=120
    R=np.repeat(np.eye(3)[None],n,0)
    t=np.tile([0.,0.,2.],(n,1))
    pts=np.array([[x,y,0.] for x in (-.1,.1) for y in (-.3,.3)])
    masks=np.zeros((n,64,64),np.uint8)
    assert Q.merge((R,t,pts),(R,t,pts,np.ones(n,bool)),masks,Lens((64,64),60),1,45,75) is None
    assert Q.merge((R,t,pts),(R,t,pts,np.zeros(n,bool)),masks,Lens((64,64),60),1,45,75) is None
    masks[:,23:42,29:36]=1
    wrong=t.copy()
    wrong[45:75,0]=.25
    merged=Q.merge((R,wrong,pts),(R,t,pts,np.ones(n,bool)),masks,Lens((64,64),60),1,45,75)
    assert merged is not None
    np.testing.assert_allclose(merged[2],t)
    np.testing.assert_allclose(merged[1],R)


def test_zoom_changes_gate_and_bad_zoom_rejected():
    n=120
    R=np.repeat(np.eye(3)[None],n,0)
    t=np.tile([0.,0.,2.],(n,1))
    pts=np.array([[x,y,0.] for x in (-.2,.2) for y in (-.3,.3)])
    masks=np.zeros((n,128,128),bool)
    masks[:,34:95,44:85]=True
    wrong=t.copy()
    wrong[45:75,0]=.25
    args=((R,wrong,pts),(R,t,pts,np.ones(n,bool)),masks,Lens((128,128),100),1,45,75)
    assert Q.merge(*args) is None
    assert Q.merge(*args,zoom=np.full(n,2.)) is not None
    for zoom in (np.zeros(n),np.ones(n-1),np.full(n,np.nan)):
        assert Q.merge(*args,zoom=zoom) is None


def test_contour_shift_rejects_shake_and_preserves_depth():
    n=25
    R=np.repeat(np.eye(3)[None],n,0)
    t=np.tile([0.,0.,2.],(n,1))
    t[:,0]=np.sin(np.linspace(0,np.pi,n))*.04
    orig=t.copy()
    pts=np.array([[x,y,0.] for x in (-.4,.4) for y in (-.5,.5)])
    masks=np.zeros((n,128,128),bool)
    masks[:,14:115,24:105]=True
    scores=np.array([Q.overlap(masks[i],pts+t[i],200,np.array([64,64]),1) for i in range(n)])
    was=scores.copy()
    Q.refine_center(masks,pts,R,t,np.arange(n),scores,np.full(n,8181),np.full(n,200.),np.array([64,64]),1,np.ones(n,bool))
    assert (scores>=was).all()
    assert np.array_equal(t[:,2],orig[:,2])
    assert np.linalg.norm(np.diff(t,n=2,axis=0),axis=1).mean()<=np.linalg.norm(np.diff(orig,n=2,axis=0),axis=1).mean()


def test_visible_spike_reduced_only_with_mask_agreement():
    n=7
    R=np.repeat(np.eye(3)[None],n,0)
    pts=np.array([[x,y,0.] for x in (-.4,.4) for y in (-.5,.5)])
    masks=np.zeros((n,128,128),bool)
    masks[:,14:115,24:105]=True
    for matches in (False,True):
        t=np.tile([0.,0.,2.],(n,1))
        t[3,0]=.03
        if matches:
            masks[3]=np.roll(masks[3],3,axis=1)
        scores=np.array([Q.overlap(masks[i],pts+t[i],200,np.array([64,64]),1) for i in range(n)])
        Q.refine_center(masks,pts,R,t,np.arange(n),scores,np.full(n,8181),np.full(n,200.),np.array([64,64]),1,np.ones(n,bool))
        assert (t[3,0]==.03)==matches
        assert np.all(t[:,2]==2.)


def test_resting_axis_requires_automatic_ground_no_cut_and_real_masks(tmp_path):
    from areas_recheck import refine_resting_cans
    from copy import deepcopy
    hand = dict(nome="hand", caixas=[[60, 0, 0, 2, 2]])
    can = dict(geometria=dict(metodo="cilindro",fixos=[{}]), fixo=[dict(estado="fixo",movel_desde=18)],
               recorte=dict(arquivo="missing.npz",parte="m0"))
    for mode, cuts in [('automatico', [23]), ('escolhido', []), ('automatico', [])]:
        data = dict(areas=dict(can=can,hand=hand), cortes=cuts,
                    mundo=dict(alinhamento=[dict(estado=mode,rotacao=np.eye(3).tolist())]))
        before = deepcopy(data)
        refine_resting_cans(data,tmp_path)
        assert data == before

"""Identity safety with a foreground animal. No model, download or example data."""
from copy import deepcopy
import numpy as np
import pytest
import areas_actor_mask as actor


def setup_clip():
    n=26
    s=np.ones((n,33))
    p=np.full((n,33,2),[80,66],float)
    p[:,[11,12],1]=48
    p[:,[23,24],1]=77
    p[:,11:,0]+=np.tile([-8,8],11)
    p[:,0,1]=27
    p[:,31:,1]=102
    world=np.random.default_rng(117).normal(size=(n,33,3))
    mask=np.zeros((n,128,192),np.uint8)
    mask[:,24:106,61:100]=1
    pet=np.zeros_like(mask)
    pet[:,24:112,114:165]=1
    return (p,world,s),mask,[dict(m=pet)],np.array([192,128])


def decode(ids):
    for i in ids:
        yield i,np.zeros((128,192,3),np.uint8)


def detector():
    (p,w,s),_,_,_=setup_clip()
    sequence=iter([1.34,1.78]*60)
    def read(crop):
        assert crop.shape==(384,384,3)
        return .5+(p[0]-[80.5,65])/(82*next(sequence)),w[0],s[0]
    return read


def test_restore_and_reject_foreground_animal():
    body,m,r,size=setup_clip()
    body[0][4,:,0]+=58
    body[0][6]=np.nan
    body[0][8,15]=[135,80]
    saved=deepcopy(body)
    updated,detail=actor.retry(body,m,r,size,[],decode,detector())
    assert detail["conflitos"]==[4]
    assert detail["recortes_confirmados"]==[4,6]
    assert detail["juntas_ocultas"]==[[8,15]]
    np.testing.assert_allclose(updated[0][6],body[0][0])
    assert updated[2][8,15]==0 and np.isfinite(updated[0]).all()
    for x,y in zip(saved,body):np.testing.assert_equal(x,y)
    assert actor.retry(updated,m,r,size,[],decode,detector()) is None


def test_ambiguous_crops_cannot_create_pose():
    body,m,r,size=setup_clip()
    body[0][4]=np.nan
    f=detector()
    def wrong(crop):
        a,w,s=f(crop)
        return a+1,w,s
    for fn in (wrong,lambda _:None,lambda _:(np.zeros(2),np.zeros(3),np.ones(1))):
        assert actor.retry(body,m,r,size,[],decode,fn) is None
    body[0][9,:,0]+=58
    new,detail=actor.retry(body,m,r,size,[],decode,lambda _:None)
    assert np.isnan(new[0][9]).all() and (new[2][9]==0).all()
    assert not detail["recortes_confirmados"]


@pytest.mark.parametrize("problem",["short","wrong","timeout","extra","duplicate"])
def test_atomic_on_decode_failure(problem):
    body,m,r,size=setup_clip()
    body[0][4]=np.nan
    original=deepcopy(body)
    def partial(ids):
        if problem=="timeout":raise TimeoutError()
        if problem=="wrong":yield 4,np.zeros((40,40,3))
        if problem=="extra":yield from decode([5])
        if problem=="duplicate":yield from decode(ids+ids)
    with pytest.raises((ValueError,TimeoutError)):
        actor.retry(body,m,r,size,[],partial,detector())
    for x,y in zip(original,body):np.testing.assert_equal(x,y)
    assert actor.retry(body,m,r,size,[],decode,detector())[1]["recortes_confirmados"]==[4]


@pytest.mark.parametrize("reason",["group","break","no_anchor","mismatch","boundary","size"])
def test_do_not_force_another_person(reason):
    body,m,r,size=setup_clip()
    body[0][2]=np.nan
    if reason=="group":m[2,24:106,124:165]=1
    if reason=="break":cuts=[4]
    else:cuts=[]
    if reason=="no_anchor":body[0][:]=np.nan
    if reason=="mismatch":r[0]['m']=m[:-1]
    if reason=="boundary":m[2]=np.roll(m[2],-61,axis=1)
    if reason=="size":size[0]=0
    assert actor.plan(body,m,r,size,cuts)==({},set())


def test_return_at_edge_not_interior_dropout():
    body,m,r,size=setup_clip()
    m[9:17]=0
    assert not actor.outside(m,np.arange(26),body[0],body[2],size)
    m[8]=m[17]=0
    m[8:18:9,21:106,:10]=1
    assert actor.outside(m,np.arange(26),body[0],body[2],size)==list(range(10,16))
    m[17]=np.fliplr(m[17])
    assert not actor.outside(m,np.arange(26),body[0],body[2],size)


def test_single_isolated_pair_exchange_with_independent_support():
    (p,w,s),_,_,_=setup_clip()
    crossed=p.copy()
    crossed[9,25:]=p[9,[26,25,28,27,30,29,32,31]]
    for ids in [[9],[10]]:
        assert not actor.align_sides(crossed.copy(),w.copy(),s.copy(),ids)
    assert not actor.align_sides(crossed.copy(),w.copy(),s*.35,[])
    assert actor.align_sides(crossed,w.copy(),s,[])==[[9,25]]
    np.testing.assert_allclose(crossed,p)


@pytest.mark.parametrize("times,prob,valid",[
    ([0,2,5],.92,True),([0,0,2,5],.92,False),([0,2,5],.33,False),([0,2],.99,False)])
def test_person_evidence(times,prob,valid):
    people=[("person",dict(frames=np.arange(9),obj=np.array([[f,0,prob] for f in times])))]
    assert bool(actor.unique(people,9))==valid
    assert not actor.unique([],9) and not actor.unique(people,8)


def test_no_external_model_or_forced_other_species(monkeypatch):
    import areas_seat
    monkeypatch.setattr(areas_seat,'person_mask',lambda *args:pytest.fail())
    assert actor.improve(None,dict(n=10),[],None,[dict(nome="phone",m=[])],[],None) is None
    assert actor.improve(None,dict(n=10),[],None,[dict(nome="dog",m=[])],[],None) is None

def test_occluded_ankle_without_pose_dropout_and_unrelated_small_shot():
    body,m,r,size=setup_clip()
    body[0][[6,24],27]=[134,88]
    def no_read(*args):
        pytest.fail("No need to run another detector")
    fresh,detail=actor.retry(body,m,r,size,[23],no_read,no_read)
    assert detail["juntas_ocultas"]==[[6,27]]
    assert fresh[2][6,27]==0 and fresh[2][24,27]==1
    assert actor.retry(fresh,m,r,size,[23],no_read,no_read) is None



def foot_clip():
    p=np.broadcast_to([120.,84.],(10,33,2)).copy()
    p[:,[11,12],1]=48
    p[:,[23,24],1]=140
    p[:,[25,27,29,31],1]=[156,170,183,192]
    p[:,[25,27,29,31],0]=np.arange(10)[:,None]*2+120
    p[5,[25,27,29,31],0]=[196,205,206,180]
    s=np.ones((10,33))
    masks=np.zeros((10,223,270),np.uint8)
    masks[:,16:210,96:150]=1
    rival=np.zeros_like(masks)
    rival[5,145:,192:218]=1
    rows=[dict(m=rival)]
    size=np.array([270,223])
    blocked=actor.occluded(p,s,masks,rows,size)
    assert blocked==[[5,25],[5,27],[5,29]]
    img=np.random.default_rng(44).integers(0,255,(223,270,3),dtype=np.uint8)
    def textures(ids):
        for t in ids:
            yield t,np.roll(img,t*2,axis=1)
    return (p,s,blocked,masks,rows,size),textures


def test_three_probes_confirm_real_texture_in_both_directions():
    args,frames=foot_clip()
    p,s,*_=args
    assert actor.recover_extremity(*args,[],frames)==([],[[5,31]])
    np.testing.assert_allclose(p[5,31],[130,192],atol=.3)
    assert .5<s[5,31]<=.56 and s[5,29]==0
    assert actor.recover_extremity(*args,[],frames)==([],[])


@pytest.mark.parametrize('reason',['untextured','shot','other','conflict','missing','few','edge','valid'])
def test_no_invented_recovery(reason):
    args,frames=foot_clip()
    p,s,b,m,r,size=args
    cuts=[]
    if reason=='shot':
        cuts=[5,6]
    if reason=='untextured':
        frames=lambda ids:((t,np.zeros((223,270,3),np.uint8)) for t in ids)
    if reason=='other':
        r[0]['m'][5,187:201,127:133]=1
    if reason=='conflict':
        p[6:,[27,29,31],0]-=18
    if reason=='missing':
        s[[4,6],27]=0
    if reason=='few':
        b[:]=b[:1]
    if reason=='edge':
        p[5,31]=[-.1,200]
    if reason=='valid':
        m[5,185:200,175:183]=1
    original=p.copy()
    lost,recovered=actor.recover_extremity(*args,cuts,frames)
    assert recovered==[]
    np.testing.assert_equal(p,original)
    assert (s[5,31]==1)==(reason in ('edge','few','valid'))
    assert lost==([] if s[5,31]==1 else [[5,31]])


@pytest.mark.parametrize('mode',['first','last','size','duplicate','timeout'])
def test_bad_verification_stream_aborts(mode):
    args,frames=foot_clip()
    def interrupted(ids):
        for k,(t,img) in enumerate(frames(ids)):
            if k==0 and mode=='timeout':
                raise TimeoutError()
            if mode=='first' or (mode=='last' and k==len(ids)-1):return
            yield t,img[:100] if mode=='size' else img
            if mode=='duplicate':yield t,img
    with pytest.raises(TimeoutError if mode=='timeout' else ValueError):
        actor.recover_extremity(*args,[],interrupted)
    args,frames=foot_clip()
    assert actor.recover_extremity(*args,[],frames)==([],[[5,31]])


def test_verified_texture_never_creates_a_3d_correspondence(monkeypatch):
    import areas_solve as S
    from types import SimpleNamespace
    n=9
    p=np.random.default_rng(37).uniform(20,60,(n,33,2))
    w=np.ones((n,33,3))
    w[:,31,0]=7
    flags=np.zeros((n,33),bool)
    flags[:,31]=True
    def pose(a,b,k):
        assert a.shape==(32,3) and b.shape==(32,2)
        assert not (a[:,0]==7).any()
        return True,np.zeros((3,1)),np.array([[0.],[0.],[3.]])
    monkeypatch.setattr(S,"first_pose",pose)
    monkeypatch.setattr(S,"local_flow",lambda *a:(None,None))
    monkeypatch.setattr(S,"fuse_path",lambda p,*a,**k:p.copy())
    data=dict(body=p,body_world=w,body_score=np.ones((n,33)),tracks=np.zeros((0,n,2)),cls=np.zeros(0),body_image_only=flags)
    lens=SimpleNamespace(cuts=[],K=np.eye(3),ray=lambda xy:np.ones((n,33,3)),absent=lambda states,ok:states)
    out=S.solve_body(data,lens)
    assert out["visivel"][:,31].all()
    np.testing.assert_allclose(out["pontos2d"][:,31],p[:,31])



@pytest.mark.parametrize('exception',['none','cut_left','cut_right','other','mask','parent','one_side'])
def test_missing_joint_has_no_isolated_flash(exception):
    args,frames=foot_clip()
    p,s,b,m,r,size=args
    for f in (4,6):
        if f==6 and exception=='one_side':continue
        p[f,31]=[210,172]
        r[0]['m'][f,160:,193:230]=1
        s[f,31]=0
        b.append([f,31])
    b.remove([5,25])
    b.remove([5,29])
    if exception=='parent':b.remove([5,27])
    if exception=='mask':m[5,188:202,178:185]=1
    if exception=='other':
        r.append(dict(m=np.zeros_like(m)))
        r[1]['m'][4]=r[0]['m'][4].copy()
        r[0]['m'][4]=0
    cuts={'cut_left':[5],'cut_right':[6]}.get(exception,[])
    p[5,31]=[184,192]
    lost,seen=actor.recover_extremity(*args,cuts,frames)
    assert not seen
    assert lost==([[5,31]] if exception=='none' else [])
    assert (s[5,31]==0)==(exception=='none')

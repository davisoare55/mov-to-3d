"""Occlusion, camera-motion and contact controls with and without source masks."""
import json
from types import SimpleNamespace
import numpy as np
import pytest
import cv2
import areas_film as film
import areas_layers as L
import areas_splats as splats


def fixture(monkeypatch, ids, z, dx=0, zoom=1):
    n,h,w=ids.shape
    cam=SimpleNamespace(h=h,w=w,f=np.linspace(100,100*zoom,n))
    cam.lift=lambda xy,depth,t:np.column_stack((xy/100*depth[:,None],depth))
    d=np.zeros((h,w,2),np.float32)
    d[:,:,0]=dx
    monkeypatch.setattr(film.G,'flows',lambda frames:([d]*(n-1),[-d]*(n-1)))
    m=film.Motion(cam,[np.zeros((h,w,3),np.uint8)]*n,np.array([0,n-1]),z,(ids!=0).astype('u1'),owners=ids)
    m.passing=lambda t:np.zeros((h,w),bool)
    return m


def pair():
    ids=np.zeros((3,32,40),np.uint8)
    ids[:,6:26,4:20]=2
    ids[:,6:26,20:36]=3
    return ids


@pytest.mark.parametrize('near,far',[(2,9),(1.4,2.8),(.9,4.5),(4.5,.9)])
def test_crossing_dropped_flow(monkeypatch,near,far):
    ids=pair()
    ids[-1]=ids[-1,:,::-1]
    z=np.where(ids[[0,2]]==2,near,np.where(ids[[0,2]]==3,far,15.)).astype('f')
    m=fixture(monkeypatch,ids,z)
    np.testing.assert_allclose(m.at(1),z[0],atol=1e-5)
    np.testing.assert_array_equal(m.speed(1)(np.array([[7,8],[26,14]]),np.ones((2,3))),np.zeros((2,3)))


def test_local_gain_not_shared_with_static_or_other(monkeypatch):
    ids=pair()
    z=np.where(ids[[0,2]]==2,2.,np.where(ids[[0,2]]==3,9.,15.)).astype('f')
    z[-1][ids[-1]==2]*=1.25
    m=fixture(monkeypatch,ids,z)
    np.testing.assert_allclose(m.depth[:,ids[0]!=2],z[:,ids[0]!=2],atol=1e-5)
    assert np.ptp(m.depth[:,12,8]) < .1


def test_no_link_across_missing_id(monkeypatch):
    ids=pair()
    ids[1,ids[1]==2]=0
    z=np.full((2,32,40),3.,np.float32)
    z[-1][ids[-1]==2]=6
    np.testing.assert_array_equal(fixture(monkeypatch,ids,z).depth,z)


def test_edges_do_not_bleed_subpixel(monkeypatch):
    ids=pair()
    z=np.where(ids[[0,2]]==2,2.,9.).astype('f')
    m=fixture(monkeypatch,ids,z,.35)
    assert m.at(1)[14,19]==pytest.approx(2)
    assert m.at(1)[14,20]==pytest.approx(9)
    dist,ok=L.sample(z[0],ids[0],np.array([0,2,3,255],np.uint8),np.array([-1.,19.25,19.75,5.],np.float32),np.full(4,9.,np.float32))
    assert ok.tolist()==[False,True,True,False]
    np.testing.assert_allclose(dist[1:3],[2.,9.])


def test_spatial_fill_only_from_own_target(monkeypatch):
    ids=pair()
    ids[[0,2],6:26,17:20]=3
    z=np.where(ids[[0,2]]==2,2.,9.).astype('f')
    m=fixture(monkeypatch,ids,z)
    assert m.at(1)[10,19]==pytest.approx(2.)
    assert m.coverage['mesmo_alvo']==60


def test_ambiguous_still_covered_without_vote():
    ids=pair()
    body=np.zeros_like(ids)
    body[1,5:10,5:10]=1
    mask,own=L.combine(body,ids)
    assert own[1,5,5]==1 and own[1,9,9]==L.UNKNOWN
    np.testing.assert_array_equal(mask,(body|ids)>0)
    np.testing.assert_array_equal(L.combine(body,None)[0],body)
    assert L.combine(body,ids>0)[1] is None


def test_pack_order_size_and_no_cache(tmp_path):
    ids=pair()
    areas={}
    for i in (2,3):
        m=ids==i
        m[:,10:12,19:21]=1
        np.savez(tmp_path/f'a{i}.npz',m=np.packbits(m.reshape(3,-1),1))
        areas[str(i)]={'recorte':dict(lados=[40,32],arquivo=f'a{i}.npz',parte='m')}
    doc=dict(areas=areas,quadros=3,tamanho=[40,32])
    assert L.build(doc,None,(40,32))==(None,{})
    for size in [(40,32),(20,16),(7,9)]:
        a,_=L.build(doc,tmp_path,size)
        b,_=L.build(dict(doc,areas=dict(reversed(list(areas.items())))),tmp_path,size)
        np.testing.assert_array_equal(a,b)
        legacy=splats.outlined(doc,tmp_path)
        old=np.stack([cv2.resize(f.astype('u1')*255,size,interpolation=cv2.INTER_AREA)>40 for f in legacy])
        assert (a[old]!=0).all()
    assert L.build(doc,tmp_path,(40,32))[0][0,10,19]==L.UNKNOWN


@pytest.mark.parametrize("bad",[None,{},{"lados":[-5,-5]},{"lados":[2000000,5]},{"lados":[1,1],"arquivo":4,"parte":2}])
def test_corrupt_skips_only_that_track(tmp_path,bad):
    assert L.packed({'recorte':bad},tmp_path,3) is None
    x=tmp_path/'bad.npz'
    x.write_bytes(b'bad')
    assert L.packed({'recorte':dict(lados=[4,4],arquivo=x.name,parte='m')},tmp_path,3) is None


def test_native_contour_has_hole_absence_and_late_start(tmp_path):
    outside=[[.1,.1],[.9,.1],[.9,.9],[.1,.9]]
    inside=[[.4,.4],[.6,.4],[.6,.6],[.4,.6]]
    a={'tipo':'objeto','inicio':1,'estado':['medida','ausente'],'geometria':{'recorte_q6':[[outside],[outside,inside],[outside]]}}
    b={'tipo':'animal','malha_parcial':[None,None,{'visivel_2d':[inside]}]}
    ids,m=L.build(dict(quadros=3,areas={'a':a,'b':b}),tmp_path,(64,64))
    assert not ids[0].any() and ids[1,20,20]==m['a'] and not ids[1,32,32]
    assert ids[2,32,32]==m['b'] and not ids[2,20,20]
    assert L.clip_map([[[0,0],[1,0],[1,float('nan')]]],(32,32)) is None


@pytest.mark.parametrize("error",[PermissionError,TimeoutError,KeyboardInterrupt])
def test_export_resume_keeps_layers_and_previous_file(tmp_path,monkeypatch,error):
    from test_areas_splats import setup,fake
    src,dst=setup(tmp_path)
    doc=json.loads(src.read_text())
    doc['tamanho']=[640,360]
    doc['areas']['p'].update(tipo='objeto',recorte=dict(arquivo='p.npz',parte='mask',lados=[5,3]))
    np.savez(tmp_path/'p.npz',mask=np.packbits(np.array([[0]*15]*4+[[1]*15]*4,dtype='u1'),axis=1))
    src.write_text(json.dumps(doc))
    dst.write_bytes(b'safe')
    def learn(video,d,cache,**kw):
        assert (kw['more'].max()==2)==(d['primeiro_quadro']==14)
        if d['primeiro_quadro']==14:raise error
        return fake(video,d,cache,**kw)
    monkeypatch.setattr(film,'learn',learn)
    with pytest.raises(error):splats.export('',src,dst,tmp_path)
    assert dst.read_bytes()==b'safe'
    monkeypatch.setattr(film,'learn',fake)
    assert len(splats.export('',src,dst,tmp_path))==2


def test_binary_255_keeps_legacy_path():
    masks=((pair()!=0)*255).astype('u1')
    human=np.zeros_like(masks)
    union,ids=L.combine(human,masks)
    assert ids is None
    np.testing.assert_array_equal(union,masks>0)


def test_body_rim_respects_distinct_object_with_sparse_keys():
    labels=pair()
    labels[2,13:16,10:20]=1
    z=np.ones((2,32,40),'f')*9
    new=np.ones_like(z)*2
    a=L.protect(z,new,labels,[0,2])
    assert a[1,14,19]==2 and a[1,14,20]==9 and a[0,14,19]==9
    assert L.protect(z,new,None,[0,2]) is new


def test_non_dict_area_is_not_one_more_body():
    assert L.build(dict(areas={'a':None},quadros=3),None,(20,16))==(None,{})


@pytest.mark.parametrize("mode",["move","stuck","occluded","flash","depth","reversed","zoom","edge","unsupported"])
def test_ambiguous_flow_stays_on_its_plane(monkeypatch,mode):
    ids=pair()
    ids[:,6:26,4:36]=L.UNKNOWN
    z=np.full((2,32,40),4.,'f')
    dx=2. if mode!='stuck' else 0.
    m=fixture(monkeypatch,ids,z,dx)
    m.cam=film.G.Camera(dict(tamanho=[40,32],mundo=dict(
        rotacao_camera=[np.eye(3)]*3,origem_camera=np.zeros((3,3)),focal_px=[100]*3)),40,32)
    if mode=='occluded':m.owners[2]=0
    if mode=='flash':m.soft[0][:]=255
    if mode=='unsupported':m.cam=SimpleNamespace()
    if mode=='reversed':m.back[1]=m.go[1]
    if mode=='zoom':
        m.cam.f=np.array([80,100,120])
        x,y=m.grid
        def flow(f):return np.stack(((x-20)*f,(y-16)*f),-1)
        m.go=[flow(.25),flow(.2)]
        m.back=[flow(-.2),flow(-1/6)]
    if mode=='depth':
        m.depth[0]*=.2;m.depth[1]*=5
    i=0 if mode=='edge' else 1
    pix=np.array([[30,16],[16,14]])
    P=np.column_stack(((pix-[20,16])*.04,np.full(2,4.)))
    if mode=='unsupported':
        assert (L.tangent(m,i,[],pix,P)==0).all()
        return
    d=m.speed(i)(pix,P)
    expected=.08 if mode in ('move','depth','edge') else 0.
    np.testing.assert_allclose(d,np.array([[expected,0.,0.]]*2),atol=1e-5)


def test_thin_coverage_uses_evidence_not_hidden_pixels():
    im=np.zeros((80,126,3),np.uint8)
    labels=np.zeros(im.shape[:2],np.uint8)
    labels[8:19,10:118]=2; labels[30:60,12:42]=3
    labels[26:34,49:122]=255; labels[62:70,12:116]=1
    im[::2]=110
    m=L.fine_edges(labels,labels>0,im)
    assert 10<int(m.sum())<=200 and set(labels[m])=={2}
    assert not m[1::3,1::3].any()
    for a,b,c in [(None,labels>0,im),(labels,labels<0,im),(labels,labels>0,im*0)]:
        assert not L.fine_edges(a,b,c).any()
    flow=np.ones((*labels.shape,2),'f')
    assert not L.fine_edges(labels,labels>0,im,skipped=True,flow=flow*.1).any()
    assert L.fine_edges(labels,labels>0,im,skipped=True,flow=flow).any()
    assert np.array_equal(m,L.fine_edges(labels,labels>0,im))

@pytest.mark.parametrize("light,owners,skip",[(True,True,True),(False,False,True),(False,True,True),(False,True,False)])
def test_detail_schedule_never_observes_held_frame(light,owners,skip):
    shape=(5,64,64)
    ids=np.zeros(shape,'u1');ids[:,10:15,4:55]=2
    frames=np.zeros(shape+(3,),'u1');frames[:,::2]=100
    original=[0,3,4];calls=[]
    def seed(cam,fs,t,z,where,step,life,m,speed):
        calls.append((t,step));return {'opacity':np.array([1.])}
    fake=SimpleNamespace(seeds=seed,merge=lambda a:a[0])
    motion=SimpleNamespace(at=lambda t:None,speed=lambda t:None,go=np.ones(shape+(2,),'f'),owners=ids if owners else None)
    _,fine=film.motion_seeds(fake,None,frames,motion,ids,lambda t:ids[t]>0,original,[1,2,3],light,[2],fill_gaps=skip)
    assert not any(i==2 for i,_ in calls)
    assert [j for j,step in calls if step>1]==original
    assert (fine>0)==(owners and not light)
    assert ((1,1) in calls)==(owners and not light and skip)

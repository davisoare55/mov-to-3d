import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'/'mov_to_3d_engine'))
from areas_perspective import propose,background_lines,segments
import cv2


def test_rigid_projection():
    v=np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]])
    p=np.array([[55,52],[155,52],[155,152],[55,152]])
    lines=np.stack([p,np.roll(p,1,axis=0)],1)
    args=(v,np.eye(3),np.array([0,0,4]),200,np.array([100,100]),[[0,1,2,3]])
    delta,err,project,n=propose(*args,lines)
    assert n==4 and np.linalg.norm(err(delta))<np.linalg.norm(err(np.zeros(6)))
    assert propose(*args,lines[::2]) is None
    assert propose(*args,None) is None
    assert segments(np.zeros((100,100),np.uint8),np.zeros((100,100),np.uint8),cv2.createLineSegmentDetector()) is None


def test_mobile_and_static(tmp_path):
    m=np.zeros((2,100,100),np.uint8)
    m[:,:,:50]=1
    np.savez(tmp_path/'m.npz',m0=np.packbits(m.reshape(2,-1),axis=1))
    area=dict(recorte=dict(arquivo='m.npz',parte='m0',lados=[100,100]),fixo=[dict(estado='fixo',tomada=0,movel_desde=1)])
    data=dict(areas={'phone':area},tamanho=[100,100],primeiro_quadro=12,mundo=dict(tomada=[0,0]))
    row=np.array([[10,0,10,90],[90,0,90,90]])
    out=background_lines(data,tmp_path,[12,13],[row,row])
    assert len(out[0])==2 and np.array_equal(out[1],row[1:])
    assert background_lines(data,None,[12],[row])[0] is row


def test_no_new_flicker():
    from areas_perspective import steadier
    block=np.zeros((5,4,2))
    assert not steadier(block,np.ones((4,2)))
    block[2]=2
    assert steadier(block,np.zeros((4,2)))


def test_window_preserves_shot_boundaries_and_hidden_frames():
    from areas_perspective import window_fit
    v=np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]])
    R=np.tile(np.eye(3),(5,1,1));t=np.tile([0.,0.,4.],(5,1));t[2,0]=.1
    screen=(v+t[:,None])[:,:,:2]*25
    mask=np.zeros((5,100,100),np.uint8);mask[:,25:76,25:76]=1
    bits=np.packbits(mask.reshape(5,-1),axis=1)
    def run(shots,skip):
        world=dict(centro_px=[50,50],tomada=shots,focal_px=[100]*5)
        return window_fit(dict(R=R.tolist(),t=t.tolist()),v,[[0,1,2,3]],world,screen.copy(),bits,[100,100],[100,100],skip,{})
    assert not run([0,0,0,1,1],set())
    assert not run([0]*5,{2})
    assert run([0]*5,set())


def test_cropped_phone_and_compact_bottle():
    from areas_oblique import planes,pose,axial
    row=planes(np.array([[95,1276],[315,1106],[417,1181],[335,1277]]),720,1280,True)
    v=np.array([[-.06,-.13,0],[.06,-.13,0],[.06,.13,0],[-.06,.13,0]])
    R,t=pose(row,1145,np.array([360,640]),v,True)
    assert np.allclose(R.T@R,np.eye(3)) and np.linalg.det(R)>.999
    assert ((v@R.T+t)[:,2]>0).all()
    masks=np.zeros((9,120,120),np.uint8)
    for m in masks:cv2.circle(m,(60,60),30,1,-1)
    g=dict(vertices=[[-.04,-.15,0],[.04,.15,0]],R=[np.eye(3).tolist()]*9,t=[[0,0,2]]*9,quadros_interpolados=[3,4,5])
    axial(g,masks,[400]*9,np.array([60,60]),[0]*4+[1]*5)
    assert 'inclinacao_estimada' not in g
    axial(g,masks,[400]*9,np.array([60,60]),[0]*9)
    assert g['R'][4][2][1]<-.9


def test_panel_depth_stays_within_shot(monkeypatch):
    import areas_oblique as ob
    import areas_perspective as ap
    v=np.zeros((16,3))
    v[0]=[-1,-1,0]
    v[11]=[1,0,0]
    g=dict(vertices=v.tolist(),R=[None]*12,t=[None]*12,sem_suporte=[5])
    monkeypatch.setattr(ob,'planes',lambda *a: np.array([[40.,40.],[30.,0.],[0.,30.]]))
    monkeypatch.setattr(ob,'pose',lambda row,f,c,v,phone,slope: (np.eye(3),np.array([slope,0.,10.])))
    monkeypatch.setattr(ap,'overlap',lambda *a: 1.)
    ob.align(g,np.full((12,1250),255,np.uint8),(100,100),np.full(12,100.),np.array([50.,50.]),np.array([0]*6+[1]*6),False)
    assert g['t'][5] is None and 5 not in g['plano_estimado']
    assert all(np.isclose(g['t'][j][0],.55) for j in g['plano_estimado'])
    assert len(g['plano_estimado'])==11


def test_axial_view_keeps_existing_rotation():
    from areas_oblique import axial
    masks=np.zeros((9,120,120),np.uint8)
    for m in masks:cv2.circle(m,(60,60),30,1,-1)
    rotation=[[1,0,0],[0,0,1],[0,-1,0]]
    g=dict(vertices=[[-.04,-.15,0],[.04,.15,0]],R=[rotation]*9,t=[[0,0,2]]*9,quadros_interpolados=[3,4,5])
    axial(g,masks,[400]*9,np.array([60,60]),[0]*9)
    assert g['R']==[rotation]*9 and 'inclinacao_estimada' not in g


def test_phone_long_edge_cut_does_not_shorten_shape():
    from areas_oblique import planes,pose
    v=np.array([[-.06,-.13,0],[.06,-.13,0],[.06,.13,0],[-.06,.13,0]])
    fits=[]
    for h in (1200,1280):
        p=np.array([[315-(h-1106)*1.2,h-1],[315,1105],[417,1181],[386,h-1]])
        row=planes(p,720,h,True)
        assert np.isclose(np.linalg.norm(row[2]),1)
        fits.append(pose(row,1145,np.array([360,640]),v,True))
    assert np.allclose(fits[0][0],fits[1][0]) and np.allclose(fits[0][1],fits[1][1])


def test_foreground_during_sparse_camera_reentry():
    from areas_target import movers,without
    tracks=np.full((2,5,2),16.,dtype=float)
    tracks[1]=2
    data=dict(tracks=tracks,cls=np.zeros(2,int),size=np.array([32,32]))
    m=np.zeros((5,32,32),bool)
    m[1:4,12:20,12:20]=True
    row=dict(m=m,tem=m.any((1,2)),escala=1)
    result=without(data,[row],[])
    assert np.isnan(result['tracks'][0,1:4]).all()
    assert np.isfinite(result['tracks'][0,[0,4]]).all()
    person=dict(shape=(32,32),frames=[2],obj=[[0,0,.9]],obj_masks=[np.packbits(m[2])])
    r=movers(data,[person],[],[])
    assert np.isnan(r['tracks'][0,2]).all()
    assert np.isfinite(r['tracks'][1]).all() and np.isfinite(tracks).all()


def test_bidirectional_clipped_and_missing():
    from areas_oblique import bidirectional
    rect=np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]])
    v=np.tile(rect,(4,1))
    g=dict(vertices=v.tolist(),R=[np.eye(3).tolist()]*4,t=[[.8,0,4]]*4,sem_suporte=[2])
    m=np.zeros((4,240,240),np.uint8)
    m[:3,60:181,132:]=1
    bidirectional(g,np.packbits(m.reshape(4,-1),axis=1),(240,240),[240]*4,np.array([120,120]),[0,0,0,1],False)
    assert g['t'][2:]==[[.8,0,4]]*2
    assert g['vertices']==v.tolist()
    assert set(g['plano_estimado'])=={0,1}
    assert all(np.isclose(np.linalg.det(r),1) for r in g['R'])


def test_arm_crossing_only_excludes_overlapping_background():
    from areas_target import exclude_arms
    body=np.zeros((3,33,2));scores=np.zeros((3,33))
    body[:,13]=[10,50];body[:,15]=[90,50];scores[1:,13:16]=.9
    body[2,15]=np.nan
    tracks=np.full((3,3,2),50.);tracks[2,:,1]=70
    data=dict(body=body,body_score=scores,tracks=tracks,cls=np.array([0,1,0]),size=[100,100])
    out=exclude_arms(data)['tracks']
    assert np.where(np.isnan(out[:,:,0]))[0].tolist()==[0]
    assert np.isnan(out[0,1]).all() and np.isfinite(tracks).all()


def test_silhouette_bridge_respects_cuts_and_lost_observations():
    from areas_target import movers
    tracks=np.full((2,7,2),16.)
    tracks[1,3]=np.nan
    data=dict(tracks=tracks,cls=np.zeros(2,int),size=np.array([32,32]))
    m=np.zeros((32,32),bool);m[12:20,12:20]=True
    people=[dict(shape=m.shape,frames=[1,5],obj=[[0,0,.9],[1,0,.9]],obj_masks=[np.packbits(m)]*2)]
    out=movers(data,people,[],[])['tracks']
    assert np.isnan(out[0,1:6]).all() and np.isfinite(out[0,[0,6]]).all()
    assert np.isfinite(out[1,[2,4]]).all()
    assert np.isfinite(movers(data,people,[3],[])['tracks'][0,2:5]).all()

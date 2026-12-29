from collections import Counter

import cv2
import numpy as np

from mov_to_3d_engine.areas_bottle import fit


def bottle(angle):
    p = np.array([[-8,-60],[8,-60],[8,-24],[20,0],[20,60],[-20,60],
                  [-20,0],[-8,-24]])
    c, s = np.cos(angle), np.sin(angle)
    poly = np.rint(p @ [[c,-s],[s,c]]+90).astype('int32')
    return cv2.fillPoly(np.zeros((180,180),'uint8'), [poly], 1)


def test_rigid_bottle_and_occlusion():
    angles = np.linspace(-.4, 2., 10)
    masks = np.array([bottle(a) for a in angles])
    masks[0,80:96] = 0
    masks[1,3:7,3:7] = 1
    v, f, poses = fit(masks)
    assert np.allclose(v[:,1].min(), -.5) and np.allclose(v[:,1].max(), .5)
    assert v[v[:,1]<-.35,0].max() < .6*v[:,0].max()
    edges = Counter(tuple(sorted(e)) for face in f
                    for e in zip(face, face[1:]+face[:1]))
    assert set(edges.values()) == {2}
    assert np.allclose(np.array(poses)[:,:3], [90,90,120], atol=3)
    assert np.allclose(np.array(poses)[:,3], angles, atol=.06)


def test_missing_masks_and_reacquisition():
    empty = np.zeros((180,180),'uint8')
    v, f, poses = fit([empty])
    assert v.shape == (0,3) and not f and poses == [None]
    _, _, poses = fit([bottle(2.4), empty, bottle(.4)])
    assert poses[1] is None and abs(poses[2][3]-.4) < .05


def test_profile_separate_from_observations(tmp_path):
    from mov_to_3d_engine.areas_profiles import attach
    masks=np.stack([bottle(.1)]*12)
    masks[4:6]=0
    np.savez(tmp_path/'target.npz',m0=np.packbits(masks.reshape(12,-1),axis=1))
    area=dict(nome='bottle',geometria={'metodo':'box'},t=[[0,0,2]]*12,
              recorte=dict(arquivo='target.npz',parte='m0',lados=[180,180]),estado=['estimada']*12)
    data=dict(areas={'Bottle_1':area},quadros=12,tamanho=[180,180],fps=30,
              mundo=dict(tomada=[0]*12,focal_px=[300]*12))
    attach(data,tmp_path)
    g=area['geometria']
    assert g['metodo']=='perfil' and g['quadros_interpolados']==[4,5]
    assert area['estado']==['estimada']*12 and area['t']==[[0,0,2]]*12
    np.testing.assert_allclose(np.linalg.det(g['R']),1,atol=1e-6)
    data['mundo']['tomada'][6:]=[1]*6
    attach(data,tmp_path)
    assert area['geometria'] is g


def test_short_loss_does_not_reverse_neck():
    blank=np.zeros((180,180),'uint8')
    masks=[bottle(-.4)]+[blank]*5+[bottle(np.pi-.62),bottle(-.65)]
    _,_,poses=fit(masks)
    assert poses[1:6]==[None]*5
    assert np.allclose([p[3] for p in poses[-2:]],[-.62,-.65],atol=.06)
    _,_,slow=fit(masks,fps=10)
    assert np.cos(slow[6][3])<0
    _,_,real=fit([bottle(x) for x in np.linspace(0,np.pi,20)])
    assert abs(real[-1][3]-np.pi)<.06

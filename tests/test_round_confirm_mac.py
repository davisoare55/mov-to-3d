from areas import confirm_round
from areas_interaction import proposals

def test_retry():
    first = [('ball',dict(frames=[0,35],obj=[[0,0,.8]]))]
    def search(keys, frames):
        assert keys==['ball'] and frames == [0,9,18,26,35]
        return [('ball',dict(frames=frames,obj=[[0,0,.8],[2,0,.9]]))]
    assert not proposals(first,[])
    assert proposals(confirm_round(first,[],36,[],search),[])
    for exception in (TimeoutError, RuntimeError, ValueError):
        def fail(*args):
            raise exception
        assert confirm_round(first,[],36,[],fail)==first
    for names, cuts, n in [(['ball'],[],36),([],[5],36),([],[],4)]:
        assert confirm_round(first,names,n,cuts,None)==first
    assert not proposals(confirm_round(first,[],36,[],lambda *_:first),[])

def test_cylinder_mask_and_guard(tmp_path):
    import numpy as np
    import cv2
    from areas_cuboid import refine
    from areas_place import _can
    mask=np.zeros((160,160),np.uint8)
    cv2.rectangle(mask,(53,30),(107,130),1,-1)
    np.savez(tmp_path/'x.npz',m=np.tile(np.packbits(mask),(8,1)))
    a=dict(nome='can',tipo='objeto',movimento='rigido',recorte=dict(arquivo='x.npz',parte='m',lados=[160,160]),geometria=dict(metodo='cilindro',vertices=_can(.8,3,np.zeros(3)).tolist()),estado=['medida']*8,R=[np.eye(3).tolist()]*8,t=[[0,0,2]]*8)
    d=dict(quadros=8,tamanho=[160,160],areas={'a':a},mundo=dict(tomada=[0]*8,focal_px=[200]*8,centro_px=[80,80]))
    a['forma_rigida']='cilindro'
    refine(d,tmp_path,'unused')
    assert 'R' not in a['geometria']
    del a['forma_rigida']
    refine(d,tmp_path,'unused')
    g=a['geometria']
    assert g['encaixe_contorno'][1]>.85 and len(g['vertices'])==264 and len(g['R'])==8
    refine(d,tmp_path,'unused')
    assert a['geometria'] is g

def test_bounce():
    from areas_continuity import stabilize_rigid
    import numpy as np
    from types import SimpleNamespace
    t=np.array([[0,y,100] for y in (0.,16.,31.,18.,6.)])
    a=dict(forma_rigida="esfera",movimento="rigido",R=np.repeat(np.eye(3)[None],5,axis=0),t=t.copy(),centro=t.copy(),estado=['detectada']*5,erro_px=[.5]*5)
    stabilize_rigid(a,{},SimpleNamespace(f=100,shots=lambda n:[0]*n))
    np.testing.assert_allclose(a['t'][2],t[2])

def test_reappear():
    old=[('ball',dict(frames=[0,28,55,83],obj=[[0,0,.74],[3,0,.81]]))]
    def search(keys, frames):
        assert len(frames)==7 and set(old[0][1]['frames'])<=set(frames)
        return [('ball',dict(frames=frames,obj=[[1,0,.87],[6,0,.81]]))]
    assert proposals(confirm_round(old,[],84,[],search),[])
    assert confirm_round(old,[],84,[20],search)==old

def test_axial():
    from areas_axial import surface,step
    import numpy as np
    angles=np.linspace(-.45,.45,11)
    xyz=np.c_[np.sin(angles),angles,5-np.cos(angles)]
    uv=xyz[:,:2]*300/xyz[:,2:]
    theta,_,keep=surface(uv,np.eye(3),np.array([0,0,5]),300,np.zeros(2),1,2)
    assert keep.all() and np.allclose(np.sin(theta),np.sin(angles))
    blank=np.zeros((120,120),np.uint8)
    assert step(blank,blank,[blank,blank],None,None,None,None) is None

def test_sphere_texture_rotation():
    import numpy as np
    from areas_axial import match_texture
    from scipy.spatial.transform import Rotation
    pp=np.array([80.,80.]);t=np.array([0.,0.,5.]);f=260.
    rays=np.dstack([(np.indices((160,160))[j]-80.)/f for j in (1,0)]+[np.ones((160,160))])
    den=(rays*rays).sum(2);det=25-24*den
    xyz=rays*((5-np.sqrt(np.maximum(det,0)))/den)[:,:,None]-t
    mask=(det>.12).astype(np.uint8)
    def view(rot):
        x,y,z=(xyz@Rotation.from_rotvec(rot).as_matrix()).transpose(2,0,1)
        return ((120+45*np.sin(x*14)+40*np.sin(17*y+z*7)+24*np.sin(z*24))*mask).astype('uint8')
    pose=(np.eye(3),t,f,pp)
    for axis in np.eye(3):
        angle=axis*.09
        ans=match_texture(view(angle*0),view(angle),(mask,mask),(pose,pose),1.)
        assert ans and np.linalg.norm(ans[0]-angle)<.022
    blank=mask*100
    assert match_texture(blank,blank,(mask,mask),(pose,pose),1.) is None

def test_do_not_replace_grip():
    from areas_axial import refine_spin
    g=dict(metodo='esfera_cone_tangente',apoio_mao=[dict(quadro=2)])
    refine_spin(dict(geometria=g),{},None,None)
    assert g==dict(metodo='esfera_cone_tangente',apoio_mao=[dict(quadro=2)])

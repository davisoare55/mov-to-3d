from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"/"mov_to_3d_engine"))
from areas_geometry import similarity, optical_residuals
from areas_solve import object_support, LIVING
from areas_people import joint_links


def test_map():
    x=np.random.default_rng(8).normal(size=(80,3))
    y=x[:,[1,2,0]]*1.9+2
    y[0]+=4
    a=similarity(x,y)
    np.testing.assert_allclose(a["escala"],1.9)
    np.testing.assert_allclose(x[1:]@a["R"].T*a["escala"]+a["t"],y[1:])
    assert similarity(x,x[::-1]) is None
    assert similarity(x,-x) is None
    x[:,2]=0
    assert similarity(x,x) is None


def test_lens():
    x=np.random.default_rng(1).uniform(-200,200,(100,2))
    hold=np.arange(100)%4==0
    for name,f in [("zoom",x),("radial",x*np.sum((x/400)**2,axis=1)[:,None]),
                   ("varredura",np.column_stack((x[:,1],np.zeros(len(x)))))]:
        k,e=optical_residuals(x,x+.03*f,0,400,hold)[name]
        assert abs(k-.03)<1e-7 and e.max()<1e-6
    assert not optical_residuals(x,x,0,400,~hold)


def test_rim_and_line():
    m=np.zeros((80,80),bool)
    m[5:75,30:33]=True
    assert object_support(m,"needle").sum()==68 and not object_support(m,"box").any()
    m[5:75,5:75]=True
    for name in ["mirror","glass","screen"]:
        a=object_support(m,name)
        assert a[5,40] and not a[40,40] and not a[0,40]
    assert {"smoke","fire","fabric"}<=LIVING


def test_joint():
    n=30
    p=np.zeros((n,33,2))
    p[:,11,0]=100
    p[:,16,0]=60
    b=dict(tipo="corpo",pontos2d=p,pontos3d=np.ones((n,33,3)),visivel=np.ones((n,33)),estado=["medida"]*n)
    h=dict(tipo="mao",pontos2d=p[1:,:1],pontos3d=np.ones((n-1,1,3))*1.5,inicio=1,estado=["detectada"]*(n-1))
    a=dict(Corpo=b,Mao=h)
    d=dict(n=n,black=np.arange(n)==10)
    links=joint_links(a,d,[20])
    assert [v["quadros"] for v in links]==[[1,9],[11,19],[20,29]]
    assert all(v["erro_relativo_teste"][1]==0 for v in links)
    assert not joint_links(dict(a,Corpo_2=b),d,[])
    p[:,16,0]=2
    assert not joint_links(a,d,[])


def test_return_depth_required():
    from areas_space import revisits
    from areas_solve import Lens, Depth
    lens=Lens([320,220],300)
    lens.cuts=[5]
    img=np.random.default_rng(4).integers(0,255,(220,320),dtype=np.uint8)
    d=dict(place_frames=[1,7],place_gray=[img,img],place_mask=np.full((2,220,320),255,np.uint8))
    z=np.ones(img.shape)
    z[:,160:]=2
    depth=Depth(dict(depth_frames=np.array([1,7]),depth=np.stack([z,1.5*z])),lens,10)
    key="candidato_3d_camera_a_camera"
    r=revisits(d,[5],depth,300)[0]
    np.testing.assert_allclose(r[key]["escala"],1.5)
    depth.f[1]=8
    assert key not in revisits(d,[5],depth,300)[0]


def test_join_confirmed_on_other_views():
    from areas_geometry import join_maps
    pts=np.random.default_rng(5).normal(size=(180,3))
    x,y=pts[:90],pts[90:]
    a,b=2*x+3,2*y+3
    j=join_maps(x,b,(x,a),(y,b))
    np.testing.assert_allclose(j["pontos"],np.vstack([a,b]),atol=1e-8)
    assert join_maps(x,b,(x,a),(y,y)) is None
    assert join_maps(x,b,(x,a),(y[:10],b[:10])) is None
    assert join_maps(x,b,(x,a),(y,b[::-1])) is None

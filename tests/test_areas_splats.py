import sys,json,hashlib
from pathlib import Path
import pytest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"/"mov_to_3d_engine"))
import areas_splats as A


def setup(tmp_path):
    src=tmp_path/"in.json"
    src.write_text(json.dumps(dict(quadros=8,primeiro_quadro=10,cortes=[4],
        areas=dict(Camera={},Cenario={},p=dict(inicio=3,fixo=[dict(tomada=1,movel_desde=6)])),
        mundo=dict(tomada=[0]*4+[1]*4,origem_camera=[[0,0,0]]*8,
                   rotacao_camera=[np.eye(3).tolist()]*8,focal_px=[200]*8))))
    return src,tmp_path/"out.ta4d"


def fake(video,d,cache,tick=None,hold_width=0,more=None):
    start=d['primeiro_quadro']
    assert not d['cortes'] and d['quadros']==4
    if start==14:
        assert d['areas']['p']['inicio']==-1 and d['areas']['p']['fixo'][0]['movel_desde']==2
    else:
        assert 'p' not in d['areas']
    s=dict(xyz=np.array([[start,0,2.]]),color=np.array([[.2,.3,.4]]),opacity=np.array([.8]),
           R=np.eye(3)[None],scale=np.array([[.2,.3,.4]]),pixel=np.zeros(1))
    two=lambda v:np.repeat(np.asarray(v),2,0)
    brief=dict({k:two(v) for k,v in s.items()},v=np.array([[1,0,0],[0,1,0.]]),born=np.array([0,3.]),life=np.array([.3,.3]),label=np.array([1,2]))
    return dict(fixed=s,brief=brief,info={})


def test_two_shots_and_life(tmp_path,monkeypatch):
    src,dest=setup(tmp_path)
    monkeypatch.setattr(A.F,'learn',fake)
    r=A.export('',src,dest,tmp_path)
    raw=dest.read_bytes()
    assert raw[:8]==b'TA4D0002' and raw[8:40]==hashlib.sha256(src.read_bytes()).digest() and len(r)==2
    index=np.frombuffer(raw,'<u4',32,44).reshape(8,4)
    rows=np.frombuffer(raw,'<f4',offset=44+16*8).reshape(-1,19)
    assert list(index[:,0])==[0]*4+[3]*4 and list(index[:,3])==[1,0,0,1]*2
    assert list(index[[0,3,4,7],2])==[1,2,4,5]
    assert rows[0,0]==10 and rows[3,0]==14 and rows[0,15]==0
    assert list(rows[[1,2,4,5],14])==[0,3,4,7]          # instante no trecho inteiro
    np.testing.assert_allclose(rows[0,3:13],[.04,0,0,.09,0,.16,.4,.3,.2,.8],rtol=1e-6)
    np.testing.assert_allclose(rows[1,15:],[.3,1,0,0],rtol=1e-6)


@pytest.mark.parametrize('failure',[TimeoutError,PermissionError,KeyboardInterrupt])
def test_resume(tmp_path,monkeypatch,failure):
    src,dest=setup(tmp_path)
    dest.write_bytes(b'previous')
    def fail(video,d,cache,tick=None,hold_width=0,more=None):
        if d["primeiro_quadro"]>10:
            raise failure()
        return fake(video,d,cache)
    monkeypatch.setattr(A.F,'learn',fail)
    with pytest.raises(failure):
        A.export('',src,dest,tmp_path)
    assert dest.read_bytes()==b'previous'
    monkeypatch.setattr(A.F,'learn',fake)
    assert len(A.export('',src,dest,tmp_path))==2


def test_masks_follow_shots(tmp_path,monkeypatch):
    """O recorte do rastreio chega ao 4D já cortado por tomada; cache limpo não impede o 4D."""
    src,dest=setup(tmp_path)
    d=json.loads(src.read_text())
    d['areas']['p']['recorte']=dict(arquivo='../alvo-x.npz',parte='m0',lados=[5,3])
    src.write_text(json.dumps(d))
    m=np.zeros((8,3,5),bool)
    m[5,1,2]=True
    seen=[]
    monkeypatch.setattr(A.F,'learn',lambda *a,more=None,**k:seen.append(more) or fake(*a,**k))
    A.export('',src,dest,tmp_path)
    assert seen==[None,None]
    np.savez(tmp_path/'alvo-x.npz',m0=np.packbits(m.reshape(8,-1),1))
    seen.clear()
    A.export('',src,dest,tmp_path)
    assert [x.shape for x in seen]==[(4,3,5)]*2 and not seen[0].any() and seen[1][1,1,2] and seen[1].sum()==1


def test_light_is_opt_in(tmp_path,monkeypatch):
    src,out=setup(tmp_path)
    seen=[]
    def run(*args,light=False,**kw):
        seen.append(light)
        return fake(*args,**kw)
    monkeypatch.setattr(A.F,"learn",run)
    A.export("v",src,out,tmp_path,light=True)
    A.export("v",src,out,tmp_path)
    assert seen==[True,True,False,False]


def test_late_actor_across_cut(tmp_path):
    d=json.loads(setup(tmp_path)[0].read_text())
    d["areas"]["Corpo"]=dict(inicio=3,pontos2d=[[[i,i]] for i in range(3,8)],
        distancia_malha=dict(quadros=[3,4,5],meio=[2]*3,frente=[1]*3))
    assert A.segment(d,0,4)["pessoa"]["pontos2d"]==[[],[],[],[[3,3]]]
    assert A.segment(d,4,8)["pessoa"]["pontos2d"][0]==[[4,4]]

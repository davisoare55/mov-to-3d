"""Moving patches with a known displacement, scale, zoom, gap and hard cut."""
import copy
import json
import numpy as np
import cv2 as cv
import pytest
import areas_organic_flow as flow
from areas_layers import encode


def setup_scene(n=30):
    w,h=192,108
    random=np.random.default_rng(9302)
    tex=cv.GaussianBlur(random.integers(10,244,(78,120),np.uint8),(3,3),.7)
    frames=[]
    masks=np.zeros((n,h,w),np.uint8)
    uv=np.empty((n,5,2))
    for i in range(n):
        x=14+i
        im=np.full((h,w),18,np.uint8)
        im[14:92,x:x+120]=tex
        masks[i,14:92,x:x+120]=1
        uv[i]=[[x+11,30],[x+18,36],[x+23,31],[x+15,65],[x+53,60]]
        frames.append(im)
    rows=np.packbits(masks.reshape(n,-1),axis=1)
    record=dict(lados=[w,h],arquivo="contorno.npz",parte="m0")
    meta=encode(rows,record)
    visible=np.ones((n,5),int)
    visible[:9,4]=0
    shots=(np.arange(n)>=17).astype(int)
    C=np.zeros((n,3))
    C[:,0]=np.linspace(-.5,.5,n)
    c=[w/2,h/2]
    B=np.tile(np.eye(3),(n,1,1))
    zoom=np.linspace(1.,1.2,n)
    f=188.
    p=np.dstack(((uv-c)/f,np.ones_like(visible)))*1.5
    p[visible==0]=0.
    world=p.copy()
    world[:,:,2]*=zoom[:,None]
    world+=C[:,None,:]
    animal=dict(tipo="objeto",nome="dog",movimento="organico",pontos_vivos=p.tolist(),
                visivel=visible.tolist(),profundidade_lida=visible.tolist(),mundo=dict(pontos_vivos=world.tolist()),
                estado=["detectada"]*n,recorte=record,mascara_incorporada=meta)
    cam=dict(tomada=shots.tolist(),origem_camera=C.tolist(),rotacao_camera=B.tolist(),
             centro_px=c,focal_px=(f*zoom).tolist())
    d=dict(quadros=n,tamanho=[w,h],areas=dict(dog=animal),mundo=cam,focal_px=f,
           opcoes=dict(automatico=True,perfil="auto",apoios=True,deformaveis=True,recuperacao="auto"),cortes=[17])
    return d,frames


def check_new(monkeypatch,doc,frames):
    original=copy.deepcopy(doc)
    monkeypatch.setattr(flow,"read",lambda *a:frames)
    result=flow.apply(doc,None,"video.mp4")
    assert result["dog"]>20
    s=doc["areas"]["dog"]
    src=original["areas"]["dog"]
    summary=s["cobertura_organica"]
    old=np.asarray(src["visivel"],bool)
    new=np.asarray(s["visivel"],bool)
    m=summary["inicio_coluna"]
    assert new.shape[1]<=m+flow.COLUMNS
    assert new.sum()-old.sum()==result["dog"]
    assert new[:,:m][old].all()
    for block in [None,"mundo"]:
        u=s if block is None else s[block]
        v=src if block is None else src[block]
        np.testing.assert_array_equal(np.asarray(u['pontos_vivos'])[:,:m][old],np.asarray(v['pontos_vivos'])[old])
    assert not np.asarray(s["profundidade_lida"])[:,m:].any()
    assert not np.asarray(s["profundidade_lida"])[:,:m][~old].any()
    points=np.asarray(s["pontos_vivos"])
    c=doc["mundo"]["centro_px"]
    uv=points[...,:2]*doc["focal_px"]/np.maximum(points[...,2:],1.e-5)+c
    assert summary["faixas"] and summary["antecipadas"]
    safe=(new[1:,m:]&new[:-1,m:])
    diff=(uv[1:,m:]-uv[:-1,m:])[safe]
    np.testing.assert_allclose(np.median(diff,axis=0),[1,0],atol=.05)
    for j,(start,end) in enumerate(summary["faixas"],m):
        assert not (start<17<=end) and end-start>=4
        assert np.flatnonzero(new[:,j]).tolist()==list(range(start,end+1))
    assert s["estado"]==src["estado"]
    assert json.dumps(doc,allow_nan=False)
    again=copy.deepcopy(doc)
    assert flow.apply(doc,None,"video.mp4")=={}
    assert again==doc
    return new[:,m:]


def test_bidirectional_texture_without_erasing_prior_tracks(monkeypatch):
    check_new(monkeypatch,*setup_scene())


@pytest.mark.parametrize("issue",["missing","dark","repeated","gap","reentry","estimated"])
def test_no_invented_samples(monkeypatch,issue):
    d,images=setup_scene()
    body=d["areas"]["dog"]
    if issue in ("dark","repeated"):
        d["tempo"]=dict(alertas={("black" if issue=="dark" else "repeated"):[13]})
    elif issue=="gap":
        body["visivel"][13]=[0]*5
        body["profundidade_lida"][13]=[0]*5
    else:
        body["estado"][13]=dict(missing="ausente",reentry="incerta",estimated="estimada")[issue]
    new=check_new(monkeypatch,d,images)
    assert not new[13].any() and not (new[12]&new[14]).any()


@pytest.mark.parametrize("field,value",[
    ("travada",True),("manual",True),("fator_apoio",[.9]),("inicio",2),("escala_previa",2.),
    ("geometria",dict(faces=[[]])),("fixo",[dict(estado="fixo")]),("movimento","rigido"),
    ("nome","hand"),("nome","cell phone"),("nome","cable"),("nome","person")])
def test_ineligible_preserves_original(monkeypatch,field,value):
    d,_=setup_scene()
    d['areas']['dog'][field]=value
    monkeypatch.setattr(flow,"read",lambda *a:pytest.fail())
    before=copy.deepcopy(d)
    assert not flow.apply(d,None,"video.mp4")
    assert before==d


@pytest.mark.parametrize("field,value",[
    ("automatico",False),("recuperacao","off"),("apoios",False),("deformaveis",False),("perfil","manual")])
def test_respect_user_options(monkeypatch,field,value):
    d,_=setup_scene()
    d['opcoes'][field]=value
    monkeypatch.setattr(flow,"read",lambda *a:pytest.fail())
    assert not flow.apply(d,None,"video.mp4")


def test_textureless_and_wrong_world_transform(monkeypatch):
    d,images=setup_scene()
    monkeypatch.setattr(flow,"read",lambda *a:[np.zeros_like(q) for q in images])
    assert not flow.apply(d,None,"video.mp4")
    d['mundo']['origem_camera'][12][0]+=1
    monkeypatch.setattr(flow,"read",lambda *a:images)
    assert not flow.apply(d,None,"video.mp4")


@pytest.mark.parametrize("problem",[TimeoutError,OSError,RuntimeError])
def test_failure_midway_atomic_then_resume(monkeypatch,problem):
    d,images=setup_scene()
    d["areas"]["camel"]=dict(copy.deepcopy(d["areas"]["dog"]),nome="camel")
    saved=copy.deepcopy(d)
    original=flow.extend
    def interrupted(area,*args):
        if area["nome"]=="camel":
            raise problem
        return original(area,*args)
    monkeypatch.setattr(flow,"read",lambda *a:images)
    monkeypatch.setattr(flow,"extend",interrupted)
    with pytest.raises(problem):
        flow.apply(d,None,"video.mp4")
    assert d==saved
    monkeypatch.setattr(flow,"extend",original)
    assert set(flow.apply(d,None,"video.mp4"))=={"dog","camel"}


def test_missing_frames_close_decoder(monkeypatch):
    class Reader:
        closed=False
        def isOpened(self):return True
        def get(self,prop):return 0
        def read(self):return False,None
        def release(self):self.closed=True
    r=Reader()
    monkeypatch.setattr(flow.cv,"VideoCapture",lambda path:r)
    with pytest.raises(OSError):
        flow.read("mock",0,20,(128,72),(128,72))
    assert r.closed

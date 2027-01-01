"""Positive and negative controls for rigid/plane scale recovery."""
import json
import numpy as np
import pytest
import areas_tabletop as T
from areas_place import place


def clip(ratio=.76,lift=0.,swing=0.,speed=.24,side=0.,n=91,dimension=1.):
    # World units are arbitrary. An independently surveyed support and
    # noiseless measured silhouette determine the true relative scale.
    v=np.linspace(-1,1,n)
    c=np.c_[v*.45,np.sin(v*2)*swing+v*.1,np.cos(v)*.03]
    u=np.linspace(-.095,.095,5)
    p=np.array([[x,y,z] for x in u for y in [-.14,.14] for z in u])
    x=np.c_[speed*v+side,.62-.14-lift+0*v,2.15+v*.04]
    t=(x-c)/ratio
    cam=np.repeat(np.eye(3)[None],n,axis=0)
    rng=np.random.default_rng(321)
    plane=rng.uniform([-.92,.617,1.2],[.92,.623,3.1],(880,3))
    a=dict(tipo="objeto",movimento="rigido",pontos=(p/ratio*dimension).tolist(),
           R=cam.tolist(),t=(t*dimension).tolist(),centro=(t*dimension).tolist(),estado=['medida']*n,
           fixo=[dict(tomada=0,estado="movel")],distancia_camera=dict(valor=np.linalg.norm(t*dimension,axis=1).tolist()),
           geometria=dict(vertices=(p/ratio*dimension).tolist()))
    return dict(focal_px=800,quadros=n,opcoes=dict(apoios=True,solidos=True,recuperacao='auto'),
        mundo=dict(rotacao_camera=cam.tolist(),origem_camera=(c*dimension).tolist(),focal_px=[800]*n,tomada=[0]*n,
                   alinhamento=[dict(tomada=0,estado="automatico",rotacao=np.eye(3).tolist(),origem=[0,1.5*dimension,0])]),
        areas={'Camera':dict(tipo="camera",movimento="anda",estado=["medida"]*n),
               'Cenario':dict(tipo='cenario',pontos=(plane*dimension).tolist(),tomada_por_ponto=[0]*len(plane)),
               'Specimen':a}),x*dimension


@pytest.mark.parametrize("k",[.68,.82,1.19,1.43])
@pytest.mark.parametrize("size",[.03,1.,100.])
def test_scale_on_surveyed_support(k,size):
    d,truth=clip(k,swing=.036,dimension=size)
    a=d['areas']['Specimen'];before=json.loads(json.dumps(a))
    assert T.apply(d)==1 and T.apply(d)==0
    for key in before.keys()-{"distancia_camera"}:
        assert before[key]==a[key]
    assert abs(a['apoio_multivista']['fator']/k-1)<.001
    assert a["apoio_multivista"]["reservas"]>=30
    np.testing.assert_allclose(a["distancia_camera"]["valor"],np.linalg.norm(a["t"],axis=1)*k,rtol=.001)
    out=place(json.loads(json.dumps(d)))
    after=np.array(out["areas"]["Specimen"]["centro"])
    np.testing.assert_allclose(after+np.asarray(d['mundo']['origem_camera']),truth,atol=.002*size)
    # Optical projection, rotation, motion and the stored raw result must survive.
    old=np.array(before["centro"])
    np.testing.assert_allclose(after[:,:2]/after[:,2:],old[:,:2]/old[:,2:],atol=1e-12)


@pytest.mark.parametrize('mode',["float","beneath","already","right_scale","ambiguous","outside","steady",
    "no_2d_support","no_parallax","cut","predicted","mask_only","unknown","stale","zoom","manual","lock",
    "bad_map","depth","partial","held","no_foot","off","wrong_axis","short","nonrigid","bad_object",
    "stale_extrinsics","missing_camera","unverified_return","untrusted_alignment","impossible"])
def test_do_not_invent_contact(mode):
    d,_=clip(**{"float":dict(lift=.19),"beneath":dict(lift=-.23),"right_scale":dict(ratio=1.),
                   "outside":dict(side=1.3),"steady":dict(speed=0.),"short":dict(n=25)}.get(mode,{}))
    a=d["areas"]["Specimen"];m=d["mundo"];s=d["areas"]["Cenario"]
    if mode=="already":a["fator_apoio"]=[1.07]*d["quadros"]
    if mode=="ambiguous":a["ajuste_cenario"]=[{"aplicado":True}]
    if mode=="no_2d_support":s["pontos"]=[[x,y,1.6] for x,y,z in s["pontos"]]
    if mode=="no_parallax":
        for p in m['origem_camera']:p[1]=0
    if mode=="cut":m["tomada"][56]=2
    if mode=="predicted":a["estado"][30]="estimada"
    if mode=="mask_only":a["estado"][25]="detectada"
    if mode=="unknown":m["alinhamento"]=[]
    if mode=="stale":m["rotacao_camera"][42][0][0]=-1
    if mode=="zoom":m['focal_px'][49]=980
    if mode=="manual":a['manual']=True
    if mode=="lock":a['travada']=True
    if mode=="bad_map":s['tomada_por_ponto']=[]
    if mode=="depth":a["t"][40][1]+=1.
    if mode=="partial":a["malha_parcial"]=[None,{}]
    if mode=="held":a["contato"]=True
    if mode=="no_foot":d["opcoes"]["apoios"]=False
    if mode=="off":d["opcoes"]["recuperacao"]="off"
    if mode=="wrong_axis":m["alinhamento"][0]["rotacao"]=[[1,0,0]]*3
    if mode=="nonrigid":a["movimento"]="organico"
    if mode=="bad_object":a["geometria"]=None
    if mode=="stale_extrinsics":a["R"][21][1][1]=-1
    if mode=="missing_camera":d['areas']['Camera']['estado'][46]='ausente'
    if mode=="unverified_return":a["geometria"]["sem_suporte"]=[30]
    if mode=="untrusted_alignment":m["alinhamento"][0]["estado"]="horizonte"
    if mode=="impossible":a["t"][30]=[None,0,0]
    before=json.dumps(d)
    assert T.apply(d)==0
    assert json.dumps(d)==before

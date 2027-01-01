"""Occlusion and out-of-frame hypotheses must remain distinct from observations."""
from copy import deepcopy
import json
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot
import areas_hidden as H
from areas_quality import audit


def make(gap=9,first=0,rate=2.2):
    start=first+7
    end=start+gap
    n=end+8
    u=np.arange(n,dtype=float)
    lens=np.linspace(430.,570.,n)
    z=lens/500.
    camera=Rot.from_rotvec(np.column_stack([.005*u,.006*u,.003*u])).as_matrix()
    o=np.column_stack((.005*u,.016*np.sin(u/10.),.003*u))
    pts=np.column_stack([.022*u-.2,.002*u,4-.01*u])
    R=Rot.from_rotvec(np.column_stack([0*u,np.radians(171.+rate*u),0*u])).as_matrix()
    local=camera.transpose(0,2,1)
    r=local@R
    t=(local@(pts-o)[...,None])[...,0]
    r[:,2]/=z[:,None]
    t[:,2]/=z
    r[start:end]=np.nan
    t[start:end]=np.nan
    g=dict(vertices=[[-.2,-.2,-.2],[.2,-.2,-.2],[0,.2,-.2],[0.,0.,.2]],
           R=[x.tolist() if np.isfinite(x).all() else None for x in r[first:]],
           t=[x.tolist() if np.isfinite(x).all() else None for x in t[first:]],faces=[[0,1,2]])
    a=dict(tipo="objeto",movimento="rigido",inicio=first,geometria=g,
           estado=["medida"]*7+["ausente"]*gap+["medida"]*8,
           recuperacao=dict(modo="auto",eventos=[dict(estado="aceita",perda=start,referencia=start-1,retorno=end)]))
    doc=dict(quadros=n,fps=30.,tamanho=[640,360],focal_px=500.,cortes=[],
        opcoes=dict(apoios=True,recuperacao="auto",automatico=True),
        mundo=dict(rotacao_camera=camera.tolist(),origem_camera=o.tolist(),tomada=[0]*n,focal_px=lens.tolist()),
        areas=dict(Camera=dict(tipo="camera",estado=["medida"]*n),Alvo=a))
    return doc,a,start,end,pts,R


@pytest.mark.parametrize("gap,first,rate",[(1,0,0.),(10,2,-3.1),(18,0,2.2),(5,26,9)])
def test_reconstruct_behind_occluder_and_zoom(gap,first,rate):
    d,a,start,end,xyz,rotation=make(gap,first,rate)
    orig=deepcopy(a);w=d["mundo"]
    assert H.apply(d)=={"Alvo":gap}
    rendered=deepcopy(a)
    bridge=rendered["geometria"].pop("continuidade")
    assert rendered==orig and H.apply(d)=={}
    for idx,row in enumerate(bridge):
        i=idx+start
        assert row["quadro"]==i and row["fonte"]=="retorno_verificado"
        assert .05<row["suporte"]<1
        z=w["focal_px"][i]/500
        r=np.asarray(row["R"]);r[2]*=z
        x=np.asarray(row["t"]);x[2]*=z
        np.testing.assert_allclose(w["rotacao_camera"][i]@x+w["origem_camera"][i],xyz[i],atol=1.e-8)
        np.testing.assert_allclose(w["rotacao_camera"][i]@r,rotation[i],atol=1.e-8)
    assert bridge[gap//2]["suporte"]<=bridge[0]["suporte"]
    check=audit(a)
    assert check["oclusao"]==check["estimados"]==gap
    assert check["medidos"]+check["retomados"]==15
    assert check["residuos"]["medidos"]["amostras"]==0
    json.dumps(d,allow_nan=False)


@pytest.mark.parametrize("issue",["cut","shots","manual","lock","contact","previous","duplicate","unknown","wrong",
    "step","turn","scale","lost_camera","blocked","disabled","no_shared","no_auto","long","invalid","zero","stuck","partial","bad_index"])
def test_respect_measurements_and_conflicting_evidence(issue):
    d,a,l,r,_,_=make(35 if issue=="long" else 8)
    g=a["geometria"]
    if issue=="cut":d["cortes"]=[l+2]
    if issue=="shots":d["mundo"]["tomada"][l]=1
    if issue=="manual":a["manual"]=True
    if issue=="lock":a["travada"]=True
    if issue=="contact":g["apoio_mao"]=[dict(quadro=l)]
    if issue=="previous":g["continuidade"]=[dict(quadro=l)]
    if issue=="unknown":a["recuperacao"]={}
    if issue=="wrong":a["recuperacao"]["eventos"][0]["estado"]="sem_acordo"
    if issue=="duplicate":a["recuperacao"]["eventos"].append(dict(estado="recusada",retorno=r))
    if issue=="step":g["t"][r][0]+=2
    if issue=="turn":g["R"][r]=np.diag([-1.,-1.,1.]).tolist()
    if issue=="scale":a["fator_apoio"]=[1.]*d['quadros'];a["fator_apoio"][l]=3
    if issue=="lost_camera":d["areas"]["Camera"]["estado"][l]="estimada"
    if issue=="blocked":g["quadros_interpolados"]=[l-1]
    if issue=="disabled":d["opcoes"]["recuperacao"]="off"
    if issue=="no_shared":d["opcoes"]["apoios"]=False
    if issue=="no_auto":d["opcoes"]["automatico"]=False
    if issue=="invalid":g["R"][l-2]=None
    if issue=="zero":d["mundo"]["focal_px"][l]=0
    if issue=="stuck":a["fixo"]=[dict(estado="fixo")]
    if issue=="partial":a["estado"][l]="medida"
    if issue=="bad_index":a["inicio"]=-2
    old=deepcopy(a)
    assert H.apply(d)=={} and old==a


@pytest.mark.parametrize("change",["none","stationary","unknown","edge_reversed","bad_cam","too_fast"])
def test_unsupported_prediction_decays_and_stops(change):
    d,a,l,r,_,_=make()
    a["recuperacao"]={}
    d["mundo"]["rotacao_camera"]=[np.eye(3).tolist()]*d["quadros"]
    d["mundo"]["origem_camera"]=[[0.,0.,0.]]*d["quadros"]
    d["mundo"]["focal_px"]=[500.]*d["quadros"]
    a["caixas"]=[[i,600+3*i,70,622+3*i,130] for i in range(l)]
    for i in range(l):
        a["geometria"]["t"][i]=[2.33+.035*i,0.,4.]
        a["geometria"]["R"][i]=np.eye(3).tolist()
    if change=="stationary":
        for i,b in enumerate(a["caixas"]): b[1:]=[610,70,640,130]
    if change=="edge_reversed":a["caixas"][-1][1]=580
    if change=="unknown":a.pop("caixas")
    if change=="bad_cam":d["areas"]["Camera"]["estado"][l+1]="ausente"
    if change=="too_fast":a["geometria"]["t"][l-1][0]+=2
    rows=H.track(d,a)
    if change!="none":
        assert not rows
        return
    assert len(rows)==4 and all(x["fonte"]=="saida_prevista" for x in rows)
    assert np.max(np.diff([p["suporte"] for p in rows]))<0
    assert all(p["quadro"]<r for p in rows)
    # No hidden samples, including future measurements, affect a one-sided forecast.
    a['geometria']['R'][r:]=[None]*8
    assert H.track(d,a)==rows

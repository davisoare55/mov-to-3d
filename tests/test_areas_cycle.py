import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"/"mov_to_3d_engine"))
import areas_cycle as A
from areas_static import classify,apply_fixed
from areas_solve import Lens


def setup_scene(still=False):
    lens=Lens([960,540],750)
    n=48
    C=np.zeros((n,3))
    if not still:
        C[:,0]=np.linspace(0,.35,n)
    R=np.tile(np.eye(3),(n,1,1))
    X=np.array([[i*.035,j*.035,2.] for i in range(-7,8) for j in range(-6,7)])
    O=lens.project(X[:,None]-C)
    cam=dict(R=R,t=-C,X=X,zoom=np.ones(n),d=np.zeros(O.shape[:2]))
    return dict(cls=np.zeros(len(X)),tracks=O),cam,lens


def test_split_and_isolation():
    d,c,l=setup_scene()
    train,hold=A.split(d)
    assert len(train["tracks"])+len(hold)==len(d["tracks"])
    assert not set(train["tracks"][:,0,0]+10000*train["tracks"][:,0,1])&set(hold[:,0,0]+10000*hold[:,0,1])
    c["X"]=c["X"][train["indice_original"]]
    c["d"]=c["d"][train["indice_original"]]
    alt=A.cycle(train,c,l,hold,True)
    assert alt["ciclo"][0]["planos"]
    assert not alt["ciclo"][0]["passadas"][0]["aceita"]
    assert np.array_equal(alt["t"],c["t"])


def test_gain_rollback_and_no_control():
    d,c,l=setup_scene()
    hold=d["tracks"][:20].copy()+[2.,0.]
    d["tracks"]=d["tracks"][20:]
    d["cls"]=d["cls"][20:]
    c["X"]=c["X"][20:]
    c["X"][:,0]+=2*2/750
    d["tracks"][:,:,0]+=2
    c["d"]=c["d"][20:]
    c["t"][1::2,1]=.005
    out=A.cycle(d,c,l,hold,True)
    row=out["ciclo"][0]
    assert 1<=len(row["passadas"])<=2
    assert row["passadas"][0]["aceita"] and row["antes"]["mediana_px"]>=row["depois"]["mediana_px"]
    assert A.cycle(d,c,l,hold[:1],True)["ciclo"][0]["parada"]=="sem reserva"
    assert not A.improves(row["antes"],dict(row["antes"],p90_px=20,perda=0))


def test_static_camera_no_evidence():
    d,c,l=setup_scene(True)
    log=A.cycle(d,c,l,d["tracks"][:20],True)["ciclo"][0]
    assert not log["passadas"] and {r["estado"] for r in log["trilhas"]}=={"indefinido"}


def test_pickup():
    d,c,l=setup_scene()
    w=dict(tomada=np.zeros(48,int),origem_camera=-c["t"],rotacao_camera=c["R"],focal_px=c["zoom"]*750)
    q=c["t"].copy()
    q[24:,1]+=.08
    box=dict(tipo="objeto",pontos=c["X"][[0,5,20,40]],R=c["R"],t=q,estado=["medida"]*48,
             mundo=dict(base=c["R"].copy(),origem=q-c["t"]))
    result=dict(mundo=w,areas=dict(Camera=dict(tipo="camera"),box=box),focal_px=750,tamanho=[960,540])
    classify(result)
    A.changing_targets(result)
    assert box["fixo"][0]["movel_desde"]==24
    apply_fixed(result)
    assert np.ptp(box["mundo"]["origem"][:24],axis=0).max()==0
    assert box["mundo"]["origem"][24,1]==.08
    d["tracks"][0,24:,1]+=30
    rows,_=A.classify_tracks(d,c,l,np.arange(48))
    assert rows[0]["movel_desde"]==24


def test_joint_changes_without_freezing_body():
    d,c,l=setup_scene()
    xy=d["tracks"][0].copy()
    xy[25:,0]+=20.
    w=dict(tomada=np.zeros(48,int),origem_camera=-c["t"],rotacao_camera=c["R"],focal_px=c["zoom"]*750)
    result=dict(mundo=w,areas=dict(Camera=dict(tipo="camera"),Corpo=dict(tipo="corpo")),focal_px=750,tamanho=[960,540])
    target=dict(id="Corpo",pixels=xy.tolist(),estados=["medida"]*48)
    A.target_states(result,[target])
    assert target["movimento_cena"]==["fixo"]*25+["movel"]*23
    assert "fixo" not in result["areas"]["Corpo"]


def test_time_gap_and_manual_motion():
    assert A.departure(np.array([0.,9.,0.,9.,9.,9.]),5)==3
    d,c,l=setup_scene()
    w=dict(tomada=np.zeros(48,int),origem_camera=-c["t"],rotacao_camera=c["R"],focal_px=c["zoom"]*750)
    q=c["t"]+[0.,0.,2.]
    q[25:,0]+=.2
    a=dict(tipo="ponto",pontos3d=q,estado=["medida"]*48)
    r=dict(mundo=w,areas=dict(Camera=dict(tipo="camera"),pin=a),focal_px=750,tamanho=[960,540])
    classify(r,{"pin":"fixo"})
    A.changing_targets(r)
    assert "movel_desde" not in a["fixo"][0]


def test_extra_tracks_after_split_keep_unique_ids(monkeypatch):
    """O take real parou aqui: pontos novos entravam sem identificação própria."""
    import areas_solve as S
    d,c,l=setup_scene()
    d["seed"]=np.zeros(len(d["cls"]))
    train,hold=A.split(d)
    ids=train["indice_original"]
    c["X"],c["d"]=c["X"][ids],np.ones((len(ids),48))
    X=np.array([[.01,.02,2.],[.05,.01,2.1]])
    extra=l.project(X[:,None]+c["t"])
    monkeypatch.setattr(S,"solve_travel",lambda D,*a,start,**k:dict(c,X=np.r_[c["X"],X],d=np.ones(D["tracks"].shape[:2])))
    cam,data=S.reinforce(train,l,None,c,extra)
    assert len(data["indice_original"])==len(data["tracks"])==len(data["cls"])
    assert len(set(data["indice_original"]))==len(data["tracks"]) and data["indice_original"][-1]==-2
    rows,_=A.classify_tracks(data,cam,l,np.arange(48))
    assert rows[-1]["trilha"]==-2 and rows[-1]["estado"]=="fixo"
    assert len(train["indice_original"])==len(ids)


def test_relinked_tracks_drop_old_numbering():
    from areas_link import merge
    d,c,l=setup_scene()
    train,_=A.split(d)
    out=merge(dict(train,n=48),train["tracks"][:40].copy())
    assert len(out["tracks"])>len(train["indice_original"]) and "indice_original" not in out
    cam=dict(c,X=np.full((len(out["tracks"]),3),np.nan))
    rows,_=A.classify_tracks(out,cam,l,np.arange(48))
    assert len({r["trilha"] for r in rows})==len(rows)==len(out["tracks"])

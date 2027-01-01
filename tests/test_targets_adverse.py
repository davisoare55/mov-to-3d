import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/mov_to_3d_engine"))
from areas_targets import select_targets


def sample():
    def obj(x):
        return dict(tipo="objeto",estado=["estimada"]*5,caixas=[[i,x,20,x+20,40] for i in (0,2,3,4)])
    return dict(tamanho=[120,80],quadros=5,mundo=dict(tomada=[0,0,0,0,1],planos_origem=[]),
                areas=dict(A=obj(20),B=obj(60)))


def test_return_and_contact():
    r=sample()
    q=[dict(clique=[30,30],interage_com=1),dict(id="B")]
    tracks=np.tile(np.arange(21,30)[:,None,None],(1,5,2)).astype(float)
    tracks[:,1]=np.nan
    a,b=select_targets(r,q,tracks)
    assert a["id"]=="A" and a["estados"]==["detectada","ausente","recuperada","detectada","ausente"]
    assert a["distancia_px"]==[40,None,None,None,None]
    assert b["estados"][2]=="incerta"
    r["areas"]["B"]=r["areas"]["A"]
    assert select_targets(r,q)[0]["estado"]=="ambiguo"


def test_joint():
    r=sample()
    p=np.ones((5,33,2))*40
    p[:,15,0]=30
    r["areas"]["C"]=dict(tipo="corpo",estado=["medida"]*5,pontos2d=p,visivel=np.ones((5,33)),mundo=dict(pontos3d=np.ones((5,33,3))))
    a=select_targets(r,[dict(id="C",articulacao="punho",lado="esquerda")])[0]
    assert list(a["pixels"][0])==[30,40]
    assert a["estados"][-1]=="ausente"


@pytest.mark.parametrize("s",[dict(clique=[-1,2]),dict(id="A",quadro=5),dict(id="A",plano="X"),dict(id="A",interage_com=0)])
def test_invalid(s):
    with pytest.raises(ValueError):
        select_targets(sample(),[s])


def test_linked_hand_side_and_plane():
    r=sample()
    for name in ("Mao_1","Mao_2"):
        r["areas"][name]=dict(tipo="mao",pontos2d=np.ones((5,21,2))*20,estado=["medida"]*5,
                              mundo=dict(pontos3d=np.ones((5,21,3))))
    r["vinculos"]=[dict(parte="Mao_2",articulacao=16,quadros=[1,2])]
    r["mundo"]["planos_origem"]=[dict(tomada=0,area="P",vertices=[[0,0,1],[2,0,1],[2,2,1],[0,2,1]])]
    a=select_targets(r,[dict(tipo="mao",lado="direita",articulacao="indicador",plano="P")])[0]
    assert a["id"]=="Mao_2" and a["estados"][0]=="ausente"
    np.testing.assert_allclose(a["uv_plano"][1],[.5,.5])


def test_sparse_boxes_index_respects_order_start_and_reentry():
    r = sample()
    a = r["areas"]["A"]
    a.update(inicio=1, estado=["detectada", "ausente", "detectada", "detectada"],
             caixas=np.array([[3, 22, 20, 42, 40], [1, 20, 20, 40, 40],
                              [1, 60, 20, 80, 40], [4, 25, 20, 45, 40]], float))
    request = [dict(id="A", quadro=1, clique=[30, 30])]
    tracks = np.full((8, 5, 2), 30.)
    tracks[:, 2] = np.nan
    entry = select_targets(r, request, tracks)[0]
    assert entry["estados"] == ["ausente", "detectada", "ausente", "recuperada", "ausente"]
    np.testing.assert_array_equal(entry["pixels"][3], [32, 30])
    a["caixas"][0, 1] += 2
    np.testing.assert_array_equal(select_targets(r, request, tracks)[0]["pixels"][3], [33, 30])

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mov_to_3d_engine"))
from areas_align import align, camera_distance  # noqa: E402
from areas_solve import Lens  # noqa: E402

N, SIZE, F = 20, [640, 360], 500.
TILT = np.radians(25)
R = np.array([[1, 0, 0], [0, np.cos(TILT), np.sin(TILT)], [0, -np.sin(TILT), np.cos(TILT)]])


class Depth:
    """Raio contra um chão a 1,5 da câmera, com a câmera inclinada para baixo, ou uma parede de frente."""
    def __init__(self, floor=True):
        self.f, self.scale, self.floor = [2, 10, 17], np.ones(3), floor

    def raw(self, i, uv):
        ray = Lens(SIZE, F).ray(uv)
        if not self.floor:
            return np.full(len(uv), 3.) / ray[:, 2]
        y = (ray @ R.T)[:, 1]
        z = np.where(y > 1e-3, 1.5 / np.maximum(y, 1e-3), 99.)
        return np.minimum(z, 6 / np.maximum((ray @ R.T)[:, 2], 1e-3)) / ray[:, 2]


def scene(**areas):
    return dict(tamanho=SIZE, focal_px=F, quadros=N, areas=areas, mundo=dict(
        tomada=[0] * N, origem_camera=np.zeros((N, 3)), rotacao_camera=np.tile(np.eye(3), (N, 1, 1)), focal_px=np.full(N, F)))


def mask(word="pavement", rows=slice(120, 360)):
    m = np.zeros((360, 640), bool)
    m[rows] = True
    return [(word, dict(shape=np.array([360, 640]), frames=np.array([10]), obj=np.array([[0, 0, .9, 0, 0, 1, 1]]),
                        obj_masks=np.packbits(m)[None]))]


def horizon():
    ray = Lens(SIZE, F).ray(np.column_stack((np.full(360, 320.), np.arange(360))))
    q = ray @ R.T
    return int(np.flatnonzero((q[:, 1] > 0) & (1.5 / np.maximum(q[:, 1], 1e-9) * q[:, 2] < 6))[0])


def test_floor_recognized_and_named_is_automatic():
    r = scene()
    row, = align(r, {}, Depth(), mask(rows=slice(horizon(), 360)))
    assert row["estado"] == "automatico" and row["aviso"] is None
    up = -row["rotacao"][1]
    assert np.degrees(np.arccos(up @ (R.T @ [0, -1, 0]))) < 1
    floor = R.T @ [0., 1.5, 3.]
    assert abs((row["rotacao"] @ (floor - row["origem"]))[1]) < .02
    assert np.allclose(row["rotacao"] @ row["rotacao"].T, np.eye(3)) and np.linalg.det(row["rotacao"]) > 0
    assert (r["mundo"]["origem_camera"] == 0).all()


@pytest.mark.parametrize("names", [[], mask("bed"), mask(rows=slice(0, 60))])
def test_plane_without_named_floor_stays_undefined(names):
    row, = align(scene(), {}, Depth(), names)
    assert row["estado"] == "indefinido" and row["rotacao"] is None and "mesa, cama" in row["aviso"]


@pytest.mark.parametrize("depth", [None, Depth(False)])
def test_no_floor_or_no_depth_stays_undefined(depth):
    row, = align(scene(), {}, depth, mask())
    assert row["estado"] == "indefinido" and row["origem"] is None and row["aviso"]


def test_user_plane_wins_and_unknown_name_is_refused():
    q = np.array([[-.5, 0, -.5], [.5, 0, -.5], [.5, 0, .5], [-.5, 0, .5]])
    t = np.tile(R.T @ [0., 1.5, 3.], (N, 1))
    a = dict(tipo="superficie", vertices=q, R=np.tile(R.T, (N, 1, 1)), t=t, estado=["medida"] * N, inicio=0,
             mundo=dict(base=np.tile(R.T, (N, 1, 1)), origem=t))
    for depth in (None, Depth()):
        row, = align(scene(Superficie_1=a), {}, depth, pick="Superficie_1")
        assert row["estado"] == "escolhido" and row["plano"] == "Superficie_1"
        assert np.degrees(np.arccos(np.clip(-row["rotacao"][1] @ (R.T @ [0, -1, 0]), -1, 1))) < 1
    with pytest.raises(ValueError, match="não existe"):
        align(scene(), {}, None, pick="Superficie_9")


def test_distance_is_relative_and_marks_missing():
    c = np.zeros((N, 3))
    c[:, 2] = np.linspace(2, 4, N)
    c[5] = 0
    state = ["medida"] * N
    state[7] = "ausente"
    r = scene(Ponto_1=dict(tipo="ponto", estado=state, inicio=0, mundo=dict(centro=c)))
    camera_distance(r)
    d = r["areas"]["Ponto_1"]["distancia_camera"]
    assert d["relativa"][0] == 1 and d["relativa"][-1] == pytest.approx(2)
    assert d["valor"][5] is None and d["valor"][7] is None and "não métrica" in d["escala"]


@pytest.mark.parametrize("mode", ["accepted", "worse", "short", "line"])
def test_refine_floor_respects_other_frames_and_span(mode):
    from areas_align import UP, refine_floor
    result = scene()
    x, z = np.meshgrid(np.linspace(-1, 1, 20), np.linspace(3, 5, 12))
    p = np.column_stack((x.ravel(), np.full(x.size,.6), z.ravel()))
    if mode == "line":
        p[:,0] = 0
    frames = [2, 10] if mode == "short" else [2, 10, 17]
    f = np.repeat(frames,len(p))
    p = np.tile(p,(len(frames),1))
    if mode == "worse":
        p[f == 10,1] = .63
    cloud = p, np.zeros(len(f)), f, None
    plan = dict(inside=np.arange(len(p)), n=UP.copy(), c=np.array([0.,.63,4.]),
                tol=.1, eixos=(UP,np.array([0,0,1]),np.zeros(3)))
    refine_floor(plan,cloud,result,dict(quadro=10,nome="floor"),mask("floor"))
    if mode == "accepted":
        assert plan["ajuste"]["quadros_teste"] == [10]
        assert plan["ajuste"]["mediana_depois"] < 1e-9
        assert plan["c"][1] == pytest.approx(.6)
    else:
        assert "ajuste" not in plan and plan["c"][1] == .63


def test_indoor_floor_angle_and_missing_floor_name():
    row, = align(scene(), {}, Depth(), mask("floor",slice(horizon(),360)))
    assert row["estado"] == "automatico"
    assert row["apoio"]["inclinacao_graus"] == pytest.approx(25.,abs=.5)
    for word in ("glass","reflection","water"):
        row, = align(scene(), {}, Depth(), mask(word,slice(horizon(),360)))
        assert row["estado"] == "indefinido"


def test_lookup_only_once_for_multiple_candidate_shots():
    calls = []
    def lookup():
        calls.append(True)
        return []
    r = scene()
    align(r, {}, Depth(False), lookup=lookup)
    assert not calls
    r['mundo']['tomada'][12:] = [1]*8
    rows = align(r, {}, Depth(), lookup=lookup)
    assert len(rows) == 2 and len(calls) == 1
    assert all("mesa" in row["aviso"] for row in rows)


def test_ground_wider_than_the_road():
    """Rua com acostamento: o plano sobra para fora da máscara, mas todo o asfalto está nele."""
    from areas_align import is_ground
    assert is_ground(dict(plano_no_chao=.27, chao_no_plano=1., pontos=105))
    assert not is_ground(dict(plano_no_chao=.27, chao_no_plano=.6, pontos=105))    # mesa sobre o piso
    assert not is_ground(dict(plano_no_chao=.05, chao_no_plano=1., pontos=105))
    assert not is_ground(dict(plano_no_chao=.27, chao_no_plano=1., pontos=15))


def up(off=0.):
    """Gravidade verdadeira da cena, girada `off` graus."""
    a = np.radians(off)
    turn = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    return lambda result: {0: dict(n=turn @ R.T @ np.array([0, -1., 0]), dispersao=1., quadros=4)}


def thin():
    """Rua vista só numa faixa: todo o piso achado cai no plano, mas o plano sobra (menos de 20%)."""
    h = horizon()
    names = mask(rows=slice(h, 360))
    m = np.zeros((360, 640), bool)
    m[h:, 270:370] = True
    names[0][1]["obj_masks"] = np.packbits(m)[None]
    return names


def test_gravity_settles_the_borderline_floor():
    r = scene()
    assert align(r, {}, Depth(), thin())[0]["estado"] == "indefinido"
    row, = align(r, {}, Depth(), thin(), gravity=up(2))
    assert row["estado"] == "automatico" and row["aviso"] is None
    assert np.degrees(np.arccos(-row["rotacao"][1] @ (R.T @ [0, -1, 0]))) < 1       # vale o plano medido, não a gravidade
    row, = align(r, {}, Depth(), thin(), gravity=up(9))
    assert row["estado"] == "horizonte"


def test_gravity_never_promotes_a_bed():
    row, = align(scene(), {}, Depth(), mask("bed"), gravity=up())
    assert row["estado"] == "horizonte" and "piso não aparece" in row["aviso"]
    floor = R.T @ [0., 1.5, 3.]
    assert abs((row["rotacao"] @ (floor - row["origem"]))[1]) < .08


@pytest.mark.parametrize("step,coverage,expected",[(.1,.7,"horizonte"),(.2,.7,"indefinido"),(None,.7,"indefinido"),(.1,.3,"indefinido")])
def test_dominant_plane_near_feet_is_only_an_estimate(monkeypatch,step,coverage,expected):
    import areas_align as A
    original=A.candidate
    monkeypatch.setattr(A,"candidate",lambda *args:dict(original(*args),apoio=coverage,quadros=1.,abaixo=.01))
    monkeypatch.setattr(A,"feet",lambda *args:step)
    row,=align(scene(),{},Depth(),[])
    assert row["estado"]==expected and row["aviso"]


def test_predicted_start_does_not_set_camera_distance_reference():
    states = ["estimada"]*3 + ["medida"]*(N-3)
    xyz = np.tile([0.,0.,2.], (N,1))
    xyz[:3,2] = 8.
    result=scene(Ponto_1=dict(tipo="ponto",estado=states,inicio=0,mundo=dict(centro=xyz)))
    camera_distance(result)
    assert result["areas"]["Ponto_1"]["distancia_camera"]["relativa"][3] == 1.

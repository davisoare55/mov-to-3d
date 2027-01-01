"""Câmera pelo que está parado, corpo no mundo, sólido parado e objeto na mão."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src/mov_to_3d_engine"))
import areas_anchor
import areas_body
import areas_held
import areas_seat
import areas_still
from areas_rest import _draw

W, H, N, F = 640, 480, 60, 600.
BOX = [[3, 2, 1, 0], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]


def slab(w=.2, l=.3, t=.02):
    return np.array([[-w, -t, -l], [w, -t, -l], [w, -t, l], [-w, -t, l], [-w, t, -l], [w, t, -l], [w, t, l], [-w, t, l]]) / 2


def cameras():
    """Câmera que passeia em volta da mesa, um pouco acima dela."""
    a = np.linspace(-.6, .6, N)
    C = np.c_[np.sin(a), np.full(N, -.7), -np.cos(a)]
    z = -C / np.linalg.norm(C, axis=1)[:, None]
    x = np.cross([0, 1., 0], z)
    x /= np.linalg.norm(x, axis=1)[:, None]
    return C, np.stack([x, np.cross(z, x), z], 2)


def scene(tmp_path, truth, area):
    """truth(i): vértices no mundo. O recorte guardado é o desenho exato deles."""
    C, R = cameras()
    c = np.array([W / 2, H / 2])
    masks = [_draw(truth(i), area["geometria"]["faces"], (C[i], R[i], F, c), 1., (H, W)) for i in range(N)]
    np.savez(tmp_path / "alvo.npz", m0=np.stack([np.packbits(m) for m in masks]))
    area.update(tipo="objeto", recorte=dict(arquivo="alvo.npz", parte="m0", lados=[W, H]), estado=["medida"] * N)
    return dict(areas={"X_1": area}, tamanho=[W, H], focal_px=F, quadros=N,
                mundo=dict(origem_camera=C.tolist(), rotacao_camera=R.tolist(), focal_px=[F] * N, centro_px=c.tolist(), tomada=[0] * N))


def still(tmp_path, start, **row):
    V = slab()
    fixed = dict(tomada=0, estado="fixo", vertices=start.tolist(), **row)
    area = dict(geometria=dict(metodo="modelo_cenario", vertices=(start - start.mean(0)).tolist(), faces=BOX, fixos=[dict(tomada=0, vertices=start.tolist())]), fixo=[fixed])
    return V, scene(tmp_path, lambda i: V, area)


def test_solido_parado_acha_a_pose_que_serve_a_todas_as_vistas(tmp_path):
    start = (slab(.17, .33) @ cv2.Rodrigues(np.array([.05, .15, -.05]))[0].T) + [.03, .01, -.02]
    V, data = still(tmp_path, start)
    areas_still.refine_still(data, tmp_path, log=lambda *_: None)
    a = data["areas"]["X_1"]
    new = np.array(a["fixo"][0]["vertices"])
    assert np.linalg.norm(new - V, axis=1).max() < .25 * np.linalg.norm(start - V, axis=1).max()
    assert a["pose_parada"]["depois"] > .95
    np.testing.assert_allclose(new, a["geometria"]["fixos"][0]["vertices"])
    np.testing.assert_allclose(new - new.mean(0), a["geometria"]["vertices"])


@pytest.mark.parametrize("row", [dict(forcado=True), dict(movel_desde=30)])
def test_solido_que_o_usuario_prendeu_ou_que_sai_do_lugar_nao_muda(tmp_path, row):
    start = slab() + [.03, 0, 0]
    _, data = still(tmp_path, start, **row)
    areas_still.refine_still(data, tmp_path, log=lambda *_: None)
    np.testing.assert_array_equal(data["areas"]["X_1"]["fixo"][0]["vertices"], start)


@pytest.mark.parametrize("points", [slab(), np.concatenate([slab(), slab() @ cv2.Rodrigues(np.array([1.9, 0, 0]))[0].T + [0, -.13, .2]])])
def test_forma_sem_ajuste_e_a_propria(points):
    if len(points) == 16:
        points[8:] = areas_still._box(points[8:], 1, 1, 1)
    np.testing.assert_allclose(areas_still._shape(points, np.zeros(10)), points, atol=1e-9)


def held(tmp_path, monkeypatch, wrong=1.35, offset=0., fixo=()):
    """Bloco levado pela mão, lido menor e mais perto na mesma medida: a imagem é a mesma."""
    C, R = cameras()
    path = np.c_[.05 * np.sin(np.arange(N) / 9), np.zeros(N), .05 * np.cos(np.arange(N) / 9)]
    V = slab(.08, .1, .25)
    data = scene(tmp_path, lambda i: V + path[i], dict(nome="bottle", geometria=dict(metodo="perfil", vertices=V.tolist(), faces=[tuple(q) for q in BOX])))
    local = np.einsum("nji,nj->ni", R, path - C)
    a = data["areas"]["X_1"]
    small, near = V / wrong, (local / wrong).tolist()
    turn = np.swapaxes(R, 1, 2).tolist()
    a["geometria"].update(vertices=small.tolist(), R=turn, t=near)
    a.update(pontos=small.tolist(), R=turn, t=near, centro=near, fixo=list(fixo), mundo={})
    rng = np.random.default_rng(0)
    # mão em volta do bloco, na distância verdadeira
    skin = rng.normal(0, .02, (240, 3)) * [1, 1.5, 1]
    mesh = np.einsum("nji,nkj->nki", R, skin[None] + (path - C)[:, None]) + [0, 0, offset]
    out = tmp_path / "r.mhr.npz"
    np.savez(out, malha=mesh, linhas=np.c_[np.arange(N), np.zeros((N, 5))])
    weights = np.zeros((240, 127))
    weights[:, 50] = 1
    monkeypatch.setattr(areas_body, "skin", lambda z: weights)
    return data, out, V, local


def test_objeto_na_mao_volta_ao_tamanho_e_a_distancia_dela(tmp_path, monkeypatch):
    data, mesh, V, local = held(tmp_path, monkeypatch)
    areas_held.refine_held(data, tmp_path, mesh, log=lambda *_: None)
    a = data["areas"]["X_1"]
    size = np.ptp(np.array(a["geometria"]["vertices"]), 0) / np.ptp(V, 0)
    assert np.allclose(size, 1, atol=.06)
    assert np.linalg.norm(np.array(a["t"]) - local, axis=1).max() < .08
    spot = np.einsum("nij,nj->ni", data["mundo"]["rotacao_camera"], a["t"]) + data["mundo"]["origem_camera"]
    np.testing.assert_allclose(a["mundo"]["centro"], spot)


@pytest.mark.parametrize("case", ["na distância certa", "longe da mão", "preso à mesa"])
def test_objeto_sem_motivo_para_mudar_fica_como_esta(tmp_path, monkeypatch, case):
    data, mesh, *_ = held(tmp_path, monkeypatch, wrong=1. if case == "na distância certa" else 1.35,
                          fixo=[dict(tomada=0, estado="fixo")] if case == "preso à mesa" else ())
    if case == "longe da mão":
        with np.load(mesh) as z:
            z = dict(z)
        np.savez(mesh, **{**z, "malha": z["malha"] + [2., 0, 0]})
    before = np.array(data["areas"]["X_1"]["t"])
    areas_held.refine_held(data, tmp_path, mesh, log=lambda *_: None)
    np.testing.assert_array_equal(data["areas"]["X_1"]["t"], before)


def body(sit, n=60):
    W = np.zeros((n, 70, 3))
    W[:, areas_seat.HIPS] = [[-.1, 0, 0], [.1, 0, 0]]
    W[:, areas_seat.SHOULDERS] = [[-.2, -.5, 0], [.2, -.5, 0]]
    W[:, areas_seat.KNEES] = [[-.1, 0, .4], [.1, 0, .4]] if sit else [[-.1, .4, 0], [.1, .4, 0]]
    return W


def test_sentado_e_coxa_dobrada_com_quadril_no_lugar():
    assert areas_seat.seated(body(True)).all()
    assert not areas_seat.seated(body(False)).any()
    walk = body(True) + np.linspace(0, 6, 60)[:, None, None] * [1, 0, 0]
    assert areas_seat.seated(walk).mean() < .3


def test_recorte_guardado_volta_igual():
    m = np.random.default_rng(1).random((4, 30, 21)) > .5
    np.testing.assert_array_equal(areas_seat.unpack(areas_seat.pack(m)), m[:, ::2, ::2])


def test_leitura_que_pisca_continua_presente_mas_quem_saiu_nao():
    mask = np.zeros((20, 20, 20), bool)
    mask[:, 5:15, 5:15] = True
    states = ["medida"] * 20
    states[7] = states[15] = "ausente"
    mask[15] = False
    out = areas_seat.present(states, mask)
    assert out[7] == "estimada" and out[15] == "ausente"
    assert areas_seat.present(states, None) == states


def test_camera_nao_se_apoia_no_que_a_mao_segura():
    hand, phone, book = (np.zeros((10, 40, 40), np.uint8) for _ in range(3))
    hand[:, 5:15, 5:15], phone[:, 14:20, 8:14], book[:, 30:38, 30:38] = 1, 1, 1
    rows = [dict(nome=k, m=m, tem=np.ones(10, bool)) for k, m in (("hand", hand), ("cell phone", phone), ("book", book))]
    still, moving = areas_anchor.split(rows)
    assert [r["nome"] for r in still] == ["book"]
    assert "cell phone" in [r["nome"] for r in moving]


def test_objeto_que_mudava_de_tamanho_passa_a_ter_um_so(tmp_path, monkeypatch):
    data, mesh, V, local = held(tmp_path, monkeypatch)
    a = data["areas"]["X_1"]
    # tamanho e distância mudando na mesma razão: a imagem não acusa, mas o objeto respira
    k = 1 + .25 * np.sin(np.arange(N) / 5)
    a["fator_apoio"] = k.tolist()
    areas_held.refine_held(data, tmp_path, mesh, log=lambda *_: None)
    a = data["areas"]["X_1"]
    assert "na_mao" in a["geometria"] and "fator_apoio" not in a
    assert np.linalg.norm(np.array(a["t"]) - local, axis=1).max() < .1


def test_sentar_nao_pode_trazer_a_perna_para_dentro_da_imagem():
    out = np.zeros((20, 15, 3)) + [0, 5., 1]
    seen = out.copy()
    seen[:, areas_seat.KNEES + areas_seat.ANKLES] = [0, 0, 1]
    f, size = np.full(20, 500.), np.array([640, 480])
    assert areas_seat.intrudes(out, seen, f, size)
    assert not areas_seat.intrudes(seen, seen, f, size)
    assert not areas_seat.intrudes(seen, out, f, size)


@pytest.mark.parametrize("missing", [range(5), range(N-5,N), range(22,27)])
def test_partial_profile_depth(tmp_path, monkeypatch, missing):
    data, mesh, _, local = held(tmp_path, monkeypatch)
    obj = data["areas"]["X_1"]
    guide = obj["geometria"]
    guide["sem_suporte"] = list(missing)
    for i in missing:
        guide["t"][i] = [0.,0.,0.]
    areas_held.refine_held(data,tmp_path,mesh,log=lambda *_:None)
    if missing.start == 22:
        assert "na_mao" not in guide
        return
    valid = np.setdiff1d(np.arange(N),missing)
    assert "na_mao" in guide
    assert np.all(np.array(guide["t"])[missing] == 0)
    assert np.max(np.linalg.norm(np.array(guide["t"])[valid]-local[valid],axis=1)) < .08
    before = repr(obj)
    areas_held.refine_held(data,tmp_path,mesh)
    assert repr(obj) == before


def test_profile_rejects_ambiguous_crossing_and_releases():
    pull = [[(0., .8)]] * 40 + [[(0., .7),(.5,.8)]] * 12
    depth, weight = areas_held._profile_depth(np.ones(52),pull)
    assert np.allclose(depth,1) and weight[39] == 1 and weight[-1] == 0
    assert areas_held._profile_depth(np.ones(52),[[]]*52) is None

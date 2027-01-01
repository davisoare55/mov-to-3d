"""Garrafa parada: o sólido só troca quando vence em vistas separadas, e nunca prende o que saiu do lugar."""
import copy
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mov_to_3d_engine"))
from areas_rest import refine_resting_solids

N, W, H, F = 60, 180, 320, 260.
CUBE = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)


def camera():
    a = np.linspace(-.35, .35, N)
    C = np.c_[2 * np.sin(a), np.full(N, -.5), 2 - 2 * np.cos(a)]
    R = []
    for p in C:
        z = np.array([0, 0, 2.]) - p
        z /= np.linalg.norm(z)
        x = np.cross([0, 1., 0], z)
        x /= np.linalg.norm(x)
        R.append(np.c_[x, np.cross(z, x), z])
    return C, np.array(R)


def silhouette(X, C, R):
    q = (X - C) @ R
    uv = np.rint(q[:, :2] / q[:, 2:] * F + [W / 2, H / 2]).astype(np.int32)
    m = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(uv), 1)
    return m


def scene(tmp_path, carried=False, forced=False):
    C, R = camera()
    t = np.linspace(0, 2 * np.pi, 40)
    bottle = np.concatenate([np.c_[r * np.cos(t), np.full(40, y), r * np.sin(t)] for r, y in ((.05, -.3), (.1, -.2), (.1, .3))]) + [0, 0, 2]
    screen = CUBE * [.12, .1, .01] + [.12, .22, 1.7]
    shift = np.zeros((N, 3))
    if carried:
        shift[35:, 1] = -np.linspace(0, .5, N - 35)
    front = np.array([silhouette(screen, C[i], R[i]) for i in range(N)])
    seen = np.array([silhouette(bottle + shift[i], C[i], R[i]) for i in range(N)]) & (1 - front)
    np.savez(tmp_path / "alvo-x.npz", m0=np.packbits(seen.reshape(N, -1), axis=1), m1=np.packbits(front.reshape(N, -1), axis=1))
    loose = CUBE * [.25, .2, .05]
    turn = R.transpose(0, 2, 1)
    place = ((np.array([.1, .1, 2]) - C)[:, None] @ R)[:, 0]
    area = dict(tipo="objeto", nome="bottle", movimento="rigido", estado=["medida"] * 50 + ["ausente"] * 10,
                recorte=dict(arquivo="alvo-x.npz", parte="m0", lados=[W, H]), pontos=loose.tolist(),
                R=turn.tolist(), t=place.tolist(), centro=place.tolist(), erro_px=[1.] * N,
                distancia_camera=dict(valor=[1.] * N, relativa=[1.] * N),
                fixo=[dict(tomada=0, estado="movel", **({"forcado": True} if forced else {}))],
                geometria=dict(vertices=loose.tolist(), faces=[[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6]],
                               metodo="envoltoria_3d_do_recorte", estimada=True))
    world = dict(origem_camera=C.tolist(), rotacao_camera=R.tolist(), focal_px=[F] * N, centro_px=[W / 2, H / 2],
                 tomada=[0] * N, alinhamento=[dict(estado="automatico", rotacao=np.eye(3).tolist())])
    other = dict(tipo="objeto", nome="laptop", recorte=dict(arquivo="alvo-x.npz", parte="m1", lados=[W, H]))
    return dict(tamanho=[W, H], focal_px=F, cortes=[], mundo=world, areas=dict(Bottle_1=area, Laptop_1=other))


def test_resting_bottle_behind_another_object_is_recovered(tmp_path):
    data = scene(tmp_path)
    refine_resting_solids(data, tmp_path)
    a = data["areas"]["Bottle_1"]
    assert a["geometria"]["metodo"] == "revolucao_multivista"
    assert a["geometria"]["conferencia_vistas"]["depois"] > .9
    V = np.array(a["geometria"]["fixos"][0]["vertices"])
    assert np.allclose(V[:, [0, 2]].mean(0), [0, 2], atol=.03)
    assert np.allclose([V[:, 1].min(), V[:, 1].max()], [-.3, .3], atol=.05)
    # A pose por quadro cai no mesmo lugar do volume guardado, e o que não foi visto continua ausente.
    C, R = camera()
    local = np.array(a["pontos"]) @ np.array(a["R"][20]).T + a["t"][20]
    assert np.allclose(local @ R[20].T + C[20], V, atol=1e-6)
    assert a["estado"] == ["estimada"] * 50 + ["ausente"] * 10
    assert a["distancia_camera"]["relativa"][0] == pytest.approx(1) and a["distancia_camera"]["valor"][-1] is None
    json.dumps(data, allow_nan=False)


@pytest.mark.parametrize("case", [dict(carried=True), dict(forced=True)])
def test_carried_or_user_defined_object_is_left_alone(tmp_path, case):
    data = scene(tmp_path, **case)
    before = copy.deepcopy(data)
    refine_resting_solids(data, tmp_path)
    assert data == before


def test_cut_missing_level_or_missing_cache_change_nothing(tmp_path):
    data = scene(tmp_path)
    for change in (lambda d: d.update(cortes=[30]), lambda d: d["mundo"]["alinhamento"][0].update(estado="indefinido"),
                   lambda d: d["areas"]["Bottle_1"]["recorte"].update(arquivo="sumiu.npz")):
        trial = copy.deepcopy(data)
        change(trial)
        before = copy.deepcopy(trial)
        refine_resting_solids(trial, tmp_path)
        assert trial == before


def test_running_again_keeps_the_result(tmp_path):
    data = scene(tmp_path)
    refine_resting_solids(data, tmp_path)
    before = copy.deepcopy(data)
    refine_resting_solids(data, tmp_path)
    assert data == before

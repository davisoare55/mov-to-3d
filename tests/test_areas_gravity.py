import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src/mov_to_3d_engine"))
import areas_gravity as G

UP = np.array([0., -np.cos(.3), -np.sin(.3)])
SIZE = np.array([1080., 1920.])


def off(a, b):
    return np.degrees(np.arccos(np.clip(a @ b, -1, 1)))


def scene(n=120, focal=None):
    return dict(tamanho=SIZE.tolist(), quadros=n, primeiro_quadro=0, areas={}, mundo=dict(
        tomada=[0] * n, rotacao_camera=np.tile(np.eye(3), (n, 1, 1)), origem_camera=np.zeros((n, 3)),
        focal_px=np.full(n, 3000.) if focal is None else focal))


def test_wide_lens_readings_decide():
    focal = np.r_[np.full(60, 14000.), np.full(60, 2000.)]
    def reader(_, frames, px):
        rng, out = np.random.default_rng(1), []
        for f in px:
            wide = f < 3000
            a = .3 + (0 if wide else .35 + rng.normal(0, .15))
            out.append([0, -np.cos(a), -np.sin(a), 2 if wide else 12, 2 if wide else 12])
        return np.array(out)
    up = G.up_by_shot(scene(focal=focal), "", reader)[0]
    assert off(up["n"], UP) < 1.5 and up["dispersao"] < 1


def person(H=8., still=False, n=120):
    """Alguém anda no chão, a H da câmera; a cabeça é medida e o corpo é visto na imagem."""
    r = scene(n)
    T = np.stack([[1., 0, 0], np.cross(UP, [1., 0, 0])])
    if T[1, 2] < 0: T[1] *= -1
    t = np.linspace(0, 1, n)
    walk = np.c_[2 * np.sin(6 * t), 25 + 15 * t] * (0 if still else 1) + (np.array([0, 30.]) if still else 0)
    foot = walk @ T - H * UP
    head = foot + 1.7 * UP
    px = lambda p: p[:, :2] / p[:, 2:] * 3000 + SIZE / 2
    body = np.zeros((n, 33, 2))
    body[:, 0], body[:, 27:33] = px(head), px(foot)[:, None]
    r["areas"]["Head_1"] = dict(nome="head", tipo="objeto", estado=["medida"] * n, mundo=dict(centro=list(head)))
    return r, body


def prior(tilt):
    a = .3 + np.radians(tilt)
    n = np.array([0., -np.cos(a), -np.sin(a)])
    return dict(n=n, eixos=G.tangent(n), firmeza=np.eye(2) / np.radians(3) ** 2)


def test_feet_fix_tilt_and_height():
    r, body = person(n=120)                      # trecho curto: a gravidade ainda pesa, mas o erro cai a menos da metade
    assert off(G.walked(r, body, None, 0, prior(3))["n"], UP) < 1.5
    r, body = person(n=480)
    w = G.walked(r, body, None, 0, prior(3))
    assert off(w["n"], UP) < 1 and abs(-w["ponto"] @ w["n"] - 8) < .3 and w["percurso"] > 5


def test_someone_standing_still_is_no_floor():
    r, body = person(still=True)
    assert G.walked(r, body, None, 0, prior(0)) is None


def test_another_persons_body_is_ignored():
    r, body = person()
    assert G.walked(r, body + [500., 0], None, 0, prior(0)) is None


def segs(right=True):
    T = G.tangent(UP)
    rng, S = np.random.default_rng(0), []
    for i in range(60):
        a = (i % 2) * np.pi / 2 + .4 if right else rng.uniform(0, np.pi)
        d, p = np.cos(a) * T[0] + np.sin(a) * T[1], np.r_[rng.uniform(-5, 5, 2), 30]
        c = np.cross(p, d)
        S.append(c / np.linalg.norm(c))
    return np.array(S), np.full(60, 300.)


def test_square_lines_level_the_scene_and_random_ones_do_not():
    m, score = G.squared(prior(2)["n"], *segs())
    assert off(m, UP) < .4 and score > .8
    assert G.squared(prior(2)["n"], *segs(False)) is None


def test_geocalib_copy_loads_with_the_locked_torch():
    """The vendored model once relied on a torch function that newer versions removed."""
    from geocalib import GeoCalib
    assert callable(GeoCalib)

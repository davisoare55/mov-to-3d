"""Ajuste conjunto de objeto e corpo: cura tremor e pulo, respeita corte, ausência e devolve o original sem ganho."""
import sys
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mov_to_3d_engine"))
from areas_firm import firm
from areas_solve import Lens
from areas_target import beside
import areas_body as B

N = 60


def scene(noise=True, cuts=(), kind="rigido"):
    r = np.random.default_rng(3)
    lens = Lens((1280, 720), 1100)
    lens.cuts = list(cuts)
    T = np.arange(N) / 30
    R = Rotation.from_rotvec(np.c_[.3 * np.sin(T), .5 * T, .1 * T]).as_matrix()
    if kind != "rigido":
        R[:] = np.eye(3)
    C = np.c_[.2 * np.sin(T), .1 * T, 2 + .1 * np.sin(2 * T)]
    for c in cuts:
        C[c:] += [.5, 0, .6]
    Y = r.normal(size=(80, 3)) * [.08, .08, .03]
    P = np.einsum("tij,pj->pti", R, Y) + C
    O = lens.project(P) + r.normal(size=(80, N, 2)) * .15
    Rn, Cn = R, C
    if noise:
        Cn = C * (1 + r.normal(size=(N, 1)) * .02)
        Cn[30] += [0, 0, .5]
        Rn = Rotation.from_rotvec(r.normal(size=(N, 3)) * .03).as_matrix() @ R if kind == "rigido" else R
    uv = lens.project(C)
    sizes = np.c_[np.zeros(N), uv, uv - 60, uv + 60]
    a = dict(nome="x", movimento=kind, centro=Cn.copy(), estado=["medida"] * N, caixas=np.c_[np.arange(N), sizes[:, 3:]])
    if kind == "rigido":
        a.update(R=Rn.copy(), t=Cn - np.einsum("tij,j->ti", Rn, [.1, 0, 0]), pontos=Y + [.1, 0, 0])
    return lens, a, dict(trilhas=O, medidas=sizes), R, C


@pytest.mark.parametrize("cuts", [(), (25,)])
def test_rigid(cuts):
    lens, a, row, R, C = scene(cuts=cuts)
    before = a["centro"].copy()
    assert firm(a, lens, row, lambda *_: 0)["aceito"]
    shake = lambda c: np.linalg.norm(np.diff(c - C, axis=0), axis=1).mean()
    assert shake(a["centro"]) < .15 * shake(before)
    assert np.allclose(a["t"] + np.einsum("tij,j->ti", a["R"], [.1, 0, 0]), a["centro"], atol=1e-6)
    assert np.allclose(np.linalg.det(a["R"]), 1)
    if cuts:                # a troca de plano continua seca
        assert abs(np.diff(a["centro"], axis=0)[24, 2] - np.diff(C, axis=0)[24, 2]) < .06


def test_organic_center():
    lens, a, row, _, C = scene(kind="posicao")
    before = np.abs(np.diff(a["centro"] - C, axis=0)).mean()
    assert firm(a, lens, row, lambda *_: 0)["aceito"]
    assert np.abs(np.diff(a["centro"] - C, axis=0)).mean() < .3 * before and "R" not in a


def test_clean_absent_and_few():
    lens, a, row, _, C = scene(noise=False)
    keep = a["centro"].copy()
    firm(a, lens, row, lambda *_: 0)
    assert np.abs(a["centro"] - keep).max() < .01
    lens, a, row, _, _ = scene()
    a["estado"][40:45] = ["ausente"] * 5
    keep = a["centro"].copy()
    assert firm(a, lens, row, lambda *_: 0)["aceito"]
    assert np.array_equal(a["centro"][40:45], keep[40:45])
    assert firm(a, lens, dict(row, trilhas=row["trilhas"][:5]), lambda *_: 0) is None


def test_bad_tracks_are_refused():
    lens, a, row, _, _ = scene()
    keep = a["centro"].copy()
    row["trilhas"] = row["trilhas"] + np.linspace(0, 200, N)[None, :, None]       # os pontos escorregaram para o fundo
    report = firm(a, lens, row, lambda *_: 0)
    assert not report["aceito"] and np.array_equal(a["centro"], keep)


def test_hand_without_any_reading():
    n = 20
    grip = dict(R=np.repeat(np.eye(3)[None], n, 0), tem=np.ones(n, bool), origem=["ligacao"] * n)
    head = dict(movimento="rigido", centro=np.tile([0., 0, 2], (n, 1)))
    out = beside(dict(lupa=np.ones(n, bool)), grip, np.zeros((4, 3)), np.tile([0., 0, 5], (n, 1)), [(dict(nome="head"), head)])
    assert np.allclose(out[:, 2], 2)


def body(n=40):
    """Três ossos em linha, com uma malha simples presa a eles."""
    par = np.array([-1, 0, 1])
    pose = np.zeros((n, 3, 8))
    pose[..., 6] = pose[..., 7] = 1
    pose[:, 1, 0], pose[:, 2, 0] = 30, 60
    r = np.random.default_rng(0)
    v = r.uniform(-1, 1, (300, 3)) * [15, 12, 5] + np.repeat([[0, 0, 0], [30, 0, 0], [60, 0, 0]], 100, 0)
    origin = np.tile([0., 0, 3], (n, 1))
    return dict(pose=pose, joint_parents=par, origin=origin[:, None], malha=np.tile(v * B.FLIP * .01 + origin[0], (n, 1, 1)),
                juntas=np.tile(v[::10] * B.FLIP * .01 + origin[0], (n, 1, 1)), skin_weights=np.ones(300), vert_indices=np.arange(300),
                skin_indices=np.repeat([0, 1, 2], 100), linhas=np.c_[np.arange(n), np.zeros((n, 4)), np.full(n, 1000.)])


def test_body_rebuild():
    z = body()
    L, t = B.split(z)
    same = B.rebuild(z, L, t, z["origin"][:, 0])
    assert all(np.allclose(same[k], z[k], atol=1e-6) for k in ("malha", "juntas", "pose", "origin"))
    L[5, 1] = B.exp(np.array([0, 0, np.pi / 2]))
    out = B.rebuild(z, L, t, z["origin"][:, 0])
    assert np.allclose(out["pose"][5, 2, :3], [30, 30, 0], atol=1e-6)
    assert np.allclose(out["malha"][4], z["malha"][4], atol=1e-6) and np.allclose(out["malha"][5, :100], z["malha"][5, :100], atol=1e-6)
    assert len(z["pose"]) == 40 and np.allclose(z["pose"][5, 2, :3], [60, 0, 0])


class Still:
    """Imagem parada."""
    s, size = 1., np.array([1280, 720])

    def __init__(self, z):
        self.f, self.steps = z["linhas"][:, 5], dict.fromkeys(range(len(z["pose"]) - 1))

    project = B.Motion.project

    def step(self, i, u, back=False):
        return np.zeros_like(u), np.ones(len(u), bool)


def test_body_solve_and_jump(monkeypatch):
    monkeypatch.setattr(B, "JOINTS", [1, 2])
    z = body()
    L, t = B.split(z)
    bad = L.copy()
    bad[20:23, 1] = B.exp(np.array([0, 0, .6]))
    r = np.random.default_rng(1)
    origin = z["origin"][:, 0] * (1 + r.normal(size=(40, 1)) * .01)
    shaky = B.rebuild(z, bad, t, origin)
    ids, reach = np.arange(300), np.tril(np.ones((3, 3)))[np.repeat([0, 1, 2], 100)]
    W = np.eye(3)[np.repeat([0, 1, 2], 100)]
    vis, m, link = np.ones((40, 300), bool), Still(z), np.ones(39, bool)
    L1, t1, log = B.jumps(shaky, ids, reach, vis, m, link)
    assert [x[0:2] for x in log] == [(20, 3)] and np.allclose(L1[20:23, 1], np.eye(3), atol=.03)
    cut = link.copy()
    cut[21] = False
    assert not B.jumps(shaky, ids, reach, vis, m, cut)[2]
    fixed = B.rebuild(shaky, L1, t1, origin)
    L2, _, o = B.solve(fixed, ids, W, reach, vis, m, link)
    assert np.abs(np.diff(o[:, 2], 2)).mean() < .2 * np.abs(np.diff(origin[:, 2], 2)).mean()


def test_impossible_distance():
    """Mão que entra em quadro: distância atrás da câmera ou disparada no começo volta para a dos vizinhos."""
    lens, a, row, _, C = scene(noise=False)
    keep = a["centro"].copy()
    a["estado"][:5] = ["estimada"] * 3 + ["detectada"] * 2
    for i, z in enumerate([-2., -1., -.3, .5, 1.2]):
        a["centro"][i] *= z / keep[i, 2]
        a["t"][i] += a["centro"][i] - keep[i]
    firm(a, lens, row, lambda *_: 0)
    assert np.abs(a["centro"] - C).max() < .08
    assert np.allclose(a["t"] + np.einsum("tij,j->ti", a["R"], [.1, 0, 0]), a["centro"], atol=1e-6)

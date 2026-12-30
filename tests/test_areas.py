"""Modo Áreas: solução por região em dados sintéticos, sem vídeo nem modelos."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mov_to_3d_engine"))
import areas_solve as S  # noqa: E402


def lens():
    out = S.Lens((1080, 1920), 2000)
    out.cuts = []
    return out


def test_camera_recovers_rotation():
    L, n = lens(), 30
    yaw = np.radians(np.linspace(0, 4, n))
    P = np.c_[np.random.default_rng(0).uniform([-1, -2], [1, 2], (120, 2)), np.full(120, 5.)]
    T = np.stack([L.project(P @ S.rodrigues(np.array([[0, y, 0]]))[0].T) for y in yaw], 1)
    D = dict(tracks=T.astype(np.float32), cls=np.full(120, S.FUNDO), n=n)
    cam = S.solve_camera(D, L)
    R = np.asarray(cam["R"])
    turn = [np.degrees(np.arccos(np.clip((np.trace(R[0].T @ r) - 1) / 2, -1, 1))) for r in R]
    assert abs(turn[-1] - 4) < .05


def hand(n=20):
    rng = np.random.default_rng(1)
    W = np.zeros((21, 3))
    for f in range(5):
        for k in range(4):
            W[1 + 4 * f + k] = [(f - 2) * .02, -.05 - .02 * k, .004 * k]
    W += rng.normal(0, .001, W.shape)
    L = lens()
    uv = np.stack([L.project(W + [.008 * i, 0, .6]) for i in range(n)])
    return L, uv, np.repeat(W[None], n, 0)


def test_hand_ignores_texture_that_slides_away():
    L, uv, W = hand()
    size = np.ptp(uv[0], 0).max()
    # Textura parada no fundo enquanto a mão anda: não pode segurar a mão.
    fixed = np.repeat((uv[0] + 3)[:, None], len(uv), 1)
    D = dict(n=len(uv), hands=uv[None], hands_world=W[None], tracks=fixed, cls=np.full(21, S.MAO))
    h = S.solve_hands(D, L)[0]
    assert np.median(np.linalg.norm(h["pontos2d"] - uv, axis=-1)) < .06 * size


def test_absent_before_first_sight():
    L, uv, W = hand()
    P = uv.copy()
    P[:8] = np.nan
    D = dict(n=len(uv), hands=P[None], hands_world=W[None], tracks=np.zeros((0, len(uv), 2)), cls=np.zeros(0, int))
    assert S.solve_hands(D, L)[0]["inicio"] == 8


def walking(move, n=60, seed=1):
    """Cenário com profundidade, gente andando nele, ruído e uma profundidade só aproximada."""
    g = np.random.default_rng(seed)
    L = S.Lens((1080, 1920), 1700)
    X = np.c_[g.uniform(-4, 4, 400), g.uniform(-5, 5, 400), g.uniform(3, 10, 400)]
    u = np.linspace(0, 1, n)
    r = np.c_[.03 * np.sin(6 * u), .12 * u, .02 * np.sin(9 * u)]
    R, C = S.rodrigues(r), u[:, None] * np.array(move, float)
    t = -np.einsum("tij,tj->ti", R, C)
    P = np.einsum("tij,pj->pti", R, X) + t
    P[:40] += np.linspace(0, 1.5, n)[None, :, None] * g.normal(size=(40, 1, 3))
    o = L.project(P) + g.normal(0, .3, (400, n, 2))
    o[(P[..., 2] < .3) | (o < 0).any(-1) | (o > [1080, 1920]).any(-1)] = np.nan
    kf = np.linspace(4, n - 5, 6).astype(int)
    E = np.concatenate([S.rodrigues(r[kf] + g.normal(0, .01, (6, 3))), (t[kf] + g.normal(0, .05, (6, 3)))[..., None]], -1)
    Z = P[..., 2] * np.exp(g.normal(0, .12, (400, 1)))

    class Deep:
        f, scale = kf, np.ones(6)

        def raw(self, i, uv):
            return np.array([Z[np.nanargmin(np.linalg.norm(o[:, kf[i]] - q, axis=1)), kf[i]] for q in uv])
    d = Deep()
    d.E = E
    return L, dict(tracks=o, cls=np.full(400, S.FUNDO), n=n, size=np.array([1080, 1920])), d, C


def test_walking_camera_recovers_path():
    for move in ((.8, 0, 0), (0, 0, 1.2)):
        L, D, deep, C = walking(move)
        cam = S.choose_camera(D, L, deep)
        assert cam["movimento"] == "anda"
        c = -np.einsum("tji,tj->ti", cam["R"], cam["t"])
        k = (c * C).sum() / (c * c).sum()     # a escala de uma câmera só é estimada
        assert np.median(np.linalg.norm(k * c - C, axis=1)) < .05 * np.linalg.norm(move)


def test_still_camera_does_not_invent_a_path():
    L, D, deep, _ = walking((0, 0, 0))
    assert S.choose_camera(D, L, deep)["movimento"] == "gira"


def test_each_take_chooses_its_own_camera():
    L, A, da, _ = walking((.8, 0, 0))
    _, B, db, _ = walking((0, 0, 0), seed=2)
    gap = np.full((400, 60, 2), np.nan)
    D = dict(A, n=120, cls=np.full(800, S.FUNDO),
             tracks=np.concatenate([np.concatenate([A["tracks"], gap], 1), np.concatenate([gap, B["tracks"]], 1)]))
    L.cuts = [60]

    class Both:
        f, scale, E = np.r_[da.f, db.f + 60], np.ones(12), np.concatenate([da.E, db.E])

        def raw(self, i, uv):
            return da.raw(i, uv) if i < 6 else db.raw(i - 6, uv)

        def along(self, O):
            return np.full(O.shape[:2], 5.)
    cam = S.choose_camera(D, L, Both())
    assert [v["movimento"] for v in cam["tomadas"]] == ["anda", "gira"] and cam["movimento"] == "misto"
    assert np.abs(cam["t"][60:]).max() == 0


def test_bands_match_dense_with_short_shots_and_cuts():
    rng = np.random.default_rng(99)
    for n in (1, 2, 3, 41, 150):
        cuts = [n//2, n-1]
        diag = rng.uniform(.1, 3., n)
        weights = rng.random(max(n-2, 0))
        D = S._accel(n, cuts)
        dense = np.diag(diag + 1e-9) + D.T @ (weights[:, None] * D)
        A = S._bands(diag, S._acceleration_rows(n, cuts)*weights)
        rhs = rng.normal(size=(n, 2))
        np.testing.assert_allclose(S.solveh_banded(A, rhs, lower=True),
                                   np.linalg.solve(dense, rhs), atol=1e-11, rtol=1e-11)


def test_fusion_bridges_a_gap_without_bending_constant_velocity():
    path = np.arange(52.)[:, None] * [1.2, -.9] + [250., 130.]
    det = path.copy()
    det[6:21] = np.nan
    flow = np.diff(path, axis=0)
    flow[25:37] = np.nan
    np.testing.assert_allclose(S.fuse_path(det, flow, 1.), path, atol=1e-4)
    seen = np.isfinite(det[:, 0])
    np.testing.assert_allclose(S.smooth_robust(det[:, 0], seen, .004), path[:, 0], atol=1e-4)


def test_auto_body_evidence():
    from areas import body_evidence
    score = np.zeros((20, 33))
    data = dict(body=np.zeros((20, 33, 2)), body_score=score)
    score[:, :11] = 1
    assert not body_evidence(data)
    score[:7, 11:13] = 1
    assert not body_evidence(data)
    score[7, 11:13] = 1
    assert body_evidence(data)
    data["body"][7, 11] = np.nan
    assert not body_evidence(data)
    score[:] = 0
    score[:, 15:23] = 1
    assert not body_evidence(data)


def test_motion_support_preserves_measurements_and_cuts():
    from areas_support import share
    def scene():
        p=np.zeros((31,3))
        p[:,2]=1
        p[:,0]=np.arange(31)%2
        def area():
            return dict(tipo="objeto",centro=p.copy(),t=p.copy(),estado=["medida"]*31,caixas=[[0,0,0,40,40]])
        a,b=area(),area()
        a["estado"][15]="estimada"
        a["centro"][15,0]=a["t"][15,0]=0
        return dict(hand=a,object=b)
    d=scene()
    share(d,1,[15])
    assert not d["hand"].get("apoios_movimento")
    share(d,1)
    assert d["hand"]["centro"][15,0]==.5
    assert d["hand"]["estado"][15]=="estimada"
    assert np.array_equal(d["hand"]["centro"],d["hand"]["t"])
    assert d["object"]["centro"][15,0]==1
    for reason in ("far","missing","opposite"):
        d=scene()
        if reason=="far":d["object"]["centro"][:,0]+=100
        if reason=="missing":d["object"]["estado"][15]="ausente"
        if reason=="opposite":d["object"]["centro"][:,0]*=-1
        share(d,1)
        assert not d["hand"].get("apoios_movimento")


def test_body_mesh_export(tmp_path,monkeypatch):
    import areas_mesh as mesh
    import pytest
    data=dict(areas={},primeiro_quadro=33,mundo=dict(focal_px=[800]*4))
    path=tmp_path/"test.json"
    mesh.capture_body(data,"clip",path,tmp_path)
    body=dict(estado=["medida","ausente","estimada","medida"],pontos2d=np.ones((4,33,2)))
    data["areas"]["Corpo"]=body
    for failure in (TimeoutError,PermissionError):
        def fail(*args,**kwargs):
            raise failure()
        monkeypatch.setattr(mesh,"bodies",fail)
        with pytest.raises(failure):mesh.capture_body(data,"clip",path,tmp_path)
        assert "mhr" not in body
    def good(video,first,rows,*args,**kwargs):
        assert first==33 and [r[0] for r in rows]==[0,2,3]
        return dict(pose=np.ones((3,127,8)),malha=np.ones((3,5,3)),origin=np.zeros((3,1,3)))
    monkeypatch.setattr(mesh,"bodies",good)
    mesh.capture_body(data,"clip",path,tmp_path)
    assert body["mhr"]["quadros"]==3
    with pytest.raises(FileExistsError):mesh.capture_body(data,"clip",path,tmp_path)


def test_camera_adaptive_guard(monkeypatch):
    L=lens()
    pts=np.random.default_rng(2).uniform([20,20],[900,1700],(60,1,2))
    D=dict(tracks=np.repeat(pts,24,1),cls=np.full(60,S.FUNDO),n=24)
    calls=[]
    original=S.solve_time
    def count(*args):
        calls.append(1)
        return original(*args)
    monkeypatch.setattr(S,"solve_time",count)
    fast=S.solve_camera(D,L)
    assert 6<=len(calls)<12
    full=S.solve_camera(D,L,adaptive=False)
    np.testing.assert_allclose(fast["R"],full["R"],atol=1e-7)
    calls.clear()
    L.cuts=[12]
    S.solve_camera(D,L)
    assert len(calls)==12

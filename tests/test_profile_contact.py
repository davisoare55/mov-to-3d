import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src/mov_to_3d_engine"))
from areas_held import _drink
from areas_support_flow import supported, refine_support


def scene(n=36):
    R = np.tile(np.eye(3), (n, 1, 1))
    t = np.tile([0.0, 0.0, 1.0], (n, 1))
    face = dict(vertices=np.zeros((468, 3)), R=R.copy(), t=np.tile([0.0, -0.115, 1.095], (n, 1)), estado=["medida"] * n)
    v = np.array([[-0.01, -0.12, 0], [0.01, -0.12, 0], [-0.04, 0.12, 0], [0.04, 0.12, 0]])
    return dict(fps=30, focal_px=800, areas=dict(Rosto=face)), R, t, t.copy(), v, np.ones(n, bool), np.full(n, 800.0)


def test_drinking_preserves_length_and_releases():
    args = scene()
    d, R, t, c, v, held, f = args
    held[-8:] = False
    ids = _drink(*args)
    assert len(ids) == 28 and np.allclose(R[28:], np.eye(3))
    np.testing.assert_allclose(np.linalg.det(R), 1, atol=1e-8)
    tip = t[15] - 0.12 * R[15, :, 1]
    assert np.linalg.norm(tip - d["areas"]["Rosto"]["t"][15]) < 0.02
    assert np.allclose(c, [0, 0, 1])


@pytest.mark.parametrize("case", ["no face", "lost", "no grip", "crossing", "too far", "wrong end", "zoom"])
def test_no_false_contact(case):
    args = scene()
    d, R, t, c, v, held, f = args
    face = d["areas"]["Rosto"]
    if case == "no face":
        d["areas"].clear()
    if case == "lost":
        face["estado"] = ["ausente"] * len(t)
    if case == "no grip":
        held[:] = False
    if case == "crossing":
        held[3:] = False
    if case == "too far":
        face["t"][:, 0] = 0.20
    if case == "wrong end":
        face["t"][:, 1] = 0.12
    if case == "zoom":
        f[0] = 920
    assert not _drink(*args)
    assert np.allclose(R, np.eye(3)) and np.allclose(t, c)


def test_support_gates():
    assert supported([0.3] * 32)
    assert not supported([np.nan] * 32)
    assert not supported([0.2] * 20 + [5] * 4 + [0.2] * 22)
    assert not supported([0.1] * 30 + [1.8] * 12, [[0.0, 0.0]] * 30 + [[1.8, 0.0]] * 12)
    assert not supported([4.0] * 24)


def test_support_unreadable_video_keeps_data(tmp_path):
    a = dict(nome="laptop", estado=["medida"] * 20, geometria=dict(frente_2d=[[[[0, 0], [1, 0], [1, 1]]]] * 20, R=[None] * 20, t=[None] * 20))
    d = dict(areas=dict(obj=a), quadros=20, tamanho=[360, 640], mundo=dict(tomada=[0] * 20), primeiro_quadro=0)
    refine_support(d, tmp_path / "missing.mov")
    assert "ancoras_locais" not in a


def test_support_stops_during_movement():
    from areas_support_flow import verified_runs

    e = [0.2] * 48 + [4.0] * 24 + [0.2] * 48
    runs = verified_runs(e, [[x, 0] for x in e])
    assert len(runs) == 2 and runs[0][1] <= 49 and runs[1][0] >= 72


def test_held_screen_does_not_lock_on_similar_background_motion(tmp_path, monkeypatch):
    import areas_support_flow as mod

    obj = dict(
        nome="cell phone",
        estado=["medida"] * 40,
        caixas=[[i, 10, 10, 70, 90] for i in range(40)],
        geometria=dict(frente_2d=[[[[0, 0], [1, 0], [1, 1]]]] * 40, R=[None] * 40, t=[None] * 40),
    )
    hand = dict(tipo="mao", inicio=4, estado=["medida"] * 16, pontos2d=[[[20, 25]] * 21] * 16)
    data = dict(areas=dict(obj=obj, hand=hand), quadros=40, tamanho=[360, 640], mundo=dict(tomada=[0] * 40), primeiro_quadro=0)
    monkeypatch.setattr(mod.cv, "VideoCapture", lambda *_: pytest.fail("must reject before decoding"))
    mod.refine_support(data, tmp_path / "clip.mov")
    assert "ancoras_locais" not in obj
    hand["estado"] = ["ausente"] * 16
    assert not mod.hand_overlap(data["areas"], obj, 40).any()


def test_withdraw_only_estimated_phone_anchor(tmp_path):
    obj = dict(
        nome="phone",
        estado=["medida"] * 20,
        caixas=[[i, 0, 0, 60, 90] for i in range(20)],
        fixo=[dict(estado="movel")],
        ancoras_locais=[dict(inicio=0, fim=20, estimada=True), dict(inicio=0, fim=20, forcado=True)],
        geometria=dict(frente_2d=[[[[0, 0], [1, 0], [1, 1]]]] * 20, R=[None] * 20, t=[None] * 20),
    )
    hand = dict(tipo="mao", estado=["medida"] * 20, pontos2d=[[[15, 30]] * 21] * 20)
    refine_support(dict(areas=dict(obj=obj, hand=hand), quadros=20, mundo=dict(tomada=[0] * 20)), tmp_path / "clip.mov")
    assert obj["ancoras_locais"] == [dict(inicio=0, fim=20, forcado=True)]

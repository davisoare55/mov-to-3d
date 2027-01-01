import numpy as np
import cv2 as cv
import areas_cuboid as ac
import pytest


@pytest.mark.parametrize(
    "change",
    [
        dict(movimento="organico"),
        dict(tipo="mao"),
        dict(forma_rigida="esfera"),
        dict(forma_rigida="cilindro"),
        dict(fixo=[{"estado": "fixo"}]),
        dict(geometria={"metodo": "paineis"}),
    ],
)
def test_preserve(change):
    a = dict(tipo="objeto", movimento="rigido", geometria={"metodo": "envoltoria_3d_do_recorte"}, recorte={"parte": "m0"})
    assert ac.candidate(a)
    assert not ac.candidate(dict(a, **change))


def test_blank_and_cut():
    mask = np.zeros((80, 150), np.uint8)
    lsd = cv.createLineSegmentDetector()
    assert ac.measure(mask, mask, lsd) is None
    mask[:40, :80] = 1
    assert ac.measure(mask, mask, lsd) is None


def test_single_independent_box(tmp_path):
    v = tmp_path / "v.avi"
    out = cv.VideoWriter(str(v), cv.VideoWriter_fourcc(*"MJPG"), 15, (320, 200))
    masks = []
    for i in range(12):
        gray = np.zeros((200, 320), np.uint8)
        R = ac.Rotation.from_euler("yx", [0.32 + i * 0.01, 0.44]).as_matrix()
        h = ac.project(ac.BOX * [1.2, 0.65, 0.6], R[None], np.array([[0.02 * i, 0, 3]]), np.array([300]), [160, 100])[0]
        p = np.rint(h).astype("int32")
        cv.fillConvexPoly(gray, cv.convexHull(p), 1)
        masks.append(gray.copy())
        gray *= 170
        for face in ac.FACES:
            cv.polylines(gray, [p[face]], True, 240, 2)
        out.write(cv.cvtColor(gray, cv.COLOR_GRAY2BGR))
    out.release()
    a = dict(
        tipo="objeto",
        movimento="rigido",
        nome="unknown",
        recorte=dict(arquivo="m.npz", parte="m", lados=[320, 200]),
        geometria=dict(metodo="caixa_estimada", vertices=(ac.BOX * 0.4).tolist()),
        R=[np.eye(3).tolist()] * 12,
        t=[[0, 0, 3]] * 12,
        estado=["medida"] * 12,
    )
    d = dict(quadros=12, areas=dict(a=a), tamanho=[320, 200], mundo=dict(centro_px=[160, 100], focal_px=[300] * 12, tomada=[0] * 12))
    ac.refine(d, tmp_path, v)
    assert "teste_arestas" not in a
    np.savez(tmp_path / "m.npz", m=np.packbits(np.array(masks).reshape(12, -1), axis=1))
    ac.refine(d, tmp_path, v)
    g = a["geometria"]
    assert g["metodo"] == "caixa_arestas" and a["teste_arestas"]["depois"] > 0.85
    assert np.allclose(np.linalg.det(g["R"]), 1) and len(g["vertices"]) == 8
    assert a["t"] == [[0, 0, 3]] * 12
    ac.refine(d, tmp_path, v)
    assert a["geometria"] is g


@pytest.mark.parametrize("mode", ["turn", "plain", "one_end", "missing"])
def test_rim_sign(tmp_path, mode):
    path = tmp_path / "can.avi"
    writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"MJPG"), 12, (160, 200))
    mask = np.zeros((200, 160), np.uint8)
    mask[25:175, 40:120] = 1
    for i in range(12):
        frame = np.zeros((200, 160, 3), np.uint8)
        frame[mask > 0] = (0, 0, 180)
        if mode != "plain":
            cv.ellipse(frame, (80, 157 if i < 6 or mode == "one_end" else 43), (32, 12), 0, 0, 360, (200, 200, 200), -1)
        writer.write(frame)
    writer.release()
    angles = ac.rim_angles(
        path if mode != "missing" else tmp_path / "missing.avi", 0, [np.packbits(mask)] * 12, 160, 200, [[80, 100, 80, 0, 150]] * 12, np.zeros(12), np.full(12, 500), 0.54
    )
    if mode == "turn":
        assert angles[0] < 0 < angles[-1]
    else:
        assert angles is None

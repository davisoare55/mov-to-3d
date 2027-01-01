"""Independent latitude fixtures including wrong reflection, glare, loss and no texture."""

from copy import deepcopy

import cv2 as cv
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import areas_latitude as L
import areas_outline3d as O


def fixture(tmp_path, monkeypatch, kind, mode, direction):
    n = 16
    v, faces = O.model(kind, 0.7)
    a = np.linspace(0.19, 0.27, n) * direction
    base = Rotation.from_euler("z", np.linspace(-0.24, 0.20, n)[:, None]).as_matrix()
    actual = base @ Rotation.from_euler("x", a[:, None]).as_matrix()
    prior = base @ Rotation.from_euler("x", -a[:, None]).as_matrix()
    p = np.array([[0.0, 0.0, 3.9]] * n)
    frames = []
    masks = []
    principal = [101.0, 104.0]
    focal = np.linspace(407, 510, n)
    # Tessellate the textured surface independently of the solver samples.
    profile = v[np.r_[True, np.diff(v[:, 1]) > 1.0e-6]]
    y = np.linspace(-0.5, 0.5, 65)
    rho = np.interp(y, profile[:, 1], np.hypot(profile[:, 0], profile[:, 2]))
    b = np.arange(48) * np.pi / 24
    dense = np.stack((rho[:, None] * np.cos(b), y[:, None] + b * 0.0, rho[:, None] * np.sin(b)), axis=2)
    for i in range(n):
        uv = O.proxy.project(v, actual[i], p[i], focal[i], principal)
        mask = O.proxy.silhouette(uv, faces, (208, 202), False)
        masks.append(np.packbits(mask, axis=None))
        xyz = dense @ actual[i].T + p[i]
        uv = np.rint(xyz[:, :, :2] * focal[i] / xyz[:, :, 2:] + principal).astype("i")
        image = np.zeros(mask.shape, np.uint8)
        rows, cols = np.unravel_index(np.argsort(xyz[:-1, :, 2].ravel())[::-1], (64, 48))
        if mode not in ("plain", "glare", "noise"):
            for row, col in zip(rows, cols):
                j = (col + 1) % 48
                quad = [uv[row, col], uv[row, j], uv[row + 1, j], uv[row + 1, col]]
                on = (row % 17 < 3) if mode != "vertical" else (col % 9 < 3)
                cv.fillConvexPoly(image, np.array(quad), int((202 if on else 50) * (0.83 + i * 0.017)))
        else:
            image[mask > 0] = 120
            if mode == "glare":
                cv.circle(image, (101 + i, 104), 8, 213, -1)
            if mode == "noise":
                image = np.random.default_rng(i + 1).integers(0, 255, image.shape, dtype=np.uint8)
        image[mask == 0] = 25
        frames.append(cv.cvtColor(cv.GaussianBlur(image, (5, 5), 0.83), cv.COLOR_GRAY2BGR))
    np.savez(tmp_path / "m.npz", m=np.asarray(masks))
    g = dict(
        encaixe_contorno={"referencia": "mascara"},
        vertices=v.tolist(),
        faces=faces,
        R=prior.tolist(),
        t=p.tolist(),
        sem_suporte=[],
        quadros_interpolados=[],
        giro_axial="indeterminado",
    )
    obj = dict(geometria=g, nome=kind, estado=["estimada"] * n, tipo="objeto", movimento="rigido", recorte=dict(arquivo="m.npz", parte="m", lados=[202, 208]))
    d = dict(mundo=dict(centro_px=principal, tomada=[0] * n, focal_px=focal.tolist()), quadros=n, tamanho=[202, 208], opcoes=dict(automatico=True))
    if mode == "short":
        frames.pop()
    if mode == "locked":
        obj["travada"] = True
    if mode == "manual":
        obj["manual"] = True
    if mode == "trial":
        g["giro_axial"] = "fluxo_relativo"
    if mode == "off":
        d["opcoes"]["recuperacao"] = "off"
    if mode == "camera":
        d["mundo"]["focal_px"][1] = np.nan
    if mode == "cut":
        d["mundo"]["tomada"][-2:] = [1, 1]
    if mode == "missing":
        obj["estado"][7] = "ausente"
    if mode == "damage":
        g["R"][2][1][1] = 3
    if mode == "invalid":
        g["sem_suporte"] = [n]
    if mode == "eta":
        g["quadros_interpolados"] = [-1]
    if mode == "mask":
        obj["recorte"]["parte"] = "other"
    if mode == "skip":
        g["sem_suporte"] = [8]
    if mode == "small":
        g["vertices"] = []

    class Input:
        def __init__(self, src):
            self.rows = iter(frames)

        def get(self, key):
            return 0

        def read(self):
            im = next(self.rows, None)
            return im is not None, im

        def release(self):
            pass

    monkeypatch.setattr(cv, "VideoCapture", Input)
    return obj, d, g, actual


@pytest.mark.parametrize("kind", ["egg", "cylinder"])
@pytest.mark.parametrize("direction", [-1, 1])
def test_horizontal_texture_disambiguates_the_sign_without_inventing_spin(tmp_path, monkeypatch, kind, direction):
    a, d, g, truth = fixture(tmp_path, monkeypatch, kind, "bands", direction)
    before = deepcopy(a)
    L.refine(a, d, tmp_path, "rings.mp4")
    assert g.get("inclinacao_por_textura")
    actual = np.array(g["R"])
    assert np.median(np.linalg.norm(actual[:, :, 1] - truth[:, :, 1], axis=1)) < 0.07
    np.testing.assert_allclose(np.linalg.det(actual), 1.0)
    assert g["giro_axial"] == "indeterminado" and a["estado"] == before["estado"]
    after = deepcopy(a)
    L.refine(a, d, tmp_path, "rings.mp4")
    assert a == after


@pytest.mark.parametrize(
    "mode", ["plain", "glare", "noise", "vertical", "short", "locked", "manual", "trial", "off", "camera", "cut", "missing", "damage", "invalid", "eta", "mask", "skip", "small"]
)
def test_reject_false_clues_and_incomplete_runs(tmp_path, monkeypatch, mode):
    a, d, g, truth = fixture(tmp_path, monkeypatch, "egg", mode, 1)
    before = deepcopy(a)
    L.refine(a, d, tmp_path, "loss.mp4")
    assert a == before


def test_only_existing_interpolation_can_follow_a_verified_tilt():
    old = np.repeat(np.eye(3)[None], 8, axis=0)
    new = old.copy()
    new[2] = Rotation.from_rotvec([0.3, 0.0, 0.0]).as_matrix()
    measured = np.array([False, False, True, False, False, True, False, False])
    support = np.array([False, True, True, True, True, True, False, True])
    L.blend_gaps(old, new, support, measured)
    angle = Rotation.from_matrix(new).magnitude()
    np.testing.assert_allclose(angle, [0.0, 0.3, 0.3, 0.2, 0.1, 0.0, 0.0, 0.0], atol=1.0e-9)
    assert np.isfinite(angle).all()

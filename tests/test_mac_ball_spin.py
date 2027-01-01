"""Known spherical material filmed with zoom, without scene-specific fixtures."""

import cv2 as cv
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import areas_ball_spin as B
from areas_place import physical_rigid_pose


def sequence(n=13, pattern="material"):
    y, x = np.mgrid[:154, :188]
    f = np.linspace(190.0, 262.0, n)
    pp = np.array([94.0, 77.0])
    pos = np.c_[np.linspace(-0.25, 0.25, n), np.ones(n) * 0.14, 5.0 + np.linspace(0.18, 0, n)]
    r = Rotation.from_rotvec(np.arange(n)[:, None] * [0.051, -0.035, 0.073]).as_matrix()
    raw = np.repeat(np.eye(3)[None], n, 0)
    raw[:, 2] *= (f[0] / f)[:, None]
    t = pos.copy()
    t[:, 2] *= f[0] / f
    im = []
    bits = []
    for i in range(n):
        ray = np.dstack([(x - pp[0]) / f[i], (y - pp[1]) / f[i], np.ones_like(x)])
        dot = ray @ pos[i]
        v2 = np.sum(ray * ray, axis=2)
        det = dot**2 - v2 * (pos[i] @ pos[i] - 1.0)
        m = det > 0
        xyz = ray * ((dot - np.sqrt(np.maximum(0, det))) / v2)[:, :, None] - pos[i]
        u, v, w = (xyz @ r[i]).transpose(2, 0, 1)
        if pattern == "material":
            value = (115.0 + 48.0 * np.sin(16 * u + 7 * v) + 39.0 * np.sin(21 * v + 4 * w) + 24.0 * np.sin(26 * w + 9 * u)) * (1.0 + 0.12 * np.cos(i))
        else:
            value = np.full(x.shape, 172.0)
            if pattern == "glint":
                value += 60 * np.exp(-((x - 89 - i) ** 2 + (y - 71) ** 2) / 7.0)
            if pattern == "smooth":
                value += 50 * xyz[:, :, 0]
        im.append(cv.cvtColor(np.where(m, value, 5).clip(0, 255).astype("uint8"), cv.COLOR_GRAY2BGR))
        bits.append(np.packbits(m))
    g = dict(metodo="esfera_cone_tangente", raio=1.0, R=raw.tolist(), t=t.tolist())
    a = dict(tipo="objeto", movimento="rigido", forma_rigida="esfera", R=raw.tolist(), t=t.tolist(), estado=["detectada"] * n, geometria=g)
    d = dict(quadros=n, opcoes={"automatico": True}, focal_px=f[0], tamanho=[188, 154], mundo=dict(focal_px=f.tolist(), centro_px=pp.tolist(), tomada=[0] * n))
    return a, d, g, r, im, (np.array(bits), 188, 154)


def run(monkeypatch, case):
    a, d, g, _, images, bits = case
    monkeypatch.setattr(B, "packed", lambda *args: bits)

    def open_stream(path):
        class Stream:
            released = False
            index = 0

            def read(self):
                self.index += 1
                return (True, images[self.index - 1]) if self.index <= len(images) else (False, None)

            def get(self, k):
                return self.index

            def release(self):
                self.released = True

        return Stream()

    monkeypatch.setattr(B.cv, "VideoCapture", open_stream)
    B.refine(a, d, "cache", "source.mp4")


def test_relative_texture_against_raytrace_with_variable_zoom(monkeypatch):
    case = sequence()
    a, d, g, target, *_ = case
    run(monkeypatch, case)
    obs, p = physical_rigid_pose(g, np.array(d["mundo"]["focal_px"]) / d["focal_px"])
    errs = Rotation.from_matrix(target @ np.swapaxes(obs, 1, 2)).magnitude()
    assert max(errs) < np.radians(2.0)
    assert g["base_sem_giro"] == a["R"] and g["t"] == a["t"]
    assert g["giros_verificados"] == [dict(inicio=0, fim=12, origem="disco_perspectivo")]
    assert g["giro_superficie"][0] is None


@pytest.mark.parametrize(
    "issue",
    [
        "clip_end",
        "fixed",
        "locked",
        "turn_off",
        "side",
        "manual",
        "reflect",
        "smooth",
        "glint",
        "plain",
        "no_depth",
        "spin",
        "predicted",
        "support",
        "partial",
        "corrupt",
        "no_data",
    ],
)
def test_refuse_ambiguous_or_locked_material(monkeypatch, issue):
    case = sequence(pattern=issue if issue in ("smooth", "glint", "plain") else "material")
    a, d, g, r, images, bits = case
    if issue == "clip_end":
        images.pop()
    if issue == "fixed":
        a["fixo"] = [{"estado": "fixo"}]
    if issue == "locked":
        a["travada"] = True
    if issue == "turn_off":
        d["opcoes"]["automatico"] = False
    if issue == "side":
        g["metodo"] = "ovo"
    if issue == "manual":
        a["manual"] = True
    if issue == "reflect":
        g["R"][3][1][1] = -1
    if issue == "no_depth":
        g["raio"] = 0
    if issue == "spin":
        g["giro_superficie"] = ["calibrado"]
    if issue == "predicted":
        a["estado"] = ["estimada"] * len(images)
    if issue == "support":
        g["apoio_mao"] = True
    if issue == "partial":
        bits[0][:] = 0
    if issue == "corrupt":
        d["mundo"]["focal_px"][0] = float("nan")
    if issue == "no_data":
        case = (*case[:-1], None)
    before = str(a)
    run(monkeypatch, case)
    assert str(a) == before


@pytest.mark.parametrize("issue", ["pause", "cut", "missing", "interpolated"])
def test_no_phase_carried_from_unobserved_interval(monkeypatch, issue):
    case = sequence(n=15)
    a, d, g, r, images, bits = case
    if issue == "pause":
        d["mundo"]["tomada"][7:] = [1] * 8
    if issue == "cut":
        d["cortes"] = [7]
    if issue == "missing":
        a["estado"][7] = "ausente"
    if issue == "interpolated":
        g["quadros_interpolados"] = [7]
    run(monkeypatch, case)
    assert g["giro_superficie"][7] is None and g["R"][7] == a["R"][7]
    assert len(g["giros_verificados"]) == 2
    assert g["giros_verificados"][0]["fim"] == 6
    assert g["giros_verificados"][1]["inicio"] >= 7

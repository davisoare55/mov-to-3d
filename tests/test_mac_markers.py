"""Independent camera refinements with unsurveyed targets. Coordinates vary by seed."""

import copy
import cv2 as cv
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import areas_markers as M
from areas_options import Options
from areas_solve import Lens, quality
from areas_static import _misfit, _triangulate


def camera(seed=94, flat=False):
    rng = np.random.default_rng(seed)
    n = 81
    c = np.array([720.0, 420.0])
    f = 1120.0
    u = np.linspace(-1.0, 1.0, n)
    C = np.column_stack((0.69 * u, 0.06 * np.sin(4 * u), 0.24 * np.sin(2 * u)))
    v = np.column_stack((0.015 * np.sin(6 * u), 0.04 * u, 0.05 * u))
    r = Rotation.from_rotvec(v).as_matrix()
    fl = f * (1 + 0.12 * np.cos(2 * u))

    def project(points):
        p = np.einsum("tij,ptj->pti", r, points[:, None] - C)
        return c + fl[None, :, None] * p[:, :, :2] / p[:, :, 2:]

    a, b = np.mgrid[-2:3, -1:2].reshape(2, -1)
    z = rng.uniform(4.0, 8.0, len(a)) if not flat else np.full(len(a), 5.0)
    O = np.c_[a * 0.172 * z, b * 0.2 * z, z]
    offset = Rotation.from_rotvec(rng.normal(0, 0.16, (len(z), 3))).as_matrix()
    shift = (M.SQUARE @ offset.transpose(0, 2, 1)) * rng.uniform(0.10, 0.2, len(a))[:, None, None]
    if flat:
        shift[:] = M.SQUARE * 0.18
    xyz = O[:, None] + shift
    vision = project(xyz.reshape(-1, 3)).reshape(-1, 4, n, 2).transpose(0, 2, 1, 3)
    vision += rng.normal(0, 0.06, vision.shape)
    bad = np.any((vision < 10) | (vision >= 2 * c - 10), axis=(2, 3))
    vision[bad] = np.nan
    sample = rng.uniform([-1.6, -0.9, 3.8], [1.6, 0.9, 8.3], (147, 3))
    tracks = project(sample)
    tracks += rng.normal(0, 0.14, tracks.shape)
    tracks[np.any((tracks < 0) | (tracks >= 2 * c), axis=2)] = np.nan
    lens = Lens(c * 2, f)
    lens.provisional = True
    error = 0.008 * np.sin(u * 3.4) + 0.002
    fs = fl * (1.0 + error)
    drift = C.copy()
    drift[:, 2] -= error * 5.35
    drift[:, 1] += 0.004 * np.cos(6.0 * u)
    X, _ = _triangulate(drift, r.transpose(0, 2, 1), fs, c, tracks, np.isfinite(tracks).all(2))
    errors = _misfit(X, drift, r.transpose(0, 2, 1), fs, c, tracks)
    state, e, count = quality(errors)
    cam = dict(
        movimento="anda",
        R=r.copy(),
        t=-(r @ drift[..., None])[..., 0],
        zoom=fs / f,
        d=errors,
        estado=state,
        erro_px=e,
        pontos=count,
        X=X,
    )
    bg = dict(tracks=tracks, cls=np.zeros(len(tracks), int))
    return cam, bg, lens, vision, C, fl


def run(monkeypatch, bundle):
    cam, bg, lens, obs, _, _ = bundle
    monkeypatch.setattr(M, "collect", lambda *args: obs)
    return M.refine(cam, bg, lens, Options(), ("demo", 0), lambda _: None)


@pytest.mark.parametrize("seed", [72, 94, 317])
def test_focal_centers_and_rotation_without_any_true_positions(monkeypatch, seed):
    b = camera(seed)
    cam, bg, lens, obs, C, f = b
    orig = copy.deepcopy(cam)
    out = run(monkeypatch, b)
    assert out is not cam and out["marcadores_cenario"]["controle"] > 60

    def error(s):
        X = M.centers((s["R"], s["t"]))
        # No positions or lengths are surveyed. Remove just one global
        # origin and scale for the trajectory test, keeping its axes fixed.
        Y = X - X.mean(0)
        k = np.sum(Y * (C - C.mean(0))) / np.sum(Y * Y)
        return [
            np.median(np.linalg.norm(k * Y + C.mean(0) - C, axis=1)),
            np.median(abs(s["zoom"] * lens.f - f)),
        ]

    assert np.all(np.asarray(error(out)) < np.array(error(cam)) * 0.42)
    direct = lambda a: np.linalg.norm(M.centers((a["R"], a["t"])) - C, axis=1)
    assert np.median(direct(out)) < np.median(direct(cam))
    assert np.max(abs(out["R"] @ out["R"].transpose(0, 2, 1) - np.eye(3))) < 1.0e-8
    for k in ("X", "d", "zoom", "t", "R"):
        assert np.array_equal(cam[k], orig[k], equal_nan=True)
    assert out is M.refine(out, bg, lens, Options(), ("demo", 0), print)


@pytest.mark.parametrize(
    "why",
    [
        "no_video",
        "zoom_locked",
        "manual",
        "locked",
        "empty",
        "short",
        "bad_zoom",
        "bad_R",
        "flat",
        "lost",
        "cut",
        "desync",
        "tiny",
        "occlusion",
        "duplicates",
        "moving",
        "malformed",
        "too_many",
        "nan",
        "sparse",
        "out_of_bounds",
        "focal",
        "thin",
        "fixed",
        "unshared",
        "disabled",
        "angle",
        "unstable",
        "misfit",
    ],
)
def test_no_false_calibration(monkeypatch, why):
    bundle = camera(flat=why == "flat")
    cam, bg, lens, obs, C, f = bundle
    if why == "manual":
        cam["manual"] = True
    if why == "locked":
        cam["travada"] = True
    if why == "empty":
        obs = None
    if why == "zoom_locked":
        lens.provisional = False
    if why == "short":
        cam["estado"] = cam["estado"][:41]
    if why == "bad_zoom":
        cam["zoom"][4] = 0.0
    if why == "bad_R":
        cam["R"][3] *= -1
    if why == "lost":
        cam["estado"][2] = "estimada"
    if why == "cut":
        lens.cuts = [13]
    if why == "desync":
        obs = obs[:, 1:]
    if why == "tiny":
        obs = obs[:3]
    if why == "occlusion":
        obs[:, 42:56] = np.nan
    if why == "duplicates":
        obs[:] = obs[3]
    if why == "moving":
        obs[:, :, 1:, 1] += np.sin(np.arange(81) * 0.33)[None, :, None] * 32
    if why == "malformed":
        obs = obs[:, :, :, 0]
    if why == "too_many":
        obs = np.repeat(obs, 15, axis=0)
    if why == "nan":
        obs[:] = np.nan
    if why == "sparse":
        bg["cls"][:130] = 1
    if why == "out_of_bounds":
        obs[-2, 1, 2] = [3500, 3600]
    if why == "focal":
        lens.f = float("nan")
    if why == "thin":
        bg["tracks"][:, 1] = np.nan
    if why == "fixed":
        cam["movimento"] = "gira"
    if why == "angle":
        cam["t"][:] = 0
    if why == "unstable":
        obs += np.random.default_rng(44).normal(0, 16, obs.shape)
    if why == "misfit":
        obs[:, :, 1, 0] += 28.0
    monkeypatch.setattr(M, "collect", lambda *args: obs)
    o = Options(share=why != "unshared", recovery="off" if why == "disabled" else "auto")
    assert M.refine(cam, bg, lens, o, None if why == "no_video" else ("demo", 0), print) is cam


@pytest.mark.parametrize(
    "failure", [TimeoutError, ValueError, cv.error, OSError, AttributeError, np.linalg.LinAlgError]
)
def test_resume_after_failed_optional_pass(monkeypatch, failure):
    batch = camera()
    cam, bg, lens, obs, _, _ = batch
    events = []

    def fail(*a):
        raise failure("test")

    monkeypatch.setattr(M, "collect", fail)
    assert M.refine(cam, bg, lens, Options(), ("demo", 0), events.append) is cam and len(events) == 1
    assert run(monkeypatch, batch) is not cam


class Video:
    def __init__(self, image):
        self.image = image
        self.closed = False

    def isOpened(self):
        return True

    def get(self, k):
        return 0

    def release(self):
        self.closed = True

    def read(self):
        return (self.image is not None, self.image)


@pytest.mark.parametrize(
    "case", ["ok", "duplicate", "blank", "timeout", "missing", "truncated", "small", "short"]
)
def test_real_marker_decode_and_capture_release(monkeypatch, case):
    frame = np.full((288, 512, 3), 217, np.uint8)
    dc = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_5X5_250)
    for n in range(9):
        x = 65 + (n % 3) * 157
        y = 24 + (n // 3) * 86
        if case == "blank":
            continue
        id = 7 if case == "duplicate" else n
        patch = cv.aruco.generateImageMarker(dc, id, 56)
        frame[y : y + 56, x : x + 56] = patch[:, :, None]
    source = Video(None if case == "missing" else frame)
    if case == "truncated":
        calls = iter([(True, frame)] * 5)
        source.read = lambda: next(calls, (False, None))
    monkeypatch.setattr(cv, "VideoCapture", lambda _: source)
    if case == "timeout":
        with pytest.raises(TimeoutError):
            M.collect("file", 0, 47, [512, 288], timeout=-1)
    else:
        result = M.collect(
            "file", 0, 47 if case != "short" else 10, [512, 288] if case != "small" else [64, 40]
        )
        if case == "ok":
            assert result.shape == (9, 47, 4, 2)
            assert np.linalg.norm(result[0, 0, 0] - [65, 24]) < 0.4
        else:
            assert result is None
    if case not in ("short", "small"):
        assert source.closed

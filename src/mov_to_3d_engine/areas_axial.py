"""Estimate relative spin from label features on a fixed circular cylinder."""

from pathlib import Path
import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation
from areas_clip import seek


def surface(uv, R, t, f, pp, radius, height):
    d = np.column_stack(((uv - pp) / f, np.ones(len(uv)))) @ R
    o = -t @ R
    a = np.maximum(1e-12, (d[:, ::2] ** 2).sum(1))
    b = d[:, ::2] @ o[::2]
    disc = b * b - a * (o[::2] @ o[::2] - radius**2)
    z = (-b - np.sqrt(np.maximum(disc, 0))) / a
    p = o + z[:, None] * d
    good = (disc > 0.16 * a * radius**2) & (z > 0) & (abs(p[:, 1]) < 0.41 * height)
    return np.arctan2(p[:, 0], p[:, 2]), p[:, 1], good


def step(prev, img, masks, pose, radius, height, pp):
    pts = cv.goodFeaturesToTrack(prev, 140, 0.012, 4, mask=masks[0])
    if pts is None or len(pts) < 8:
        return None
    opt = dict(winSize=(17, 17), maxLevel=2)
    nxt, s, e = cv.calcOpticalFlowPyrLK(prev, img, pts, None, **opt)
    back, b, _ = cv.calcOpticalFlowPyrLK(img, prev, nxt, None, **opt)
    x, y = np.rint(nxt[:, 0]).astype(int).T
    ok = (s[:, 0] * b[:, 0] > 0) & (e[:, 0] < 24) & (np.linalg.norm(back - pts, axis=2)[:, 0] < 0.85)
    ok &= masks[1][y.clip(0, img.shape[0] - 1), x.clip(0, img.shape[1] - 1)] > 0
    u, v = [surface(p[:, 0], *q, pp, radius, height) for p, q in zip((pts, nxt), pose)]
    diff = np.angle(np.exp(1j * (v[0] - u[0])))
    ok &= u[2] & v[2] & (abs(u[1] - v[1]) < 0.07 * height) & (abs(diff) < 0.45)
    if ok.sum() < 8:
        return None
    med = np.median(diff[ok])
    keep = ok & (abs(diff - med) < 0.075)
    if keep.sum() < max(7, 0.60 * ok.sum()) or np.ptp(u[1][keep]) < 0.16 * height:
        return None
    # Require improvement on a separate lattice across the label, including weak texture.
    delta = float(np.median(diff[keep]))
    x, y, w, h = cv.boundingRect(masks[0])
    stride = max(3, int(np.sqrt(w * h / 1800)))
    uv = np.mgrid[x : x + w : stride, y : y + h : stride].reshape(2, -1).T
    (r0, t0, f0), (r1, t1, f1) = pose
    theta, level, valid = surface(uv, r0, t0, f0, pp, radius, height)
    valid &= masks[0][uv[:, 1], uv[:, 0]] > 0
    if valid.sum() < 30:
        return None
    uv, theta, level = uv[valid], theta[valid], level[valid]
    lum = prev[uv[:, 1], uv[:, 0]].astype(float)

    def residual(angle):
        p = np.c_[radius * np.sin(theta + angle), level, radius * np.cos(theta + angle)] @ r1.T + t1
        dest = (p[:, :2] * f1 / p[:, 2:] + pp).astype(np.float32)[:, None, :]
        sample = cv.remap(img, dest, None, cv.INTER_LINEAR).ravel()
        return np.minimum(60, abs(lum - sample)).mean()

    if residual(delta) >= 0.98 * residual(0):
        return None
    return delta, int(keep.sum()), float(np.median(abs(diff[keep] - med)))


def match_texture(prev, img, masks, poses, radius, height=None, seed=None):
    """Fit rotation on even lattice samples and verify on disjoint odd samples."""
    (r0, t0, f0, pp), (r1, t1, f1, _) = poses
    x, y, w, h = cv.boundingRect(masks[0])
    if min(w, h) < 14 or min(t0[2], t1[2]) <= radius:
        return None
    stride = max(1, int(np.sqrt(w * h / 1200)))
    uv = np.mgrid[x : x + w : stride, y : y + h : stride].reshape(2, -1).T
    valid = masks[0][uv[:, 1], uv[:, 0]] > 0
    if height is None:
        rays = np.c_[(uv - pp) / f0, np.ones(len(uv))]
        den = (rays * rays).sum(1)
        b = rays @ t0
        det = b * b - den * (t0 @ t0 - radius**2)
        valid &= det > 0.25 * den * radius**2
        p = (rays * ((b - np.sqrt(np.maximum(det, 0))) / den)[:, None] - t0) @ r0
    else:
        th, level, ok = surface(uv, r0, t0, f0, pp, radius, height)
        valid &= ok
        p = np.c_[np.sin(th) * radius, level, np.cos(th) * radius]
    if valid.sum() < 90:
        return None
    uv, p = uv[valid], p[valid]
    lum = prev[uv[:, 1], uv[:, 0]].astype(float)
    if np.std(lum) < 5:
        return None

    def evaluate(angles):
        q = p @ Rotation.from_rotvec(angles).as_matrix().transpose(0, 2, 1) @ r1.T + t1
        pix = (q[:, :, :2] * f1 / q[:, :, 2:] + pp).astype("float32")
        val = cv.remap(img, pix, None, cv.INTER_LINEAR).astype(float)
        ok = cv.remap(masks[1], pix, None, cv.INTER_NEAREST) > 0
        err = np.where(ok, np.minimum(abs(val - lum), 50), 50.0)
        return np.array([err[:, ::2].mean(1), err[:, 1::2].mean(1), ok.mean(1)]).T

    angles = np.zeros(3)
    zero = evaluate(angles[None])[0]
    if zero[2] < 0.65:
        return None
    axes = np.eye(3) if height is None else np.eye(3)[1:2]
    for size in (0.12, 0.06, 0.03, 0.015, 0.0075):
        for axis in axes:
            trials = angles + np.arange(-2, 3)[:, None] * size * axis
            if seed is not None:
                trials = np.vstack([trials, [0, seed[0], 0]])
            scores = evaluate(trials)
            angles = trials[np.argmin(scores[:, 0] + np.linalg.norm(trials, axis=1) * 0.8)]
    best = evaluate(angles[None])[0]
    if best[2] < 0.78 or np.linalg.norm(angles) > 0.42 or np.any(best[:2] >= 0.96 * zero[:2]) or zero[1] - best[1] < 0.35:
        return None
    if height is None:
        # Reject fits dominated by a moving highlight or weak local contrast.
        if zero[1] < 3 or np.std(lum) < 8:
            return None
    return angles, [float(zero[1]), float(best[1]), len(lum) // 2]


def color_check(images, poses, radius, angle):
    (r, t, f, pp), (r1, t1, f1, _) = poses
    grid = np.mgrid[-0.85:0.86:0.05, -0.85:0.86:0.05].reshape(2, -1).T
    uv = (t[:2] + grid * radius) * f / t[2] + pp
    rays = np.c_[(uv - pp) / f, np.ones(len(uv))]
    den = (rays * rays).sum(1)
    b = rays @ t
    det = b * b - den * (t @ t - radius**2)
    ok = det > 0.25 * den * radius**2
    if ok.sum() < 100:
        return False
    p = (rays[ok] * ((b[ok] - np.sqrt(det[ok])) / den[ok])[:, None] - t) @ r

    def sample(im, px):
        return cv.remap(im, px.astype("float32")[:, None, :], None, cv.INTER_LINEAR).astype(float)

    ref = sample(images[0], uv[ok])

    def error(D):
        q = p @ D.T @ r1.T + t1
        return np.minimum(abs(sample(images[1], q[:, :2] * f1 / q[:, 2:] + pp) - ref), 60).mean()

    return error(Rotation.from_rotvec(angle).as_matrix()) < 0.99 * error(np.eye(3))


def refine_spin(a, data, cache, video):
    g = a["geometria"]
    ball = g.get("metodo") == "esfera_cone_tangente"
    if "giro_superficie" in g or g.get("fixos") or g.get("apoio_mao"):
        return
    if any(q.get("estado") == "fixo" for q in a.get("fixo", [])):
        return
    if not ball and (g.get("giro_axial") != "indeterminado" or "encaixe_contorno" not in g):
        return
    rec = a.get("recorte")
    if not rec or data["quadros"] > 600:
        return
    w, h = rec["lados"]
    if w * h * data["quadros"] > 1000000000:
        return
    path = Path(cache) / Path(rec["arquivo"]).name
    if not path.is_file() or path.is_symlink():
        return
    with np.load(path, allow_pickle=False) as archive:
        bits = archive[rec["parte"]]
    scale = w / data["tamanho"][0]
    pp = np.array(data["mundo"]["centro_px"]) * scale
    f = np.array(data["mundo"]["focal_px"]) * scale
    shots = data["mundo"]["tomada"]
    R = np.array(g.get("R", a["R"]), float)
    t = np.array(g.get("t", a["t"]), float)
    if len(R) != len(bits) or len(R) != len(f) or not np.allclose(np.linalg.det(R), 1, atol=0.001):
        return
    poses = list(zip(R, t, f, [pp] * len(f)))
    width, height, _ = np.ptp(g["vertices"], axis=0)
    radius = g["raio"] if ball else width / 2
    stream = cv.VideoCapture(str(video))
    steps = [None]
    increments = [np.zeros(3)]
    support = [None]
    prev = old = last_color = None  # Filled by frame zero before comparing a pair.
    try:
        if not seek(stream, data.get("primeiro_quadro", 0), video):
            return
        for i, row in enumerate(bits):
            ok, img = stream.read()
            if not ok:
                return
            color = cv.resize(img, (w, h))
            gray = cv.cvtColor(color, cv.COLOR_BGR2GRAY)
            mask = cv.erode(np.unpackbits(row, count=w * h).reshape(h, w), np.ones((7, 7), np.uint8))
            if i:
                estimate = seed = None
                if shots[i] == shots[i - 1] and all(s in ("detectada", "medida") for s in a["estado"][i - 1 : i + 1]):
                    if not ball:
                        seed = step(prev, gray, (old, mask), [q[:3] for q in poses[i - 1 : i + 1]], radius, height, pp)
                    estimate = match_texture(prev, gray, (old, mask), poses[i - 1 : i + 1], radius, None if ball else height, seed)
                if ball and estimate and not color_check((last_color, color), poses[i - 1 : i + 1], radius, estimate[0]):
                    estimate = None
                delta, score = estimate if estimate else (np.array([0.0, seed[0] if seed else 0.0, 0.0]), None)
                steps.append(score)
                increments.append(delta)
                support.append(seed if not estimate else [float(delta[1]), score[2], None])
            prev, old, last_color = gray, mask, color
    finally:
        stream.release()
    if sum(x is not None for x in support) < 3:
        return
    current = np.eye(3)
    result = []
    bridges = {q["quadro"]: q for q in g.get("continuidade", [])}
    for i, delta in enumerate(increments):
        if i and shots[i] != shots[i - 1]:
            current = np.eye(3)
        current = Rotation.from_rotvec(delta).as_matrix() @ current
        result.append((R[i] @ current).tolist())
        if i in bridges:
            bridges[i]["R"] = (np.array(bridges[i]["R"]) @ current).tolist()
    g.update(R=result, t=t.tolist(), giro_superficie=steps, incrementos_rad=np.asarray(increments).tolist())
    if not ball:
        g.update(giro_axial="fluxo_relativo", suporte_giro=support, giro_rad=np.cumsum(np.array(increments)[:, 1]).tolist())

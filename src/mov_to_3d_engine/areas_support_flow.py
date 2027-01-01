"""Validate support against nearby background before smoothing in its moving image frame."""

import cv2 as cv
import numpy as np
from scipy.ndimage import median_filter, gaussian_filter1d
from areas_clip import seek


def flow(a, b, mask):
    p = cv.goodFeaturesToTrack(a, 120, 0.008, 5, mask=mask)
    if p is None or len(p) < 6:
        return None
    q, k, _ = cv.calcOpticalFlowPyrLK(a, b, p, None, winSize=(15, 15), maxLevel=2)
    rev, h, _ = cv.calcOpticalFlowPyrLK(b, a, q, None, winSize=(15, 15), maxLevel=2)
    good = (k * h).ravel().astype(bool) & (np.linalg.norm((p - rev)[:, 0], axis=1) < 0.7)
    if good.sum() < 6:
        return None
    A, ok = cv.estimateAffinePartial2D(p[good], q[good], ransacReprojThreshold=1.5)
    if A is None or ok.sum() < 5 or ok.mean() < 0.45 or abs(np.linalg.det(A[:, :2]) - 1) > 0.12:
        return None
    return np.vstack([A, [0, 0, 1]])


def supported(errors, drift=None):
    e = np.asarray(errors)
    good = np.isfinite(e)
    if good.sum() < max(8, 0.45 * len(e)):
        return False
    if drift is not None:
        # Persistent relative motion can be slow enough to pass each pair.
        v = np.asarray(drift)
        for start in range(0, len(v) - 11, 6):
            block = v[start : start + 12]
            if np.isfinite(block).all(1).sum() < 10:
                continue
            center = np.nanmedian(block, axis=0)
            coherent = np.nanmedian(np.linalg.norm(block - center, axis=1)) < 0.6 * np.linalg.norm(center)
            if coherent and np.linalg.norm(center) > 1.5:
                return False
    return np.median(e[good]) < 1.2 and np.percentile(e[good], 90) < 3.5 and not np.any(np.convolve((e > 3.5).astype(int), np.ones(4), mode="valid") >= 4)


def stabilize(a, lo, hi, steps, w, scale):
    g = a["geometria"]
    v = np.asarray(g["vertices"], float)
    faces = g["faces"]
    if len(v) == 240 and a["nome"] != "laptop":
        m = 24
        v = v[::5]
        faces = [list(range(m)), list(range(m, 2 * m))] + [[j, (j + 1) % m, (j + 1) % m + m, j + m] for j in range(0, m, 6)]
    if len(v) > 64:
        return
    R = np.asarray(g["R"][lo:hi])
    t = np.asarray(g["t"][lo:hi])
    raw = v @ R.transpose(0, 2, 1) + t[:, None]
    if not np.isfinite(raw).all() or raw[:, :, 2].min() <= 0.01:
        return
    f = np.asarray(w["focal_px"][lo:hi])[:, None, None] * scale
    c = np.asarray(w["centro_px"]) * scale

    def project(x):
        return x[:, :, :2] * f / x[:, :, 2:] + c

    def warp(x, H):
        return x @ H[:, :2, :2].transpose(0, 2, 1) + H[:, None, :2, 2]

    transforms = [np.eye(3)]
    for H in steps:
        transforms.append(H @ transforms[-1])
    transforms = np.asarray(transforms)
    xy = project(raw)
    local = warp(xy, np.linalg.inv(transforms))

    def smooth(x):
        return gaussian_filter1d(median_filter(x, (5, 1, 1), mode="nearest"), 2, axis=0, mode="nearest")

    target = warp(smooth(local), transforms)
    depth = smooth(raw[:, :, 2:])
    cloud = np.concatenate([(target - c) * depth / f, depth], axis=2)
    center = v.mean(0)
    u, _, vt = np.linalg.svd((v - center).T @ (cloud - cloud.mean(1, keepdims=True)))
    u[:, :, 2] *= np.linalg.det(u @ vt)[:, None]
    result = (v - center) @ (u @ vt) + cloud.mean(1, keepdims=True)

    def jitter(x):
        return np.median(np.linalg.norm(np.diff(x, n=2, axis=0), axis=2).mean(1))

    after = project(result)
    # Where the image is already stable, retain the measured projection.
    # Orbit still benefits from a unique world pose on the verified support.
    if jitter(after) >= 0.9 * jitter(xy) or np.median(np.linalg.norm(xy - after, axis=2)) > 6:
        result = raw
    world = result @ np.asarray(w["rotacao_camera"][lo:hi]).transpose(0, 2, 1) + np.asarray(w["origem_camera"][lo:hi])[:, None]
    fixed = world[np.argmin(np.linalg.norm(world - np.median(world, axis=0), axis=(1, 2)))]
    return dict(
        inicio=int(lo),
        fim=int(hi),
        vertices=fixed.tolist(),
        faces=faces,
        vista_estimada={str(i): np.round(x, 8).tolist() for i, x in enumerate(world, lo)},
        origem="apoio_estatico_confirmado",
    )


def hand_overlap(areas, obj, n):
    """A held screen can share camera motion. Require independent support evidence."""
    overlap = np.zeros(n, bool)
    boxes = {int(b[0]): np.asarray(b[1:5], float) for b in obj.get("caixas", []) if len(b) >= 5}
    for hand in areas.values():
        if hand.get("tipo") != "mao":
            continue
        for j, (state, points) in enumerate(zip(hand.get("estado", []), hand.get("pontos2d", []))):
            i = j + (hand.get("inicio") or 0)
            if i not in boxes or not 0 <= i < n or state in ("ausente", "incerta", "perdida") or not points:
                continue
            box = boxes[i]
            span = box[2:] - box[:2]
            if np.min(span) <= 0:
                continue
            q = np.asarray(points, float)
            if q.ndim != 2 or len(q) < 8 or q.shape[1] != 2:
                continue
            normalized = (q - box[:2]) / span
            if ((normalized >= -0.06) & (normalized <= 1.06)).all(1).mean() >= 0.35:
                overlap[i] = True
    return overlap


def refine_support(data, video, log=lambda *_: None):
    w = data["mundo"]
    n = data["quadros"]
    runs = []
    for a in data["areas"].values():
        g = a.get("geometria") or {}
        if (
            a.get("nome") not in ("laptop", "cell phone", "phone", "smartphone", "tablet", "monitor", "screen", "tv")
            or a.get("inicio")
            or g.get("na_mao")
            or g.get("fixos")
            or any(row.get("forcado") or "movel_desde" in row for row in a.get("fixo", []))
            or any(row.get("origem") == "apoio_estatico_confirmado" for row in a.get("ancoras_locais", []))
            or any(len(g.get(k, [])) != n for k in ("R", "t", "frente_2d"))
            or len(a.get("estado", [])) != n
        ):
            continue
        live = np.array([bool(p) and s not in ("ausente", "perdida", "incerta") for s, p in zip(a["estado"], g["frente_2d"])])
        live[g.get("sem_suporte", [])] = False
        # A hand on a keyboard or touching a monitor is not evidence of a grip.
        handheld = a["nome"] in ("cell phone", "phone", "smartphone", "tablet")
        overlap = hand_overlap(data["areas"], a, n) if handheld else np.zeros(n, bool)
        for lo, hi in np.flatnonzero(np.diff(np.r_[False, live, False])).reshape(-1, 2):
            # Do not lock the remainder of a moving run when the hand disappears.
            if hi - lo >= 8 and np.max(np.convolve(overlap[lo:hi].astype(int), np.ones(8), mode="valid")) >= 6:
                # Earlier automatic estimates can already have locked the phone.
                # Only withdraw fully contained estimates with sustained hand evidence.
                if overlap[lo:hi].mean() > 0.4 and any(r.get("estado") == "movel" for r in a.get("fixo", [])):
                    a["ancoras_locais"] = [
                        r
                        for r in a.get("ancoras_locais", [])
                        if not (r.get("estimada") is True and not r.get("forcado") and not r.get("origem") and lo <= r["inicio"] < r["fim"] <= hi)
                    ]
                continue
            if hi - lo >= 16 and len(set(w["tomada"][lo:hi])) == 1:
                runs.append((a, lo, hi, [], [], []))
    if not runs:
        return
    scale = min(1.0, 640 / max(data["tamanho"]))
    size = np.rint(np.array(data["tamanho"]) * scale).astype(int)
    cap = cv.VideoCapture(str(video))
    try:
        start = min(x[1] for x in runs)
        prev = None  # The first sample seeds every overlapping interval.
        if not seek(cap, data["primeiro_quadro"] + start, video):
            return
        for i in range(start, max(x[2] for x in runs)):
            ok, image = cap.read()
            if not ok or list(image.shape[1::-1]) != list(data["tamanho"]):
                return
            gray = cv.cvtColor(cv.resize(image, tuple(size), interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY)
            for a, lo, hi, steps, errors, drift in runs:
                if not lo < i < hi:
                    continue
                mask = np.zeros_like(gray)
                for poly in a["geometria"]["frente_2d"][i - 1]:
                    if len(poly) >= 3:
                        cv.fillPoly(mask, [np.rint(np.asarray(poly) * size).astype("int32")], 255)
                ring = cv.dilate(mask, np.ones((81, 81), np.uint8)) - cv.dilate(mask, np.ones((13, 13), np.uint8))
                obj = flow(prev, gray, mask)
                bg = flow(prev, gray, ring)
                steps.append(obj if obj is not None else np.eye(3))
                error = np.nan
                delta = [np.nan, np.nan]
                if obj is not None and bg is not None:
                    x, y, b, h = cv.boundingRect(mask)
                    pts = np.array([[x, y, 1], [x + b, y + h, 1], [x + b, y, 1], [x, y + h, 1]])
                    delta = (pts @ (obj - bg).T).mean(0)[:2]
                    error = np.median(np.linalg.norm(pts @ (obj - bg).T, axis=1))
                errors.append(error)
                drift.append(delta)
            prev = gray
    finally:
        cap.release()
    for a, lo, hi, steps, errors, drift in runs:
        log(a["nome"], lo, hi, np.isfinite(errors).sum(), np.nanpercentile(errors, [50, 90]) if np.isfinite(errors).any() else None)
        for left, right in verified_runs(errors, drift):
            start, end = lo + left, lo + right
            store(a, start, end, steps[left : right - 1], w, scale)


def verified_runs(errors, drift):
    if supported(errors, drift):
        return [(0, len(errors) + 1)]
    # Never lock through a moving interval. Validate each neighbouring run again.
    valid = np.ones(len(errors) + 1, bool)
    for i in range(0, len(errors) - 11, 6):
        if not supported(errors[i : i + 12], drift[i : i + 12]):
            valid[i : i + 13] = False
    return [(int(a), int(b)) for a, b in np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2) if b - a >= 16 and supported(errors[a : b - 1], drift[a : b - 1])]


def store(a, lo, hi, steps, w, scale):
    row = stabilize(a, lo, hi, steps, w, scale)
    if row:
        existing = a.get("ancoras_locais", [])
        # Preserve original local anchors outside the accepted interval.
        keep = []
        for other in existing:
            if other["fim"] <= lo or other["inicio"] >= hi:
                keep.append(other)
            else:
                if other["inicio"] < lo:
                    keep.append(dict(other, fim=int(lo)))
                if other["fim"] > hi:
                    keep.append(dict(other, inicio=int(hi)))
        a["ancoras_locais"] = sorted(keep + [row], key=lambda r: r["inicio"])

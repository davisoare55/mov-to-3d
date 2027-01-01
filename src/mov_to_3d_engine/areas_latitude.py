"""Recover the inclination of axial surfaces from visible circular texture.

A silhouette of a near-symmetric body can explain both signs of tilt. A stripe
traverses several longitudes at constant latitude. Test those independently,
checking the contour again and leaving untextured or unsupported spans alone.
"""

import numpy as np
import cv2 as cv
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation, Slerp

import areas_outline3d as outline
from areas_clip import seek
from areas_layers import bitmap, packed

TILTS = np.radians(np.arange(-69.0, 70.0, 3.0))
TURN = Rotation.from_euler("x", TILTS[:, None]).as_matrix()
LONGITUDE = np.linspace(-1.22, 1.22, 39)
SN, CS = np.sin(LONGITUDE), np.cos(LONGITUDE)


def rings(vertices):
    # Use the measured profile only. Its poles can consist of a single vertex.
    v = vertices[np.r_[True, np.abs(np.diff(vertices[:, 1])) > 1.0e-6]]
    rho, y = np.hypot(v[:, 0], v[:, 2]), v[:, 1]
    lengths = np.r_[0, np.hypot(np.diff(y), np.diff(rho)).cumsum()]
    if len(v) < 2 or not np.all(np.diff(y) > 0.0) or not np.all(np.diff(lengths) > 0.0):
        return None
    samples = np.linspace(0.035, 0.965, 65) * lengths[-1]
    ys, rs = [np.interp(samples, lengths, p)[:, None] for p in (y, rho)]
    points = np.stack((rs * SN, ys + np.zeros_like(SN), -rs * CS), axis=2)
    dy, dr = [np.gradient(p, axis=0) for p in (ys, rs)]
    norm = np.hypot(dy, dr)
    normals = np.stack((dy / norm * SN, -dr / norm + np.zeros_like(SN), -dy / norm * CS), axis=2)
    return points, normals


def orientation(r, t):
    u = t / np.linalg.norm(t)
    y = r[:, 1] - u * (u @ r[:, 1])
    if np.linalg.norm(y) < 0.24:
        return None
    y /= np.linalg.norm(y)
    return np.column_stack((np.cross(y, u), y, u)), np.arcsin(np.clip(u @ r[:, 1], -1, 1))


def evidence(img, mask, profile, poses, offsets, f, c):
    p, normals = profile
    xyz = p.reshape(-1, 3) @ poses.transpose(0, 2, 1) + offsets[:, None, :]
    if not np.isfinite(xyz).all() or xyz[:, :, 2].min() <= 0.0:
        return None
    eyes = np.einsum("ni,nij->nj", offsets, poses)
    facing = np.einsum("ni,abi->nab", eyes, normals) + np.sum(normals * p, axis=2)
    uv = (xyz[:, :, :2] * f / xyz[:, :, 2:] + c).astype("f").reshape(-1, len(SN), 2)
    valid = facing < -0.22 * np.linalg.norm(eyes, axis=1)[:, None, None]
    valid &= cv.remap(mask, uv, None, cv.INTER_NEAREST).reshape(valid.shape) > 0
    x = cv.remap(img, uv, None, cv.INTER_LINEAR).reshape(valid.shape)
    x = np.clip(x / 16.0, -2.8, 2.8)
    # Hold out whole columns of longitude for a separate check. Empty samples
    # at the image border or at an occluder never contribute to the signal.
    out = []
    column = np.arange(len(SN)) % 3
    for selection in (column != 1, column == 1):
        m = valid[:, :, selection]
        y = x[:, :, selection] * m
        count = m.sum(2)
        coherent = y.sum(2) ** 2 / np.maximum(count, 1)
        coherent[count < 0.46 * selection.sum()] = 0.0
        energy = np.sum(y * y, axis=(1, 2))
        # A single edge, pole or glint is not evidence for several bands.
        score = coherent.sum(1) / np.maximum(energy, 1.0)
        score[energy < selection.sum() * 2.0] = 0.0
        out.append(score)
    return out


def observe(image, mask, v, profile, r, t, f, c):
    ob = outline.describe(mask)
    basis = orientation(r, t)
    if not ob or not ob.full or ob.radius < 14 or not basis or np.min(v @ r[2] + t[2]) <= 1.0e-5:
        return None
    base, previous = basis
    poses = base @ TURN
    # Recenter each hypothesis at the observed support centroid, ignoring
    # absolute world scale. Odd support directions are withheld here.
    local = v @ poses.transpose(0, 2, 1)
    ray = (ob.origin - c) / f
    support = ((local[:, :, :2] - local[:, :, 2:] * ray) @ outline.FIT.T).max(axis=1)
    centre, radius, _ = outline.descriptor(support)
    depth = f * radius / ob.radius
    pos = np.column_stack((ray * depth[:, None] - centre, depth))
    x = local + pos[:, None, :]
    if x[:, :, 2].min() <= 1.0e-6:
        return None
    fit = ((x[:, :, :2] * f / x[:, :, 2:] + c) @ outline.FIT.T).max(axis=1)
    loss = np.mean(abs(fit - ob.support[::2]), axis=1) / ob.radius
    x0, y0, w, h = cv.boundingRect(mask)
    pad = 9
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    roi = np.s_[y0 : y0 + h + 2 * pad, x0 : x0 + w + 2 * pad]
    inner = cv.erode(mask[roi], np.ones((5, 5), np.uint8))
    gray = image[roi].astype("f")
    # Normalize inside the mask before taking the high pass. Otherwise the
    # background itself can simulate a band on completely plain material.
    matte = (mask[roi] != 0).astype("f")
    average = cv.GaussianBlur(gray * matte, (0, 0), 2.5)
    signal = gray - average / np.maximum(cv.GaussianBlur(matte, (0, 0), 2.5), 1.0e-5)
    active = (np.abs(signal) > 7.0) & (inner != 0)
    if np.count_nonzero(active) < max(44, 0.055 * cv.countNonZero(inner)):
        return None
    scores = evidence(signal, inner, profile, poses, pos, f, c - [x0, y0])
    if scores is None:
        return None
    return (scores[0], scores[1], loss, previous, ob)


def solve_path(score):
    # Disconnected runs get independent initial conditions.
    cost = -score.copy()
    penalty = 14.0 * np.square(TILTS[:, None] - TILTS[None, :])
    parent = np.zeros_like(cost, dtype=int)
    for i in range(1, len(score)):
        acc = cost[i - 1, :, None] + penalty
        cost[i] += acc.min(0)
        parent[i] = acc.argmin(0)
    idx = [cost[-1].argmin()]
    for i in range(len(cost) - 1, 0, -1):
        idx.append(parent[i, idx[-1]])
    return np.array(idx[::-1])


def choose(rows):
    train, hold, shape, old = [np.asarray(r) for r in zip(*(q[:4] for q in rows))]
    actual = np.arange(len(rows))
    score = train - 4.0 * (shape - shape.min(1, keepdims=True))
    prior = np.abs(TILTS[None, :] - old[:, None]).argmin(1)
    best = solve_path(score)
    angles = savgol_filter(TILTS[best], min((len(rows) - 1) // 2, 5) * 2 + 1, 2)
    candidate = np.abs(TILTS[None, :] - angles[:, None]).argmin(1)
    confidence = hold[actual, candidate]
    improvement = confidence - hold[actual, prior]
    if (
        np.median(train[actual, candidate]) < 0.23
        or np.median(confidence) < 0.23
        or np.mean(improvement) < 0.035
        or np.mean(improvement < -0.05) > 0.16
        or np.max(np.abs(np.diff(angles))) > 0.16
        or np.mean(shape[actual, candidate] - shape[actual, prior]) > 0.017
    ):
        return None
    return angles, dict(ganho_independente=round(float(np.mean(improvement)), 5), contraste=round(float(np.median(confidence)), 5))


def replace_run(run, rows, v, faces, rot, pos, masks, f, c, kind):
    plan = choose(rows)
    if plan is None:
        return None
    angles, meta = plan
    trial = []
    scores = []
    for i, theta, row in zip(run, angles, rows):
        base, _ = orientation(rot[i], pos[i])
        r = base @ Rotation.from_rotvec([theta, 0.0, 0.0]).as_matrix()
        r = outline.closest(r, trial[-1][0] if trial else rot[i], kind)
        ob = row[-1]
        # Keep depth. Only permit the small offset of the silhouette that
        # follows from tilting an asymmetric, finite object.
        bias = outline.initial(ob, v, r, f[i], c)
        t = pos[i].copy()
        t[:2] = 0.7 * bias[:2] * t[2] / bias[2] + 0.3 * t[:2]
        if not np.isfinite(t).all() or np.min(v @ r[2] + t[2]) <= 0:
            return None
        trial.append((r, t))
        mask = masks(i)
        before, after = [outline.bounds_iou(outline.proxy.project(v, a, b, f[i], c), faces, mask)[0] for a, b in ((rot[i], pos[i]), (r, t))]
        scores.append((before, after))
    old, new = np.asarray(scores).T
    # Prefer concordant texture on an ambiguous symmetric silhouette only
    # if the projected guide itself still covers almost the entire instance.
    limit = 0.025 if meta["ganho_independente"] > 0.12 and np.median(new) >= 0.94 else 0.018
    if min(new - old) < -0.075 or np.mean(new - old) < -limit or np.median(new) < 0.858 or np.percentile(new, 10) < np.percentile(old, 10) - 0.035:
        return None
    meta.update(inicio=int(run[0]), fim=int(run[-1]), iou=round(float(np.median(new)), 5))
    return trial, meta


def blend_gaps(original, corrected, support, measured):
    """Move the existing interpolation with its endpoints, never create a new fit."""
    extra = np.flatnonzero(support & ~measured)
    if not len(extra):
        return
    for seq in np.split(extra, np.flatnonzero(np.diff(extra) != 1) + 1):
        edges = [j for j in (seq[0] - 1, seq[-1] + 1) if 0 <= j < len(support) and measured[j]]
        if not edges:
            continue
        if len(edges) == 2:
            corrected[seq] = Slerp(edges, Rotation.from_matrix(corrected[edges]))(seq).as_matrix()
        else:
            i = edges[0]
            corrected[seq] = (corrected[i] @ original[i].T) @ original[seq]


def refine(a, d, cache, video):
    g = a.get("geometria") or {}
    kind = a.get("nome")
    n = int(d["quadros"])
    opt = d.get("opcoes") or {}
    if (
        not opt.get("automatico")
        or not opt.get("apoios", True)
        or opt.get("recuperacao") == "off"
        or not opt.get("solidos", True)
        or a.get("movimento") != "rigido"
        or a.get("tipo") != "objeto"
        or any(k in g for k in ("apoio_mao", "fixos", "apoio", "giro_por_textura", "giro_superficie"))
        or len(set(d["mundo"]["tomada"])) != 1
        or len(d["mundo"]["tomada"]) != n
    ):
        return
    if (
        kind not in ("egg", "cylinder")
        or a.get("manual")
        or a.get("travada")
        or d.get("cortes")
        or not 9 <= n <= 600
        or not video
        or not g.get("encaixe_contorno")
        or g.get("giro_axial") != "indeterminado"
        or g.get("inclinacao_por_textura")
    ):
        return
    v, rot, pos = (np.array(g[k], float) for k in ("vertices", "R", "t"))
    if v.ndim != 2 or not 6 <= len(v) <= 512 or v.shape[1] != 3 or rot.shape != (n, 3, 3) or pos.shape != (n, 3) or not all(np.isfinite(x).all() for x in (v, rot, pos)):
        return
    profile = rings(v)
    ms = packed(a, cache, n)
    if profile is None or ms is None:
        return
    bits, w, h = ms
    world = d["mundo"]
    focal = np.asarray(world["focal_px"], float) * w / d["tamanho"][0]
    centre = np.asarray(world["centro_px"], float) * [w, h] / d["tamanho"]
    if (
        focal.shape != (n,)
        or centre.shape != (2,)
        or not np.isfinite(focal).all()
        or not np.isfinite(centre).all()
        or focal.min() < 1.0
        or np.max(abs(rot)) > 1.001
        or np.max(abs(rot @ rot.transpose(0, 2, 1) - np.eye(3))) > 0.003
        or np.min(np.linalg.det(rot)) < 0.997
        or not g.get("faces")
        or len(g["faces"]) > 2048
    ):
        return
    if any(not isinstance(i, (int, np.integer)) or not 0 <= i < n for i in (*g["sem_suporte"], *g["quadros_interpolados"])):
        return
    support = pos[:, 2] > 0
    support[g["sem_suporte"]] = False
    valid = support.copy()
    valid[g["quadros_interpolados"]] = False
    if np.any(valid & ~np.isin(a["estado"], (*outline.MEASURED, "estimada"))):
        return
    if valid.sum() < 9 or w * h * n > 1000000000:
        return

    def mask(i):
        return bitmap(bits[i], w, h)

    stream = cv.VideoCapture(str(video))
    frames = {}
    try:
        if not seek(stream, d.get("primeiro_quadro", 0), video):
            return
        for i in range(n):
            ok, image = stream.read()
            if not ok:
                return
            if not valid[i]:
                continue
            gray = cv.cvtColor(cv.resize(image, (w, h), interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY)
            row = observe(gray, mask(i), v, profile, rot[i], pos[i], focal[i], centre)
            if row is not None:
                frames[i] = row
    finally:
        stream.release()
    if len(frames) < 9:
        return
    ids = np.array(sorted(frames))
    original = rot.copy()
    audit = []
    for run in np.split(ids, np.flatnonzero(np.diff(ids) != 1) + 1):
        if len(run) < 9:
            continue
        decision = replace_run(run, [frames[i] for i in run], v, g["faces"], rot, pos, mask, focal, centre, kind)
        if decision is None:
            continue
        trial, meta = decision
        angles, offsets = (np.asarray(z) for z in zip(*trial))
        new_rot = rot.copy()
        new_rot[run] = angles
        blend_gaps(original, new_rot, support, valid)
        pairs = np.arange(max(0, run[0] - 6), min(n - 1, run[-1] + 6))
        pairs = pairs[support[pairs] & support[pairs + 1]]
        step = Rotation.from_matrix(new_rot[pairs + 1] @ new_rot[pairs].transpose(0, 2, 1)).magnitude()
        old = Rotation.from_matrix(original[pairs + 1] @ original[pairs].transpose(0, 2, 1)).magnitude()
        if step.max(initial=0.0) > min(0.265, old.max(initial=0.10) + 0.052):
            continue
        rot, pos[run] = new_rot, offsets
        audit.append(meta)
    if audit:
        g.update(R=rot.tolist(), t=pos.tolist(), inclinacao_por_textura=audit)

"""Relative sphere rotation for cameras with variable focal length.

Normalize the visible disc in the tangent space of its own view ray. Match
material in this space with the measured translation removed. The sphere's
absolute orientation, scene scale and all occluded samples stay untouched.
"""

import cv2 as cv
from areas_place import physical_rigid_pose
from areas_clip import seek
from areas_layers import packed, bitmap
import numpy as np
from scipy.spatial.transform import Rotation
from areas_outline3d import ray_basis

RAD = 42
grid = np.mgrid[-RAD : RAD + 1, -RAD : RAD + 1][::-1].transpose(1, 2, 0) / RAD
axis = np.sqrt(np.maximum(0, 1 - (grid**2).sum(2)))
BALL = np.dstack([grid, -axis])
OFFSETS = np.mgrid[-3:4, -3:4, -3:4].reshape(3, -1).T * np.array([0.097, 0.097, 0.115])
SEARCH = Rotation.from_rotvec(OFFSETS[np.linalg.norm(OFFSETS, axis=1) < 0.41]).as_matrix()


def disc(im, mask, pos, r, f, c):
    if pos[2] < r or f * r / pos[2] < 13:
        return
    B = ray_basis(c + pos[:2] * f / pos[2], f, c)
    v = (BALL @ B.T) * r + pos
    uv = (v[:, :, :2] * f / v[:, :, 2:] + c).astype("f")
    m = (cv.remap(mask, uv, None, cv.INTER_NEAREST) > 0) & (axis > 0.30)
    m = cv.erode(m.astype("uint8"), np.ones((5, 5), np.uint8)) > 0
    if m.sum() < 900:
        return
    col = cv.remap(im, uv, None, cv.INTER_LINEAR).astype("f")
    # Spatially normalized intensity and contrast for white and colored material.
    value = col.mean(2) - 0.45 * np.ptp(col, axis=2)
    # Normalize the filter at the object boundary, so a sharp silhouette
    # or an occluding hand cannot become a surface marking.
    inside = (cv.remap(mask, uv, None, cv.INTER_NEAREST) > 0).astype("f")
    avg = cv.GaussianBlur(value * inside, (0, 0), 5.0) / np.maximum(cv.GaussianBlur(inside, (0, 0), 5.0), 1.0e-6)
    high = value - avg
    power = float(np.std(high[m]))
    if power < 4:
        return
    extent = grid[m & (np.abs(high) > max(7.0, power * 0.8))]
    if len(extent) < 90 or np.linalg.eigvalsh(np.cov(extent.T))[0] < 0.025:
        return
    norm = np.clip(high / max(8.0, power), -3.0, 3.0).astype("f")
    soft = cv.GaussianBlur(norm, (0, 0), 1.1)
    detail = cv.GaussianBlur(norm, (0, 0), 0.48)

    def field(x):
        return np.dstack([x, *[cv.Sobel(x, cv.CV_32F, *p, scale=0.125) for p in ((1, 0), (0, 1))], m.astype("f")])

    return B, m, field(soft), field(detail)


def objective(y, ref, idx):
    valid = (y[:, :, 3] > 0.8) & idx
    e = np.minimum(abs(y[:, :, 0] - ref), 1.8)
    return np.where(valid, e, 0).sum(1) / np.maximum(1, valid.sum(1)) + 0.38 * (1.0 - valid.mean(1))


def remap(field, points):
    return cv.remap(field, ((points[:, :, :2] + 1) * RAD).astype("f"), None, cv.INTER_LINEAR)


def solve(one, two, r0, r1, seed=None):
    B0, m0, first, detail = one
    B1, _, second, dest = two
    baseline = B1.T @ r1 @ r0.T @ B0
    # The coarse search and all gradient steps use even pixels only.
    # Choose on this same lattice and verify on the untouched odd pixels.
    y, x = np.where(m0)
    selection = (x % 4 == 1) & (y % 4 == 1)
    if selection.sum() < 68:
        return
    take = BALL[y[selection], x[selection]]
    ref = first[y[selection], x[selection], 0]
    rot = [baseline]
    if seed is not None:
        rot.append(B1.T @ r1 @ seed @ r0.T @ B0)
    tries = np.concatenate([rot, SEARCH])
    q = take @ tries.transpose(0, 2, 1)
    score = objective(remap(second, q), ref, q[:, :, 2] < -0.26)
    slots = np.argsort(score)
    initial = [tries[slots[0]]]
    if seed is not None:
        initial.append(rot[1])
    for j in slots[1:]:
        if len(initial) >= 3:
            break
        if min(np.linalg.norm(tries[j] - a) for a in initial) > 0.09:
            initial.append(tries[j])
    use = (x + y) % 2 == 0
    if use.sum() < 100:
        return
    indices = np.flatnonzero(use)
    use = indices[:: max(1, len(indices) // 1250)]
    pts = BALL[y[use], x[use]]
    candidates = np.stack(initial)
    for i in range(10):
        values, frame = (first, second) if i < 5 else (detail, dest)
        ref = values[y[use], x[use], 0]
        q = pts @ candidates.transpose(0, 2, 1)
        field = remap(frame, q)
        err = ref - field[:, :, 0]
        J = np.cross(q, np.dstack([field[:, :, 1:3] * RAD, np.zeros_like(err)]))
        weights = ((q[:, :, 2] < -0.25) & (field[:, :, 3] > 0.92)) / (1.0 + (err / 0.65) ** 2)
        A = J.transpose(0, 2, 1) * weights[:, None, :]
        try:
            step = np.linalg.solve(A @ J + np.eye(3) * 0.75, A @ err[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            return
        step /= np.maximum(1.0, np.linalg.norm(step, axis=1)[:, None] / 0.08)
        candidates = Rotation.from_rotvec(step).as_matrix() @ candidates
    candidates = np.concatenate([[baseline], candidates])
    out = []
    for select in ((x + y) % 2 == 0, (x + y) % 2 == 1):
        idx = np.flatnonzero(select)
        idx = idx[:: max(1, len(idx) // 1200)]
        pts = BALL[y[idx], x[idx]]
        q = pts @ candidates.transpose(0, 2, 1)
        trial = remap(dest, q)
        keep = (q[:, :, 2] < -0.26) & (trial[:, :, 3] > 0.92)
        metric = objective(trial, detail[y[idx], x[idx], 0], keep)
        out.append(metric)
    loss = np.stack(out)
    pick = np.argmin(loss[0])
    if pick == 0 or (loss[:, pick] > 0.94 * loss[:, 0]).any() or loss[1, pick] > 0.64 or not np.isfinite(loss).all() or loss[1, 0] - loss[1, pick] < 0.035:
        return
    # A narrow specular streak or a single repeating boundary cannot decide
    # all three axes of rotation.
    fit = trial[pick]
    where = keep[pick]
    if where.mean() < 0.57 or where.sum() < 120:
        return
    j = np.cross(q[pick, where], np.c_[fit[where, 1:3], np.zeros(where.sum())])
    info = np.linalg.eigvalsh(j.T @ j)
    if info[0] < max(0.08, 0.014 * info[2]):
        return
    delta = r1.T @ B1 @ candidates[pick] @ B0.T @ r0
    degrees = Rotation.from_matrix(delta).magnitude()
    if degrees > 0.43:
        return
    return delta, (float(loss[1, 0]), float(loss[1, pick]), len(idx))


def supported_runs(matches, shots):
    ids = np.flatnonzero([row is not None for row in matches])
    if len(ids) < 4:
        return
    for part in np.split(ids, np.flatnonzero((np.diff(ids) > 1) | (np.diff(shots[ids]) != 0)) + 1):
        if len(part) < 4:
            continue
        v = Rotation.from_matrix([matches[i][0] for i in part]).as_rotvec()
        deviation = np.linalg.norm(v[1:] - v[:-1], axis=1)
        # An abrupt change needs its own corroboration on both sides.
        for row in np.split(part, np.flatnonzero(deviation > 0.18) + 1):
            if len(row) >= 4:
                yield row


def refine(a, d, cache, video):
    """Use only the original apparent centres. A local guide correction can
    change at a segment boundary and is not a movement of the painted surface.
    """
    g = a.get("geometria") or {}
    opt = d.get("opcoes") or {}
    n = int(d["quadros"])
    if (
        g.get("metodo") != "esfera_cone_tangente"
        or not opt.get("automatico")
        or opt.get("recuperacao") == "off"
        or not opt.get("solidos", True)
        or a.get("travada")
        or a.get("manual")
        or a.get("inicio")
        or a.get("contato")
        or a.get("movimento") != "rigido"
        or a.get("tipo") != "objeto"
        or not video
        or not 6 <= n <= 600
        or len(a.get("estado", ())) != n
        or any(k in g for k in ("giro_superficie", "na_mao", "fixos", "apoio_mao", "apoio", "continuidade"))
        or any(q.get("estado") == "fixo" or q.get("forcado") for q in a.get("fixo", ()))
    ):
        return
    info = packed(a, cache, n)
    if info is None:
        return
    bits, w, h = info
    if w * h * n > 1000000000:
        return
    film = np.array(d["tamanho"], float)
    world = d["mundo"]
    f = np.asarray(world["focal_px"], float)
    shots = np.asarray(world["tomada"], int)
    zoom = f / float(d["focal_px"])
    pp = np.asarray(world["centro_px"]) * [w, h] / film
    radius = float(g["raio"])
    if (
        film.shape != (2,)
        or not np.all(film > 0)
        or abs(w / film[0] - h / film[1]) > 2.0 / min(film)
        or shots.shape != (n,)
        or zoom.shape != (n,)
        or pp.shape != (2,)
        or not np.isfinite(pp).all()
        or not np.all((zoom > 0.05) & (zoom < 20))
        or not 1.0e-6 < radius < 1.0e6
        or f.min() < 1.0
    ):
        return
    measured = np.isin(a["estado"], ["medida", "detectada"])
    for i in g.get("quadros_interpolados", ()):
        if 0 <= i < n:
            measured[i] = False
    native = np.array(g.get("R", a["R"]), float)
    if np.shape(a["t"]) != (n, 3) or np.shape(a["R"]) != (n, 3, 3) or native.shape != (n, 3, 3) or not np.isfinite(native).all() or np.max(abs(native)) > 20:
        return
    # Reject a non-orthogonal pose that cannot be explained by optical zoom.
    R, p = map(np.asarray, physical_rigid_pose(dict(R=native, t=a["t"]), zoom))
    if not np.isfinite(p).all() or not np.isfinite(R).all() or np.max(abs(R @ R.transpose(0, 2, 1) - np.eye(3))) > 0.003 or np.min(np.linalg.det(R)) < 0.997:
        return
    f = f * w / film[0]
    steps = [None] * n
    prev = seed = None
    stream = cv.VideoCapture(str(video))
    try:
        if not seek(stream, d.get("primeiro_quadro", 0), video):
            return
        for i in range(n):
            ok, im = stream.read()
            if not ok:
                return
            obs = None
            if measured[i]:
                obs = disc(cv.resize(im, (w, h), interpolation=cv.INTER_AREA), bitmap(bits[i], w, h), p[i], radius, f[i], pp)
            if prev is not None and obs is not None and shots[i] == shots[i - 1] and i not in (d.get("cortes") or ()):
                steps[i] = solve(prev, obs, R[i - 1], R[i], seed)
            seed = steps[i][0] if steps[i] is not None else None
            prev = obs
    finally:
        stream.release()
    rows = list(supported_runs(steps, shots))
    if not rows:
        return
    out = native.copy()
    inc = np.zeros((n, 3))
    scores = [None] * n
    spans = []
    # Keep display continuity over a brief lack of texture but reset the
    # material reference on every loss of identity and shot boundary.
    valid = {int(i) for run in rows for i in run}
    phase = np.eye(3)
    for i in range(n):
        if not i or shots[i] != shots[i - 1] or i in (d.get("cortes") or ()) or not measured[i]:
            phase = np.eye(3)
            continue
        if i in valid:
            change, scores[i] = steps[i]
            phase = change @ phase
            inc[i] = Rotation.from_matrix(change).as_rotvec()
        out[i] = native[i] @ phase
    for run in rows:
        spans.append(dict(inicio=int(run[0] - 1), fim=int(run[-1]), origem="disco_perspectivo"))
    if not np.isfinite(out).all():
        return
    g.update(R=out.tolist(), base_sem_giro=native.tolist(), giro_superficie=scores, incrementos_rad=inc.tolist(), giros_verificados=spans, referencia_axial="relativa_por_trecho")

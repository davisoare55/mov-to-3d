"""Fit a rigid guide from image lines. No object labels or neighbouring tracks required."""

from pathlib import Path
from itertools import product
import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.sparse import lil_matrix
from areas_clip import seek
from areas_perspective import segments

BOX = np.array(list(product((-0.5, 0.5), repeat=3)))
FACES = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
THETA = np.arange(24) * np.pi / 12
U = np.array([np.cos(THETA), np.sin(THETA)])


def candidate(a):
    g = a.get("geometria") or {}
    return (
        a.get("tipo") == "objeto"
        and a.get("movimento") == "rigido"
        and a.get("recorte")
        and g.get("metodo") in ("envoltoria_3d_do_recorte", "caixa_estimada")
        and not any(g.get(k) for k in ("R", "fixos", "continuidade", "apoio_mao"))
        and not a.get("inicio")
        and not any(x.get("estado") == "fixo" for x in a.get("fixo", []))
        and not a.get("forma_rigida") in ("cilindro", "esfera", "haste", "contorno")
    )


def measure(gray, mask, lsd):
    x, y, w, h = cv.boundingRect(mask)
    if min(w, h) < 22 or min(x, y, gray.shape[1] - x - w, gray.shape[0] - y - h) < 2:
        return
    hull = max(cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0], key=cv.contourArea)
    lines = segments(gray, mask, lsd)
    if lines is None or len(lines) < 2:
        return
    lengths = np.linalg.norm(lines[:, 0] - lines[:, 1], axis=1)
    seg = np.zeros((16, 2, 2))
    order = np.argsort(-lengths)[:16]
    seg[: len(order)] = lines[order]
    return (hull.reshape(-1, 2) @ U).max(0), seg, np.array([x + w / 2, y + h / 2]), hull


def project(v, r, t, f, pp):
    q = v @ r.transpose(0, 2, 1) + t[:, None, :]
    return q[:, :, :2] * f[:, None, None] / np.maximum(q[:, :, 2:], 1e-7) + pp


def overlap(poly, contour):
    x, y, w, h = cv.boundingRect(contour)
    m = np.zeros((h, w), np.uint8)
    b = m.copy()
    cv.drawContours(m, [contour], -1, 1, -1, offset=(-x, -y))
    hull = cv.convexHull(np.rint(poly).astype("int32"))
    cv.fillConvexPoly(b, hull - np.array([x, y], np.int32), 1)
    inter = (m & b).sum()
    return inter / max(1, m.sum() + max(b.sum(), cv.contourArea(hull)) - inter)


def solve(rows, f, pp, depth, upright=False):
    order = "ZXY" if upright else "zyx"
    pitches = [0, 15, 30, 45, 60] if upright else [5, 20, 35, 50, 65]
    n = len(rows)
    support, seg, uv = [np.stack(q) for q in list(zip(*rows))[:3]]
    mid = seg.mean(2)
    delta = seg[:, :, 1] - seg[:, :, 0]
    wt = np.maximum(np.linalg.norm(delta, axis=2) - 8, 0)
    ang = np.arctan2(delta[:, :, 1], delta[:, :, 0])
    rays = (mid - pp) / f[:, None, None]

    def angular(R):
        D = R[:, None, :2, :] - rays[..., None] * R[:, None, 2:3, :]
        return np.min(abs(np.sin(np.arctan2(D[:, :, 1], D[:, :, 0]) - ang[..., None])), 2)

    # Search the three projected axis families and the support widths simultaneously.
    grid = np.array(list(product(np.arange(-85, 90, 5), pitches, [0])))
    G = Rotation.from_euler(order, np.radians(grid[:, ::-1]), degrees=False).as_matrix()
    widths = support[:, :12] + support[:, 12:]
    costs = []
    shapes = []
    for i in range(n):
        A = G[:, :2] - ((uv[i] - pp) / f[i])[:, None] * G[:, 2:3]
        H = np.abs(U[:, :12].T @ A)
        size = np.linalg.pinv(H, rcond=0.05) @ widths[i]
        span = widths[i].max()
        D = G[:, None, :2, :] - rays[i, ..., None] * G[:, None, 2:3, :]
        err = np.min(abs(np.sin(np.arctan2(D[:, :, 1], D[:, :, 0]) - ang[i, :, None])), 2)
        fit = np.mean(abs((H @ size[..., None])[..., 0] - widths[i]), 1) / span
        ratios = size / span
        cost = (np.minimum(err, 0.25) @ wt[i]) / max(1, wt[i].sum()) + fit * 2
        cost += np.maximum(0.16 - ratios, 0).sum(1) + np.maximum(ratios - 1.2, 0).sum(1)
        cost += 0.24 * np.maximum(ratios[:, 2] - ratios[:, 0], 0)
        costs.append(cost)
        shapes.append(np.clip(size, 0.13 * span, 1.1 * span) * depth[i] / f[i])
    # Temporal assignment prevents 90-degree swaps of the long and short edges.
    transition = np.minimum(((grid[:, None, :] - grid[None, :, :]) ** 2).sum(2) * 0.00026, 1.0)
    idx = []
    score = costs[0]
    for item in costs[1:]:
        a = score[:, None] + transition
        idx.append(a.argmin(0))
        score = item + a.min(0)
    path = [score.argmin()]
    for prev in idx[::-1]:
        path.append(prev[path[-1]])
    path.reverse()
    seed = np.radians(grid[path])
    size = np.median(np.array(shapes)[np.arange(n), path], axis=0)
    z = np.median(depth)
    size /= z
    depth = depth / z
    x0 = np.r_[size, np.c_[uv, depth, seed].flatten()]

    def unpack(x):
        a = x[3:].reshape(n, 6)
        return BOX * x[:3], Rotation.from_euler(order, a[:, 3:][:, ::-1]).as_matrix(), np.c_[(a[:, :2] - pp) / f[:, None], np.ones(n)] * a[:, 2:3]

    def loss(x):
        v, R, T = unpack(x)
        a = x[3:].reshape(n, 6)
        e = (project(v, R, T, f, pp) @ U).max(1) - support
        return np.r_[
            np.c_[e, angular(R) * wt * 1.65, (a[:, 3:] - seed) * [13, 32 if upright else 16, 30], (a[:, 2] - depth) * 26].flatten(),
            (x[:3] - size) * 85,
            (a[n // 2, 2] - depth[n // 2]) * 300,
            (np.diff(a, 2, axis=0) * [0.7, 0.7, 180, 225, 260, 260]).flatten(),
        ]

    M = lil_matrix((len(loss(x0)), len(x0)))
    M[: n * 44, :3] = 1
    for i in range(n):
        M[i * 44 : (i + 1) * 44, 3 + i * 6 : 9 + i * 6] = 1
    M[n * 44 : n * 44 + 3, :3] = 1
    M[n * 44 + 3, 5 + 6 * (n // 2)] = 1
    for i in range(n - 2):
        M[n * 44 + 4 + i * 6 : n * 44 + 10 + i * 6, 3 + i * 6 : 21 + i * 6] = 1
    result = least_squares(loss, x0, jac_sparsity=M.tocsr(), loss="soft_l1", f_scale=4, x_scale="jac", max_nfev=24)
    V, R, T = unpack(result.x)
    if not np.all(np.isfinite(R)) or min(result.x[:3]) <= 0 or not np.isfinite(result.x).all() or np.min((V @ R.transpose(0, 2, 1) + T[:, None, :])[:, :, 2]) <= 0:
        return
    return V * z, R, T * z, float(np.average(angular(R), weights=wt))


def refine(data, cache, video):
    world = data.get("mundo") or {}
    n = data.get("quadros", 0)
    if n < 6 or not world or not video or not cache:
        return
    for a in data["areas"].values():
        try:
            if candidate(a):
                fit_one(a, data, cache, video)
            elif (a.get("geometria") or {}).get("metodo") == "cilindro" and a.get("movimento") == "rigido":
                cylinder_guide(a, data, cache, video)
                from areas_axial import refine_spin

                refine_spin(a, data, cache, video)
            elif a.get("forma_rigida") == "esfera" and a.get("geometria") and a.get("movimento") == "rigido":
                from areas_axial import refine_spin

                refine_spin(a, data, cache, video)
            from areas_reproject import refine as reproject
            reproject(a, data, cache)
            if a.get("forma_rigida") == "esfera" and not (a.get("geometria") or {}).get("giro_superficie"):
                from areas_ball_spin import refine as register_sphere
                register_sphere(a, data, cache, video)
            if (a.get("geometria") or {}).get("giro_axial") == "indeterminado":
                from areas_twist import refine as refine_twist
                refine_twist(a, data, cache, video)
        except (ValueError, KeyError, IndexError, TypeError, OSError, cv.error, np.linalg.LinAlgError, RuntimeError) as exc:
            data.setdefault("avisos", []).append("Arestas indisponíveis · " + type(exc).__name__)


def fit_one(a, data, cache, video):
    q = a["recorte"]
    w, h = q["lados"]
    n = data["quadros"]
    world = data["mundo"]
    if n * w * h > 2000000000 or len(a["t"]) != n or len(set(world["tomada"])) != 1:
        return
    path = Path(cache) / Path(q["arquivo"]).name
    if path.is_symlink() or not path.is_file() or not 0 < w * h <= 16777216:
        return
    with np.load(path, allow_pickle=False) as file:
        bits = file[q["parte"]]
    if bits.shape != (n, (w * h + 7) // 8):
        return
    scale = w / data["tamanho"][0]
    f = np.asarray(world["focal_px"]) * scale
    pp = np.asarray(world["centro_px"]) * scale
    depth = np.asarray(a["t"], float)[:, 2]
    if not np.isfinite(depth).all() or min(depth) <= 0 or min(f) <= 0:
        return
    cap = cv.VideoCapture(str(video))
    lsd = cv.createLineSegmentDetector()
    rows = []
    try:
        if not seek(cap, data.get("primeiro_quadro", 0), video):
            return
        for i in range(n):
            ok, img = cap.read()
            if not ok or abs(img.shape[1] / img.shape[0] - w / h) > 0.02:
                return
            mask = np.unpackbits(bits[i], count=w * h).reshape(h, w)
            rows.append(measure(cv.cvtColor(cv.resize(img, (w, h)), cv.COLOR_BGR2GRAY), mask, lsd) if a["estado"][i] not in ("ausente", "incerta") else None)
    finally:
        cap.release()
    ids = np.array([i for i, r in enumerate(rows) if r is not None], int)
    if len(ids) < max(6, 0.7 * n) or np.max(np.diff(ids)) > 4:
        return
    sample = [rows[i] for i in ids]
    result = solve(sample, f[ids], pp, depth[ids])
    if result is None:
        return
    V, R, T, angle = result
    g = a["geometria"]

    def quality(x):
        return np.array([overlap(p, r[3]) for p, r in zip(x, sample)])

    old = quality(project(np.array(g["vertices"]), np.asarray(a["R"])[ids], np.asarray(a["t"])[ids], f[ids], pp))
    new = quality(project(V, R, T, f[ids], pp))

    # Reconsider axis ambiguity when orientation jumps despite a smooth silhouette.
    def peak(rot):
        return np.max(Rotation.from_matrix(rot[1:] @ rot[:-1].transpose(0, 2, 1)).magnitude())

    if peak(R) > np.radians(4):
        alternate = solve(sample, f[ids], pp, depth[ids], upright=True)
        if alternate is not None:
            v2, r2, t2, angle2 = alternate
            score2 = quality(project(v2, r2, t2, f[ids], pp))
            if peak(r2) < peak(R) and score2.mean() > new.mean() and angle2 <= 0.125 and np.quantile(score2, 0.1) >= 0.62:
                V, R, T, angle, new = v2, r2, t2, angle2, score2
    a["teste_arestas"] = dict(antes=float(old.mean()), depois=float(new.mean()), seno=angle, amostras=len(ids))
    if (
        not np.isfinite(angle)
        or angle > 0.125
        or new.mean() < max(0.72, old.mean() - 0.005)
        or np.quantile(new, 0.1) < 0.62
        or np.max(Rotation.from_matrix(R[1:] @ R[:-1].transpose(0, 2, 1)).magnitude()) > 0.38
    ):
        return
    from scipy.spatial.transform import Slerp

    frames = np.arange(n)
    times = np.clip(frames, ids[0], ids[-1])
    rot = Slerp(ids, Rotation.from_matrix(R))(times).as_matrix()
    pos = np.stack([np.interp(times, ids, x) for x in T.T], 1)
    a["geometria"] = dict(
        vertices=V.tolist(),
        faces=FACES,
        metodo="caixa_arestas",
        estimada=True,
        R=rot.tolist(),
        t=pos.tolist(),
        sem_suporte=frames[frames != times].tolist(),
        quadros_interpolados=np.setdiff1d(np.unique(times), ids).tolist(),
    )


def rim_angles(video, first, bits, w, h, seed, roll, f, ratio):
    """Signed camera-relative inclination from repeated metallic end ellipses."""
    cap = cv.VideoCapture(str(video))
    obs = {}
    try:
        if not seek(cap, first, video):
            return None
        for i, row in enumerate(bits):
            ok, frame = cap.read()
            if not ok:
                return None
            m = np.unpackbits(row, count=w * h).reshape(h, w)
            x, y, ww, hh = cv.boundingRect(m)
            crop = cv.resize(frame, (w, h))[y : y + hh, x : x + ww]
            sat = cv.cvtColor(crop, cv.COLOR_BGR2HSV)[:, :, 1]
            u, v, width, _, length = seed[i]
            axis = np.array([-np.sin(roll[i]), np.cos(roll[i])])
            neutral = m[y : y + hh, x : x + ww] * (sat < 52)
            if neutral.sum() > 0.68 * m.sum():
                continue
            contours = cv.findContours(cv.morphologyEx(np.pad(neutral, 3), cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))[3:-3, 3:-3], cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]
            for c in sorted(contours, key=cv.contourArea, reverse=True):
                if len(c) < 12 or cv.contourArea(c) < 0.016 * width**2:
                    continue
                center, (minor, major), angle = cv.fitEllipse(c)
                delta = np.array(center) + [x - u, y - v]
                along = delta @ axis
                if minor <= 0 or not 0.40 * width < major < 1.12 * width or abs(along) < 0.14 * length:
                    continue
                if abs(delta @ [axis[1], -axis[0]]) > 0.25 * width:
                    continue
                if abs(np.cos(np.radians(angle)) * axis[0] + np.sin(np.radians(angle)) * axis[1]) < 0.83 and minor < 0.8 * major:
                    continue
                if not (0.48 if major < 0.60 * width else 0.65) < 4 * cv.contourArea(c) / (np.pi * minor * major) < 1.18:
                    continue
                if major < 0.60 * width:
                    if abs(along) > 0.39 * length and minor < 0.12 * width:
                        obs[i] = -np.sign(along) * minor / width
                        break
                    continue
                obs[i] = -np.sign(along) * (np.arcsin(np.clip(minor / major, 0, 0.99)) + width / (2 * f[i] * ratio) * np.sqrt(max(0, 1 - (minor / major) ** 2)))
                break
    finally:
        cap.release()
    # Require both end views, suppress isolated false detections.
    good = {i: v for i, v in obs.items() if any(j in obs and abs(obs[j] - v) < 0.22 for j in (i - 1, i + 1))}
    if min(sum(v * s > 0 for v in good.values()) for s in (-1, 1)) < 3:
        return None
    idx = sorted(good)
    if idx[0] > 2 or len(bits) - 1 - idx[-1] > 3 or max(np.diff(idx)) > len(bits) * 0.5:
        return None
    return np.interp(np.arange(len(bits)), idx, [good[i] for i in idx])


def cylinder_guide(a, data, cache, video=None):
    """Recover a failed PCA can from silhouette support, without inferring axial spin."""
    from areas_place import _can, _rings_faces
    from areas_round import SHAPES

    g = a.get("geometria") or {}
    q = a.get("recorte")
    if (
        g.get("metodo") != "cilindro"
        or a.get("nome") not in SHAPES
        or a.get("forma_rigida")
        or not q
        or g.get("R")
        or g.get("fixos")
        or g.get("apoio_mao")
        or g.get("continuidade")
        or any(x.get("estado") == "fixo" for x in a.get("fixo", []))
    ):
        return
    n = data["quadros"]
    world = data["mundo"]
    w, h = q["lados"]
    if n > 600 or n * w * h > 1000000000 or len(set(world["tomada"])) != 1 or len(a["t"]) != n:
        return
    path = Path(cache) / Path(q["arquivo"]).name
    if not path.is_file() or path.is_symlink():
        return
    with np.load(path, allow_pickle=False) as file:
        bits = file[q["parte"]]
    if bits.shape != (n, (w * h + 7) // 8):
        return
    scale = w / data["tamanho"][0]
    f = np.asarray(world["focal_px"]) * scale
    pp = np.asarray(world["centro_px"]) * scale
    if min(f) <= 0:
        return
    prior = np.array(a["t"])[:, 2]
    if min(prior) <= 0:
        return
    contours = []
    seed = []
    for i, b in enumerate(bits):
        m = np.unpackbits(b, count=w * h).reshape(h, w)
        x, y, width, height = cv.boundingRect(m)
        if min(width, height) < 18 or min(x, y, w - x - width, h - y - height) < 2 or a["estado"][i] in ("ausente", "incerta"):
            return
        c = max(cv.findContours(m, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0], key=cv.contourArea)
        contours.append(c)
        (u, v), (dx, dy), theta = cv.minAreaRect(c)
        seed.append([u, v, min(dx, dy), np.radians(theta - (90 if dx > dy else 0)), max(dx, dy)])
    prev = project(np.array(g["vertices"]), np.array(a["R"]), np.array(a["t"]), f, pp)

    def quality(b):
        return np.mean([overlap(p, c) for p, c in zip(b, contours)])

    original = quality(prev)
    if original > 0.83:
        return
    support = np.array([(c.reshape(-1, 2) @ U).max(0) for c in contours])
    u, v, width, roll, length = np.array(seed).T
    roll = np.unwrap(roll * 2) / 2
    ratio = SHAPES[a["nome"]][0]
    height = np.median(width * prior / f) / ratio
    V = _can(height * ratio / 2, height, np.zeros(3))
    depth = f * height * ratio / width
    tilt = np.arccos(np.clip(length * ratio / width - 0.1, 0.12, 0.99))

    rims = rim_angles(video, data.get("primeiro_quadro", 0), bits, w, h, seed, roll, f, ratio) if video else None

    def inclination(r, t):
        ray = t / np.linalg.norm(t, axis=1, keepdims=True)
        return np.arcsin(np.clip((r[:, :, 1] * ray).sum(1), -0.9999, 0.9999))

    def unpack(x):
        b = x.reshape(n, 5)
        rot = Rotation.from_euler("ZX", b[:, 3:]).as_matrix()
        return rot, np.c_[(b[:, :2] - pp) / f[:, None], np.ones(n)] * b[:, 2:3]

    def loss(x):
        r, t = unpack(x)
        b = x.reshape(n, 5)
        e = (project(V, r, t, f, pp) @ U).max(1) - support
        angular = [] if rims is None else (inclination(r, t) - rims) * width * 2
        return np.r_[e.ravel(), angular, (np.diff(b, 2, axis=0) * [2, 2, 250 / height, 90, 140]).ravel()]

    rows = n * (24 if rims is None else 25)
    M = lil_matrix((rows + (n - 2) * 5, n * 5))
    for i in range(n):
        M[24 * i : 24 * i + 24, 5 * i : 5 * i + 5] = 1
        if rims is not None:
            M[n * 24 + i, 5 * i : 5 * i + 5] = 1
    for i in range(n - 2):
        M[rows + i * 5 : rows + i * 5 + 5, i * 5 : i * 5 + 15] = 1
    best = original
    for sign in (1, -1) if rims is None else (1,):
        start = np.c_[u, v, depth, roll, tilt * sign if rims is None else rims]
        if rims is not None:
            start[:, 3] = np.r_[roll[0], roll[0] + np.cumsum(np.clip(np.diff(roll), -0.3, 0.3))]
            start[:, 4] -= inclination(*unpack(np.c_[u, v, depth, roll, np.zeros(n)]))
        res = least_squares(loss, start.ravel(), jac_sparsity=M.tocsr(), loss="soft_l1", f_scale=4, x_scale="jac", max_nfev=18)
        R, t = unpack(res.x)
        if np.min(t[:, 2]) < height or np.max(Rotation.from_matrix(R[1:] @ R[:-1].transpose(0, 2, 1)).magnitude()) > 0.5:
            continue
        score = quality(project(V, R, t, f, pp))
        if score > max(0.68, original + 0.025, best):
            if rims is not None and np.max(abs(inclination(R, t) - rims)) > 0.35:
                continue
            best = score
            rings = V.reshape(4, 24, 3)
            surface = np.concatenate([rings[:1], np.linspace(rings[1], rings[2], 9).reshape(-1, 24, 3), rings[3:]]).reshape(-1, 3)
            a["geometria"] = dict(
                metodo="cilindro",
                estimada=True,
                vertices=surface.tolist(),
                faces=_rings_faces(surface, 24),
                R=R.tolist(),
                t=t.tolist(),
                giro_axial="indeterminado",
                inclinacao_por_aros=rims is not None,
                encaixe_contorno=[float(original), float(score)],
            )

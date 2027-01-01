"""Local camera-space guide refinement. Never changes raw tracks, grip or world scale."""

from pathlib import Path
import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

angles = np.arange(48) * np.pi / 24
DIR = np.array([np.cos(angles), np.sin(angles)])
METHOD = {
    "caixa_arestas": "box",
    "caixa_estimada": "box",
    "envoltoria_3d_do_recorte": "hull",
    "esfera_cone_tangente": "sphere",
    "cilindro": "cylinder",
    "cone": "cone",
    "ovo": "egg",
    "toro": "torus",
}
NAMES = {
    "cone": "cone",
    "traffic cone": "cone",
    "cone de trânsito": "cone",
    "egg": "egg",
    "ovo": "egg",
    "torus": "torus",
    "toro": "torus",
    "donut": "torus",
    "doughnut": "torus",
    "boia": "torus",
}


def surface(kind):
    """Y axis. Closed meshes with a shared pole at each end where appropriate."""
    n = 24
    if kind == "torus":
        b = np.linspace(0, 2 * np.pi, 12, endpoint=False)
        profile = zip(0.14 * np.sin(b), 0.36 + 0.14 * np.cos(b))
    elif kind == "cone":
        profile = zip(np.linspace(-0.5, 0.5, 9), np.linspace(0, 0.37, 9))
    elif kind == "egg":
        b = np.linspace(-np.pi / 2, np.pi / 2, 15)
        profile = zip(0.5 * np.sin(b), 0.365 * np.cos(b) * (1 + 0.17 * np.sin(b)))
    else:
        raise ValueError(kind)
    V = []
    F = []
    rings = []
    for y, r in profile:
        ids = []
        for a in np.arange(n) * 2 * np.pi / n:
            ids.append(len(V))
            V.append([r * np.cos(a), y, r * np.sin(a)])
            if r < 1e-8:
                break
        rings.append(ids * n if len(ids) == 1 else ids)
    if kind == "torus":
        rings.append(rings[0])
    for lo, hi in zip(rings, rings[1:]):
        for j in range(n):
            face = list(dict.fromkeys([lo[j - 1], hi[j - 1], hi[j], lo[j]]))
            F.append(face)
    if kind == "cone":
        F.append(rings[-1][::-1])
    return np.array(V), F


def project(V, R, t, f, c):
    X = V @ R.T + t
    if X[:, 2].min() <= 1e-6:
        raise ValueError("behind camera")
    return X[:, :2] * f / X[:, 2:] + c


def silhouette(uv, faces, size, ring):
    m = np.zeros(size, np.uint8)
    p = np.rint(uv).astype(np.int32)
    if ring:
        for face in faces:
            cv.fillConvexPoly(m, p[face], 1)
    else:
        cv.fillConvexPoly(m, cv.convexHull(p), 1)
    return m


def score(uv, faces, m, ring):
    p = silhouette(uv, faces, m.shape, ring)
    return float((m & p).sum() / max(1, (m | p).sum()))


def observe(m, named=None):
    contours, hierarchy = cv.findContours(m, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return
    j = max(range(len(contours)), key=lambda j: cv.contourArea(contours[j]))
    p = contours[j]
    x, y, w, h = cv.boundingRect(p)
    if min(w, h) < 17 or min(x, y, m.shape[1] - x - w, m.shape[0] - y - h) < 2:
        return
    if cv.contourArea(p) < 0.68 * m.sum():
        return
    hole = hierarchy[0, j, 2]
    inner = None
    while hole >= 0:
        if cv.contourArea(contours[hole]) > (0.014 if named == "torus" else 0.042) * cv.contourArea(p):
            inner = contours[hole].reshape(-1, 2)
            break
        hole = hierarchy[0, hole, 0]
    return p.reshape(-1, 2), inner


def solve(V, R, t, f, c, ob, kind, init=False):
    p, hole = ob
    target = (p @ DIR).max(0)
    size = np.ptp(p, axis=0).max()

    if init:
        center = (p.max(0) + p.min(0)) / 2
        t = np.r_[(center - c) / f, 1.0] * f * np.ptp(V, axis=0).max() / size
        axis = cv.PCACompute(p.astype(float), mean=None)[1][int(kind == "torus")]
        if kind == "torus" and len(p) >= 5:
            phi = np.radians(cv.fitEllipse(p)[2])
            axis = np.array([np.cos(phi), np.sin(phi)])
            if axis[1] < 0:
                axis = -axis
        d = (p - center) @ axis
        if kind != "torus":
            if np.ptp(p[d < 0] @ np.array([axis[1], -axis[0]])) > np.ptp(p[d >= 0] @ np.array([axis[1], -axis[0]])):
                axis = -axis
        roll = np.arctan2(-axis[0], axis[1])
        R = Rotation.from_euler("ZX", [roll, 1.05 if kind == "torus" else 0.22]).as_matrix()
    limit = 0.055 if not init else 0.65

    def pose(x):
        r = Rotation.from_rotvec(x[:3]).as_matrix() @ R
        return r, t * np.exp(x[5]) + np.r_[x[3:5] * t[2] / f, 0]

    def residual(x):
        r, q = pose(x)
        pts = project(V, r, q, f, c)
        err = ((pts @ DIR).max(0) - target)[::2]
        if kind == "torus" and hole is not None:
            center = pts.mean(0)
            radial = (pts.reshape(12, 24, 2) - center) @ DIR[:, ::4]
            err = np.r_[err, radial.min(0).max(0) - ((hole - center) @ DIR[:, ::4]).max(0)]
        return np.r_[err, x[:3] * size * (0.012 if init else 0.12), x[3:5] * 0.35, x[5] * size * 0.3]

    bounds = np.array([limit] * 3 + [size * (0.4 if init else 0.075)] * 2 + [0.55 if init else 0.09])
    if kind in ("sphere", "cylinder"):
        bounds[:3] = 1e-9
    res = least_squares(residual, np.zeros(6), bounds=(-bounds, bounds), loss="soft_l1", f_scale=1.8, max_nfev=16 if init else 7)
    r, q = pose(res.x)
    if kind in ("sphere", "cylinder"):
        r = R
    return r, q


def profile_fit(kind, V, F, samples, c):
    """One profile for the whole rigid track. Retain the nominal profile on ties."""
    best, base = V, None
    for factor in (1.0, 0.85, 1.1, 1.25) if kind == "cone" else (1.0, 0.8, 1.2, 1.45):
        v = V.copy()
        if kind == "cone":
            v[:, [0, 2]] *= factor
        else:
            radial = np.linalg.norm(v[:, [0, 2]], axis=1)
            v[:, [0, 2]] *= ((radial.max() + (radial - radial.max()) * factor) / radial)[:, None]
            v[:, 1] *= factor
        scores = []
        for ob, f, m in samples:
            r, t = solve(v, np.eye(3), None, f, c, ob, kind, True)
            scores.append(score(project(v, r, t, f, c), F, m, kind == "torus"))
        quality = np.median(scores)
        if base is None or quality > base + 0.012:
            best, base = v, quality
    return best


def refine(a, d, cache):
    g = a.get("geometria") or {}
    kind = METHOD.get(g.get("metodo"))
    rec = a.get("recorte")
    if not kind or not rec or a.get("tipo") != "objeto" or a.get("movimento") != "rigido" or g.get("reprojecao"):
        return
    if g.get("fixos") or g.get("apoio_mao") or a.get("inicio") or any(s.get("estado") == "fixo" for s in a.get("fixo", [])):
        return
    if a.get("forma_rigida") in ("haste", "contorno", "cilindro"):
        return
    w, h = rec["lados"]
    n = d["quadros"]
    if n < 6 or n > 600 or not 0 < w * h <= 16777216 or n * w * h > 1000000000:
        return
    path = Path(cache) / Path(rec["arquivo"]).name
    if path.is_symlink() or not path.is_file():
        return
    with np.load(path, allow_pickle=False) as z:
        bits = z[rec["parte"]]
    if bits.shape != (n, (w * h + 7) // 8):
        return

    def mask(i):
        return np.unpackbits(bits[i], count=w * h).reshape(h, w)

    world = d["mundo"]
    s = w / d["tamanho"][0]
    f = np.array(world["focal_px"]) * s
    c = np.array(world["centro_px"]) * s
    R = np.asarray(g.get("R", a["R"]), float)
    t = np.asarray(g.get("t", a["t"]), float)
    if R.shape != (n, 3, 3) or t.shape != (n, 3) or len(f) != n or not np.isfinite(f).all() or min(f) <= 0:
        return
    V = np.array(g["vertices"])
    F = g["faces"]
    if not 4 <= len(V) <= 1024:
        return
    excluded = set(g.get("sem_suporte", [])) | set(g.get("quadros_interpolados", []))
    ids = [i for i, state in enumerate(a["estado"]) if i not in excluded and state in ("medida", "detectada") and i < n and t[i, 2] > 0]
    named = NAMES.get(str(a.get("nome", "")).lower())
    observations = {i: observe(mask(i), named) for i in ids}
    valid = [i for i in ids if observations[i] is not None]
    if len(valid) < 4:
        return
    if g.get("inclinacao_por_aros") or g.get("apoio") or a.get("nome") in ("hand", "person", "dog", "cat", "horse", "bird", "goat", "camel"):
        return
    new = NAMES.get(str(a.get("nome", "")).lower()) if kind in ("hull", "box") else None
    if kind in ("hull", "box") and not new and g["metodo"] != "caixa_arestas":
        votes = []
        for i in valid:
            p, hole = observations[i]
            hull = cv.convexHull(p)
            hu = cv.HuMoments(cv.moments(hull)).ravel()
            if hole is not None:
                votes.append("torus")
            elif cv.minEnclosingTriangle(hull)[0] < 1.22 * cv.contourArea(hull):
                votes.append("cone")
            elif 0.16 < hu[0] < 0.18 and 1e-5 < hu[2] < 0.0002:
                votes.append("egg")
        new = next((k for k in ("torus", "cone", "egg") if votes.count(k) > 0.8 * len(valid)), None)
    if new and (len(set(world["tomada"])) > 1 or g.get("continuidade") or len(valid) < 0.6 * n):
        new = None

    if new:
        V1, F1 = surface(new)
        if new in ("cone", "torus"):
            available = [i for i in valid if new != "torus" or observations[i][1] is not None]
            if len(available) < 4:
                return
            pick = np.linspace(0, len(available) - 1, 5, dtype=int)
            V1 = profile_fit(new, V1, F1, [(observations[i], f[i], mask(i)) for i in (available[j] for j in pick)], c)
        V1 *= np.ptp(V, axis=0).max()
    else:
        V1, F1 = V, F
    RR = R.copy()
    tt = t.copy()
    records = []
    for i in valid:
        m = mask(i)
        uv = project(V, R[i], t[i], f[i], c)
        old = score(uv, F, m, kind == "torus")
        if not new and (old < 0.62 or old > 0.985 or (kind == "sphere" and old < 0.86)):
            continue
        if new == "torus" and observations[i][1] is None:
            continue
        r, q = solve(V1, R[i], t[i], f[i], c, observations[i], new or kind, bool(new))
        if (
            new
            and records
            and i - records[-1][0] <= 4
            and all(state in ("medida", "detectada") for state in a["estado"][records[-1][0] : i + 1])
            and (RR[records[-1][0], :, 1] @ r[:, 1] < 0.93 or score(project(V1, r, q, f[i], c), F1, m, new == "torus") < 0.8)
        ):
            # A nearly symmetric contour can reverse the PCA axis. Only keep a
            # local alternative if its projection also passes the usual tests.
            prev = records[-1][0]
            pts, last = observations[i][0], observations[prev][0]
            delta = (pts.max(0) + pts.min(0) - last.max(0) - last.min(0)) * 0.5
            guess = tt[prev] + np.r_[delta * tt[prev, 2] / f[i], 0.0]
            r, q = solve(V1, RR[prev], guess, f[i], c, observations[i], new)
        upd = project(V1, r, q, f[i], c)
        after = score(upd, F1, m, (new or kind) == "torus")
        if new:
            if after < 0.80 or after < old - 0.025:
                continue
        elif after < old + 0.003:
            continue
        RR[i], tt[i] = r, q
        records.append((i, old, after))
    if not records:
        return
    if new and (np.mean([b - a0 for _, a0, b in records]) < 0.02 or np.mean([b for _, _, b in records]) < 0.88):
        return
    # No propagation across cuts or missing observations. Bound inter-frame jumps.
    inferred = []
    if new:
        # A partly covered cone can look like a complete but much smaller cone.
        depth_outliers = set()
        for i, _, _ in records.copy():
            neighbors = [tt[j, 2] for j, _, _ in records if abs(i - j) <= 4 and i != j]
            if len(neighbors) >= 3 and abs(np.log(tt[i, 2] / np.median(neighbors))) > 0.15:
                depth_outliers.add(i)
                records = [row for row in records if row[0] != i]
    if new:
        from scipy.spatial.transform import Slerp

        ids = np.array([k for k, _, _ in records])
        # An isolated mask-depth spike is independent of a separate occlusion.
        # Exclude at most one from the denominator and still require two
        # measured neighbours plus a supported interpolated projection below.
        isolated = [i for i in depth_outliers if i - 1 in ids and i + 1 in ids]
        discount = int(len(isolated) == 1 and len(valid) >= 12)
        if len(ids) < max(4, 0.8 * (len(valid) - discount)):
            return
        for i in sorted(set(range(n)) - set(ids)):
            if a["estado"][i] in ("incerta", "ausente"):
                continue
            j = ids.searchsorted(i)
            if j == 0 or j == len(ids) or ids[j] - ids[j - 1] > 4:
                return
            lo, hi = ids[j - 1], ids[j]
            if any(state not in ("medida", "detectada") for state in a["estado"][lo : hi + 1]):
                return
            if Rotation.from_matrix(RR[lo] @ RR[hi].T).magnitude() > 0.35:
                return
            rr = Slerp([lo, hi], Rotation.from_matrix(RR[[lo, hi]]))(i).as_matrix()
            q = tt[lo] + (tt[hi] - tt[lo]) * ((i - lo) / (hi - lo))
            m = mask(i)
            if not m.any():
                return
            pm = silhouette(project(V1, rr, q, f[i], c), F1, m.shape, new == "torus")
            if (pm & m).sum() / m.sum() < 0.83:
                return
            if discount and i in isolated and (pm & m).sum() < 0.55 * (pm | m).sum():
                return
            RR[i], tt[i] = rr, q
            inferred.append(i)
    if new:
        # Transport the local basis along the measured axis. A silhouette cannot observe twist.
        for i in range(1, n):
            if i not in ids and i not in inferred:
                continue
            if i - 1 not in ids and i - 1 not in inferred:
                continue
            u, v = RR[i - 1, :, 1], RR[i, :, 1]
            if u @ v < 0.9:
                return
            x, y, z = np.cross(u, v)
            K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
            rr = (np.eye(3) + K + K @ K / (1 + u @ v)) @ RR[i - 1]
            RR[i] = rr
        # Recheck the actual tessellation after removing unobservable axial spin.
        records = [(i, old, score(project(V1, RR[i], tt[i], f[i], c), F1, mask(i), new == "torus")) for i, old, _ in records]
        if any(val < 0.8 or val < old - 0.025 for _, old, val in records) or np.mean([val for _, _, val in records]) < 0.88:
            return
    validset = set(valid) | set(inferred)
    for i in sorted(validset):
        if i - 1 not in validset or world["tomada"][i] != world["tomada"][i - 1]:
            continue

        def step(r):
            return Rotation.from_matrix(r[i] @ r[i - 1].T).magnitude()

        if step(RR) > (0.38 if new else max(0.075, step(R) + 0.045)):
            if new:
                return
            RR[i - 1 : i + 1] = R[i - 1 : i + 1]
            tt[i - 1 : i + 1] = t[i - 1 : i + 1]
    records = [row for row in records if not np.array_equal(tt[row[0]], t[row[0]]) or not np.array_equal(RR[row[0]], R[row[0]])]
    if not records:
        return
    if new:
        g.update(quadros_interpolados=inferred, giro_axial="indeterminado", vertices=V1.tolist(), faces=F1, metodo={"egg": "ovo", "cone": "cone", "torus": "toro"}[new])
    g.update(R=RR.tolist(), t=tt.tolist(), reprojecao=dict(forma=new or kind, medidas=records))

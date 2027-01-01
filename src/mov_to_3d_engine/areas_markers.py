"""Bundle adjustment on unidentified-size stationary square targets.

A tag ID identifies corners only. Estimate every target's pose and physical
size from the moving camera. No survey, marker list or video metadata needed.
"""

import cv2 as cv
import numpy as np
from areas_static import _triangulate, _misfit
from areas_solve import rodrigues, cross

SQUARE = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]])


def reader(kind):
    p = cv.aruco.DetectorParameters()
    p.minMarkerPerimeterRate = 0.035
    p.minDistanceToBorder = 6
    p.errorCorrectionRate = 0.32
    p.cornerRefinementMethod = cv.aruco.CORNER_REFINE_SUBPIX
    p.cornerRefinementWinSize = 4
    p.cornerRefinementMaxIterations = 25
    p.cornerRefinementMinAccuracy = 0.012
    return cv.aruco.ArucoDetector(cv.aruco.getPredefinedDictionary(kind), p)


def decode(gray, detector):
    squares, ids, _ = detector.detectMarkers(gray)
    found = {}
    if ids is not None:
        values, counts = np.unique(ids.ravel(), return_counts=True)
        valid = set(values[counts == 1])
        for i, x in zip(ids.ravel(), squares):
            x = x.reshape(4, 2).astype(float)
            if i not in valid or not np.isfinite(x).all() or not cv.isContourConvex(x.astype(np.float32)):
                continue
            sides = np.linalg.norm(x - np.roll(x, 1, axis=0), axis=1)
            if sides.min() >= 12 and sides.min() > 0.27 * sides.max():
                found[int(i)] = x + 0.5
    return found


def collect(video, first, n, size, timeout=24.0):
    from time import monotonic

    deadline = monotonic() + timeout
    if (
        not 45 <= n <= 600
        or first < 0
        or not hasattr(getattr(cv, "aruco", None), "ArucoDetector")
        or len(size) != 2
        or min(size) < 96
        or max(size) > 16384
    ):
        return None
    from areas_clip import seek

    cap = cv.VideoCapture(str(video))
    try:
        if not cap.isOpened() or not seek(cap, first, video):
            return None
        detector = None
        frames = []
        for i in range(n):
            if monotonic() > deadline:
                raise TimeoutError("Leitura de marcadores")
            ok, img = cap.read()
            if not ok or tuple(size) != img.shape[1::-1]:
                return None
            gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
            if max(size) > 1920:
                factor = 1920 / max(size)
                gray = cv.resize(gray, None, fx=factor, fy=factor, interpolation=cv.INTER_AREA)
            unit = np.array(size) / gray.shape[::-1]
            if detector is None:
                if i == 0:
                    pool = [
                        reader(k)
                        for k in (
                            cv.aruco.DICT_4X4_250,
                            cv.aruco.DICT_5X5_250,
                            cv.aruco.DICT_6X6_250,
                            cv.aruco.DICT_7X7_250,
                        )
                    ]
                options = [(decode(gray, d), d) for d in pool]
                tags, pick = max(options, key=lambda a: len(a[0]))
                if len(tags) >= 4:
                    detector = pick
                elif i:
                    return None
                else:
                    frames.append({})
                    continue
            else:
                tags = decode(gray, detector)
            frames.append({k: p * unit for k, p in tags.items()})
            if i == 7 and sum(len(row) >= 4 for row in frames) < 4:
                return None
    finally:
        cap.release()
    names = sorted({k for a in frames for k in a})
    if not 6 <= len(names) <= 144:
        return None
    ids = {k: j for j, k in enumerate(names)}
    obs = np.full((len(names), n, 4, 2), np.nan)
    for t, row in enumerate(frames):
        for k, p in row.items():
            obs[ids[k], t] = p
    return obs


def measure(stamp, obs):
    R, t, f, c = stamp
    C = -(R.transpose(0, 2, 1) @ t[..., None])[..., 0]
    o = obs.transpose(0, 2, 1, 3).reshape(-1, len(R), 2)
    seen = np.isfinite(o).all(2)
    X, angle = _triangulate(C, R.transpose(0, 2, 1), f, c, o, seen)
    X = X.reshape(-1, 4, 3)
    err = _misfit(X.reshape(-1, 3), C, R.transpose(0, 2, 1), f, c, o).reshape(len(obs), 4, -1)
    return X, angle.reshape(-1, 4), err.transpose(0, 2, 1)


def square(X):
    # Orthogonal Procrustes from four corners, one positive side per tag.
    origin = X.mean(axis=1)
    a = (X - origin[:, None]).transpose(0, 2, 1) @ SQUARE[:, :2] / 4
    u, s, v = np.linalg.svd(a, full_matrices=False)
    axes = u @ v
    scale = s.mean(1)
    offsets = scale[:, None, None] * (SQUARE[:, :2] @ axes.transpose(0, 2, 1))
    rms = np.sqrt(np.mean(np.sum((origin[:, None] + offsets - X) ** 2, axis=2), axis=1)) / np.maximum(
        1.0e-9, scale
    )
    return origin, offsets, rms


def prep(stamp, obs):
    tri, angle, err = measure(stamp, obs)
    seen = np.isfinite(obs).all((2, 3))
    origin, offsets, dist = square(np.where(np.isfinite(tri), tri, 0.0))
    q = np.zeros(len(tri))
    q90 = np.zeros(len(tri))
    for i, e in enumerate(err):
        v = e[seen[i]]
        if len(v):
            q[i], q90[i] = np.percentile(np.where(np.isfinite(v), v, 1.0e5), [50, 90])
    ok = (
        np.isfinite(tri).all((1, 2))
        & (angle.min(1) >= 2.0)
        & (seen.sum(1) >= 15)
        & (q < 2.8)
        & (q90 < 7.5)
        & (dist < 0.17)
    )
    valid = seen & ok[:, None] & (np.max(err, axis=2) < 10.0)
    return ok, valid[ok], origin[ok], offsets[ok]


def _project(stamp, origin, shift, mi, ti):
    R, t, f, c = stamp
    X = origin[mi, None] + shift[mi]
    p = X @ R[ti].transpose(0, 2, 1) + t[ti, None]
    if p[..., 2].min() <= 1.0e-7 or not np.isfinite(p).all():
        raise ValueError("invalid squares")
    q = p[..., :2] * f[ti, None, None] / p[..., 2:]
    return q + c, p, q


def align_to(old, stamp, center, off):
    # Fix the similarity gauge against all measured cameras.
    R0, t0, _, _ = old
    R, t, f, c = stamp
    U, _, V = np.linalg.svd((R0.transpose(0, 2, 1) @ R).mean(0))
    A = U @ V
    if np.linalg.det(A) < 0.999:
        raise ValueError("ambiguous")
    a = -(R0.transpose(0, 2, 1) @ t0[..., None])[..., 0]
    b = -(R.transpose(0, 2, 1) @ t[..., None])[..., 0] @ A.T
    B = b - b.mean(0)
    scale = np.sum((a - a.mean(0)) * B) / np.maximum(1e-10, np.sum(B**2))
    if not 0.7 < scale < 1.4:
        raise ValueError("scale")
    add = a.mean(0) - scale * b.mean(0)
    p = R @ A.T
    return (p, t * scale - p @ add, f, c), scale * center @ A.T + add, scale * off @ A.T


def fit_bundle(initial, origin, offsets, annotations, valid, rounds=20):
    """Block sparse robust Gauss-Newton. Eliminate views before solving for the plates."""
    m, n = valid.shape
    mi, ti = np.nonzero(valid)
    observation = annotations[mi, ti]
    d = 7
    stamp = initial

    def summed(indices, count, x):
        r = np.zeros((count,) + x.shape[1:], float)
        np.add.at(r, indices, x)
        return r

    def normal(J, weight, indices, count, delta, lam):
        w = J.transpose(0, 2, 1) * weight[:, None]
        A = summed(indices, count, w @ J)
        b = summed(indices, count, w @ delta[..., None])
        A += np.eye(A.shape[-1])[None] * lam * np.maximum(1.0e-8, A.diagonal(axis1=1, axis2=2))[:, None]
        return A, b, w

    def skew(x):
        return cross(x.reshape(-1, 3)).reshape(x.shape + (3,))

    def objective(params, ctr, axes, k):
        value, P, q = _project(params, ctr, axes, mi, ti)
        error = value - observation
        sq = (error**2).sum(2)
        return np.log1p(sq / k**2).sum(), error.reshape(-1, 8), P, q, sq

    damp = 0.0002
    for i in range(rounds):
        cutoff = 2.4 if i < 4 else 0.85
        before, residual, P, q, sq = objective(stamp, origin, offsets, cutoff)
        R, t, f, c = stamp
        # Keep each set of four corners together. Suppress isolated corner noise.
        weight = 1 / (1 + sq / cutoff**2)
        weight = np.repeat(weight, 2, axis=1)
        lensder = f[ti, None] / P[..., 2]
        j = np.empty(P.shape[:2] + (2, 3), float)
        j[..., :2] = lensder[..., None, None] * np.eye(2)
        j[..., 2] = -q / P[..., 2:]
        Jc = np.concatenate((-j @ skew(P), j, q[..., None]), axis=-1)[..., :d]
        jx = j @ R[ti, None]
        shift = offsets[mi]
        Jm = np.concatenate((-jx @ skew(shift), jx, jx @ shift[..., None]), axis=-1)
        cJ = Jc.reshape(-1, 8, d)
        mJ = Jm.reshape(-1, 8, 7)
        Ac, bc, CW = normal(cJ, weight, ti, n, residual, damp)
        Am, bm, _ = normal(mJ, weight, mi, m, residual, damp)
        G = np.zeros((n, d, m, 7))
        G[ti, :, mi] = CW @ mJ
        W = G.reshape(n * d, m * 7)
        inv = np.linalg.inv(Ac)
        T = (inv @ G.reshape(n, d, m * 7)).reshape(n * d, m * 7)
        V = inv @ bc
        N = -(W.T @ T).reshape(m, 7, m, 7)
        index = np.arange(m)
        N[index, :, index] += Am
        rhs = W.T @ V.ravel() - bm.ravel()
        dm = np.linalg.solve(N.reshape(m * 7, m * 7), rhs)
        dc = -(V.ravel() + T @ dm).reshape(n, d)
        dm = dm.reshape(m, 7)
        if not np.isfinite(dc).all() or not np.isfinite(dm).all():
            return None
        if np.max(abs(dm[:, 6])) > 0.4 or np.max(abs(dc[:, 6])) > 0.15:
            damp *= 8
            continue
        Dr = rodrigues(dc[:, :3])
        updated = (Dr @ R, (Dr @ t[..., None])[..., 0] + dc[:, 3:6], f * np.exp(dc[:, 6]), c)
        off = offsets @ rodrigues(dm[:, :3]).transpose(0, 2, 1) * np.exp(dm[:, 6, None, None])
        center = origin + dm[:, 3:6]
        after = objective(updated, center, off, cutoff)[0]
        if after < before:
            stamp, origin, offsets = updated, center, off
            damp = max(1e-10, damp * 0.25)
            if i >= 10 and before - after < 1e-7 * before:
                break
        else:
            damp *= 8
    return align_to(initial, stamp, origin, offsets)


def centers(stamp):
    r, t = stamp[:2]
    return -(r.transpose(0, 2, 1) @ t[..., None])[..., 0]


def camera_delta(initial, stamp, unit):
    from scipy.spatial.transform import Rotation

    r0, t0, f0, c = initial
    R, t, f, c = stamp
    rv = Rotation.from_matrix(R @ r0.transpose(0, 2, 1)).as_rotvec()
    return np.column_stack((rv, (centers(stamp) - centers(initial)) / unit, np.log(f / f0)))


def displace(initial, d, unit):
    R0, t0, f0, c = initial
    R = rodrigues(d[:, :3]) @ R0
    C = centers(initial) + d[:, 3:6] * unit
    return R, -(R @ C[..., None])[..., 0], f0 * np.exp(d[:, 6]), c


def _banded(A, b, delta, sigma):
    """Block pentadiagonal camera adjustment, O(frame count) storage."""
    from scipy.linalg import solveh_banded

    n, k = b.shape
    m = n * k
    Z = np.zeros((2 * k + 1, m), float)
    a = np.arange(n)
    y = b + np.einsum("ijk,ik->ij", A, delta)
    for j in range(k):
        for h in range(j, k):
            Z[h - j, k * a + j] = A[:, h, j]
    D = np.ones(n) * 6
    D[[0, -1]] = 1
    D[[1, -2]] = 5
    E = np.full(n - 1, -4.0)
    E[[0, -1]] = -2
    z = 1 / np.square(sigma)
    Z[0] += np.outer(D, z).ravel()
    Z[k, :-k] = np.outer(E, z).ravel()
    Z[2 * k, : -2 * k] = np.tile(z, n - 2)
    return solveh_banded(Z, y.ravel(), lower=True).reshape(n, k)


def smooth(initial, stamp, center, off, obs, valid, tracks, mask, *, smooth=0.19, natural=0.35, steps=4):
    """Reconcile long-range tag constraints and short-term motion from static texture."""
    p, q = np.nonzero(valid)
    fixed = (center[:, None] + off).reshape(-1, 3)
    ids = (4 * p[:, None] + np.arange(4)).ravel()
    ti = q.repeat(4)
    y = obs[p, q].reshape(-1, 2)
    r0, t0, f0, c = initial
    unit = np.median(np.linalg.norm(center[p] - centers(initial)[q], axis=1))
    if not np.isfinite(unit) or unit <= 0:
        raise ValueError("camera")
    delta = camera_delta(initial, stamp, unit)
    n = len(delta)
    data = tracks[mask.sum(1) >= 8]
    mask = mask[mask.sum(1) >= 8]
    scale = np.median(f0)
    sigma = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.2]) * smooth / scale
    # Keep recorded shake, but not an impulse on the first optical calibration.
    # Derive only the excess in focal length near a well-supported end.
    base = np.zeros_like(delta)
    for ix in (np.arange(10), np.arange(n - 1, n - 11, -1)):
        if valid[:, ix].sum(0).min() < 8:
            continue
        pulse = delta[ix, 6] - np.polyval(np.polyfit(np.arange(2, 10), delta[ix[2:], 6], 2), np.arange(10))
        if abs(pulse[0]) > 0.005 and abs(pulse[0]) > 4 * np.std(pulse[2:]):
            base[ix[:2]] = delta[ix[:2]] - delta[ix[2:6]].mean(0)
    for i in range(steps):
        r, t, f, c = stamp
        C = centers(stamp)
        H = np.zeros((n, 7, 7))
        b = np.zeros((n, 7))

        def add(x, k, gain, o):
            P = (r[k] @ (x - C[k])[..., None])[..., 0]
            z = P[:, 2]
            if not np.all(z > 0):
                raise ValueError("depth")
            uv = P[:, :2] * f[k, None] / z[:, None]
            e = o - c - uv
            w = gain / (1.0 + np.sum(e * e, axis=1) / 0.68**2)
            j = np.empty((len(k), 2, 3), float)
            j[:, :, :2] = (f[k] / z)[:, None, None] * np.eye(2)
            j[:, :, 2] = -uv / z[:, None]
            J = np.concatenate((-j @ cross(P), -j @ r[k] * unit, uv[..., None]), axis=2)
            JW = J.transpose(0, 2, 1) * w[:, None, None]
            np.add.at(H, k, JW @ J)
            np.add.at(b, k, (JW @ e[..., None])[..., 0])

        add(fixed[ids], ti, 1.0, y)
        if natural > 0 and len(data):
            X, angle = _triangulate(C, r.transpose(0, 2, 1), f, c, data, mask, rounds=3)
            valid3 = np.isfinite(X).all(1) & (angle > 1.0)
            a, k = np.nonzero(mask & valid3[:, None])
            z = np.sum(r[k, 2] * (X[a] - C[k]), axis=1)
            use = (z > 0.15 * unit) & (z < 5.0 * unit)
            add(X[a[use]], k[use], natural, data[a[use], k[use]])
        delta = _banded(H, b, delta - base, sigma) + base
        stamp = displace(initial, delta, unit)
    return stamp


def distributed(centers, obs, good, c):
    # Tag identities are not a survey. Reject a lone flat board or all tags
    # occupying a small moving region of the image.
    if not 7 <= len(centers) <= 48 or good.sum(0).min() < 5 or np.median(good.sum(0)) < 6:
        return False
    sigma = np.linalg.svd(centers - centers.mean(0), compute_uv=False)
    if sigma[2] < 0.045 * sigma[0] or sigma[0] < 1.0e-5:
        return False
    areas = []
    for t, seen in enumerate(good.T):
        xy = (obs[seen, t].mean(1) / (2 * c)).astype(np.float32)
        areas.append(cv.contourArea(cv.convexHull(xy)))
    return np.min(areas) > 0.012 and np.median(areas) > 0.12


def _predict(stamp, features, visible):
    R, t, f, c = stamp
    C = centers(stamp)
    X, angle = _triangulate(C, R.transpose(0, 2, 1), f, c, features, visible, rounds=5)
    return X, _misfit(X, C, R.transpose(0, 2, 1), f, c, features)


def _eval_board(stamp, ctr, off, obs, where):
    i, t = np.nonzero(where)
    p = _project(stamp, ctr, off, i, t)[0]
    return np.linalg.norm(p - obs[i, t], axis=2)


def upgrade(cam, tracks, stamp, obs):
    """Discard on missing evidence. Validate withheld corners and background separately."""
    from areas_solve import quality

    r, t, f, c = stamp
    n = len(f)
    if (
        obs is None
        or obs.ndim != 4
        or obs.shape[1:] != (n, 4, 2)
        or not 7 <= len(obs) <= 144
        or np.isinf(obs).any()
        or not 45 <= n <= 600
    ):
        return cam
    valid_xy = obs[np.isfinite(obs).all(3)]
    if not len(valid_xy) or np.any(valid_xy < 0) or np.any(valid_xy >= 2 * c):
        return cam
    ok, good, origin, off = prep(stamp, obs)
    obs = obs[ok]
    if not distributed(origin, obs, good, c):
        return cam
    points = np.asarray(cam["X"])
    d0 = np.asarray(cam["d"])
    if points.shape != (len(tracks), 3) or d0.shape != tracks.shape[:2] or tracks.shape[1:] != (n, 2):
        return cam
    usable = (d0 < 4.0) & np.isfinite(tracks).all(2) & (tracks >= 0).all(2) & (tracks < 2 * c).all(2)
    if usable.sum(0).min() < 20 or usable.sum() > 375000:
        return cam
    keep = usable.sum(1) >= 14
    if keep.sum() < 48:
        return cam
    # Set aside complete four-corner detections across the clip. Never split
    # one marker's corners across fit and test.
    order = good.cumsum(0)
    control = good & ((order + np.arange(n)[None, :]) % 6 == 0)
    train = good & ~control
    if train.sum(0).min() < 4 or train.sum(1).min() < 10 or control.sum() < 45:
        return cam
    sample = obs.copy()
    sample[~train] = np.nan
    base, _, _ = measure(stamp, sample)
    if not np.isfinite(base).all():
        return cam
    O, V, _ = square(base)
    features = tracks[keep]
    seen = usable[keep]
    reserve = seen & ((np.arange(n)[None, :] % 4) == 2)
    seen = seen & ~reserve
    if reserve.sum() < 300:
        return cam
    trial = fit_bundle(stamp, O, V, obs, train)
    if trial is None:
        return cam
    sol, ctr, axes = trial
    new = smooth(stamp, sol, ctr, axes, obs, train, features, seen)
    olderr = _eval_board(stamp, O, V, obs, control)
    newerr = _eval_board(new, ctr, axes, obs, control)
    p, q = np.percentile(olderr, [50, 90])
    a, b = np.percentile(newerr, [50, 90])
    if not (
        a + 0.06 < p * 0.9 and b + 0.08 < q * 0.96 and b < 2.1 and np.mean(newerr < olderr + 0.65) > 0.89
    ):
        return cam
    # Compare short natural features with each independent geometry; the
    # old solution may already include their readings. Subpixel slack only.
    _, prior = _predict(stamp, features, seen)
    _, posterior = _predict(new, features, seen)
    test = reserve & np.isfinite(prior)
    if test.sum() < 0.97 * reserve.sum() or not np.isfinite(posterior[test]).all():
        return cam
    x, y = np.percentile(prior[test], [50, 90])
    i, j = np.percentile(posterior[test], [50, 90])
    if i > x + 0.045 or j > y + 0.11:
        return cam
    final = fit_bundle(stamp, origin, off, obs, good)
    if final is None:
        return cam
    refined, ctr, axes = final
    result = smooth(stamp, refined, ctr, axes, obs, good, features, seen)
    unit = np.median(np.linalg.norm(ctr[:, None] - centers(stamp), axis=2)[good])
    if unit <= 1.0e-6:
        return cam
    delta = camera_delta(stamp, result, unit)
    agreement = camera_delta(new, result, unit)
    if (
        not np.isfinite(delta).all()
        or not np.isfinite(agreement).all()
        or np.max(abs(delta[:, 6])) > 0.095
        or np.max(np.linalg.norm(delta[:, :3], axis=1)) > 0.038
        or np.max(np.linalg.norm(delta[:, 3:6], axis=1)) > 0.090
        or np.percentile(np.linalg.norm(agreement, axis=1), 95) > 0.016
        or np.max(np.linalg.norm(agreement, axis=1)) > 0.035
    ):
        return cam
    # Do not introduce a new jerk in a weakly constrained part of the solve.
    for quantity, eps in (
        (lambda s: centers(s) / unit, 0.001),
        (lambda s: np.log(s[2])[:, None], 0.001),
        (lambda s: s[0].reshape(n, 9), 0.0009),
    ):

        def jumps(s):
            return np.linalg.norm(np.diff(quantity(s), 2, axis=0), axis=1)

        old, after = jumps(stamp), jumps(result)
        if (
            np.percentile(after, 95) > np.percentile(old, 95) * 1.3 + eps
            or after.max() > old.max() * 1.25 + 2 * eps
        ):
            return cam
    X, d1 = _predict(result, tracks, usable)
    # Retain only the original set of observations. Baseline points excluded
    # from the solve cannot reappear as background merely by triangulation.
    prior_rows = np.isfinite(points).all(1)
    X[~prior_rows] = np.nan
    if np.any(((d0 < 2.5).sum(1) >= 6) & ~np.isfinite(X).all(1)):
        return cam
    d1[~np.isfinite(d0)] = np.nan
    d1[~prior_rows] = np.nan
    state, err, count = quality(d1)
    measured = (d0 < 2.5).sum(0)
    if (
        any(s != "medida" for s in state)
        or np.min(np.array(count) / np.maximum(1, measured)) < 0.78
        or sum(count) < 0.945 * measured.sum()
    ):
        return cam
    meta = dict(
        marcadores=int(len(origin)),
        controle=int(control.sum()),
        amostras=int(test.sum()),
        erro_px=[round(float(k), 5) for k in (p, a)],
        p90_px=[round(float(k), 5) for k in (q, b)],
        fundo_px=[round(float(k), 5) for k in (x, i)],
        fundo_p90_px=[round(float(k), 5) for k in (y, j)],
        escala="estimada",
        fonte="cantos_e_fundo",
    )
    return dict(
        cam,
        R=result[0],
        t=result[1],
        zoom=cam["zoom"] * result[2] / f,
        X=X,
        d=d1,
        estado=state,
        erro_px=err,
        pontos=count,
        marcadores_cenario=meta,
    )


def refine(cam, bg, lens, options, source, log):
    """Only use a distributed, stationary 3D constellation with an independent check."""
    if (
        not source
        or not cam
        or not options.share
        or options.recovery == "off"
        or cam.get("movimento") != "anda"
        or cam.get("marcadores_cenario")
        or cam.get("manual")
        or cam.get("travada")
        or lens.cuts
        or not lens.provisional
        or not {"R", "t", "zoom", "X", "d", "estado"} <= cam.keys()
    ):
        return cam
    try:
        n = len(cam["estado"])
        R, t, f = (np.asarray(cam[k], float) for k in ("R", "t", "zoom"))
        if (
            not 45 <= n <= 600
            or any(x != "medida" for x in cam["estado"])
            or R.shape != (n, 3, 3)
            or t.shape != (n, 3)
            or f.shape != (n,)
            or np.min(f) <= 0
            or not np.isfinite(lens.f)
            or lens.f <= 0
            or not np.all(lens.c > 0)
            or not all(np.isfinite(x).all() for x in (R, t, f))
            or np.max(abs(R @ R.transpose(0, 2, 1) - np.eye(3))) > 0.001
            or np.min(np.linalg.det(R)) < 0.999
        ):
            return cam
        cls = np.asarray(bg["cls"])
        if cls.ndim != 1 or not 48 <= np.sum(cls == 0) <= 12000:
            return cam
        video, first = source
        reads = collect(video, first, n, tuple(np.rint(2 * lens.c).astype(int)))
        if reads is None:
            return cam
        base = (R, t, f * lens.f, lens.c)
        proposal = upgrade(cam, bg["tracks"][cls == 0], base, reads)
        if proposal is not cam:
            record = proposal["marcadores_cenario"]
            log(f"Câmera conferida por {record['marcadores']} marcadores independentes e fundo")
        return proposal
    except (
        ValueError,
        TypeError,
        OSError,
        AttributeError,
        IndexError,
        KeyError,
        OverflowError,
        ZeroDivisionError,
        FloatingPointError,
        cv.error,
        np.linalg.LinAlgError,
    ) as exc:
        log("Câmera original preservada · Marcadores indisponíveis · " + type(exc).__name__)
        return cam

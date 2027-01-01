"""Refine the top and right display edges from a coarse upright phone track."""
import cv2
import numpy as np


def _edge(gradient, x, center, radius, confidence=None):
    offsets = np.arange(-radius, radius + 1)
    rows = np.rint(center[:, None] + offsets).astype(int)
    valid = (rows[:, 0] >= 0) & (rows[:, -1] < gradient.shape[0]) & (x >= 0) & (x < gradient.shape[1])
    x, rows = x[valid], rows[valid]
    if len(x) < 18:
        return None
    values = gradient[rows, x[:, None]]
    if confidence is not None:
        values *= confidence[rows, x[:, None]]
    j = values.argmax(1)
    ids = np.arange(len(x))
    keep = (values.max(1) > 2) & (j > 1) & (j < 2 * radius - 1)
    if keep.sum() < 18:
        return None
    j = j[keep]
    ids = ids[keep]
    left, mid, right = (values[ids, j + i] for i in (-1, 0, 1))
    y = rows[ids, j] + .5 * (right - left) / np.maximum(2 * mid - left - right, 1e-6)
    x = x[keep]
    vx, vy, ox, oy = cv2.fitLine(np.float32(np.c_[x, y]), cv2.DIST_WELSCH, 0, .01, .01).ravel()
    if abs(vx) < .95:
        return None
    slope = vy / vx
    intercept = oy - slope * ox
    if abs(slope) > .22 or np.median(abs(y - slope*x - intercept)) > 3:
        return None
    return slope, intercept


def display_lines(gray, corners, sigma=3., confidence=None):
    """Return y=ax+b and x=cy+d, or None when either edge lacks support.

    Input is one grayscale frame and outer TL, TR, BR, BL corners in pixels.
    Only for a dark bezel and a brighter right rim. No changes to the 3D pose.
    """
    corners = np.asarray(corners, float)
    if gray.ndim != 2 or corners.shape != (4, 2) or not np.isfinite(corners).all():
        return None
    X, Y = corners[1]
    h = corners[2, 1] - Y
    if not (120 <= h <= gray.shape[0]*1.5 and 0 < X < gray.shape[1] and 0 < Y < gray.shape[0] and 1 <= sigma <= 6):
        return None
    x = np.arange(4, int(X-.086*h))
    x = x[x >= corners[0, 0] + .07*h]
    y = np.arange(int(Y+.11*h), int(Y+.34*h))
    if min(len(x), len(y)) < 18:
        return None
    left = max(0, int(min(x[0], X-.16*h))-24)
    top = max(0, int(Y)-24)
    crop = np.s_[top:int(Y+.36*h)+24, left:int(X+.12*h)+24]
    g = cv2.GaussianBlur(gray[crop].astype('f'), (0, 0), sigma)
    if confidence is not None:
        confidence = confidence[crop]
    gy, gx = np.gradient(g)
    a = _edge(gy, x-left, np.full(len(x), Y+.087*h-top), int(.042*h), confidence)
    b = _edge(gx.T, y-top, X+(y-Y)*(corners[2, 0]-X)/h-.045*h-left, int(.026*h), None if confidence is None else confidence.T)
    if a is None or b is None:
        return None
    return np.array([a[0], a[1]+top-a[0]*left, b[0], b[1]+left-b[0]*top])


def phone_evidence(gray, mask, scale):
    """Two observed lines in source pixels. Leave occluded corners unspecified."""
    if mask.shape != gray.shape or not np.isfinite(scale) or scale <= 0:
        return None
    ys = np.flatnonzero(mask.any(1))
    if len(ys) < 120 or ys[0] < 2 or ys[-1] >= len(mask)-2 or mask[:, -1].any():
        return None
    y = ys[int(len(ys)*.09):int(len(ys)*.38)]
    x = gray.shape[1]-1-mask[y, ::-1].argmax(1)
    slope, offset = np.polyfit(y, x, 1)
    h = float(ys[-1]-ys[0])
    if abs(slope) > .22 or np.median(abs(x-slope*y-offset)) > .01*h:
        return None
    right = offset+slope*ys[0]
    left = right-.49*h
    if left > gray.shape[1] or right > gray.shape[1]:
        return None
    points = [[left, ys[0]], [right, ys[0]], [right+slope*h, ys[-1]], [left+slope*h, ys[-1]]]
    lines = display_lines(gray, points)
    if lines is None:
        return None
    lines[[1, 3]] /= scale
    return lines.tolist()


def stable_lines(rows, cuts=(), scale=1.):
    """Smooth observed slopes and intersections separately within each continuous shot."""
    if len(rows) < 3:
        return rows
    from scipy.linalg import solveh_banded

    def fit(x, strength, tolerance):
        # Lower bands of strength * D.T @ D for the second difference D.
        # Accumulate overlapping rows explicitly, including the n=3 case.
        n = len(x)
        bands = np.zeros((3, n))
        diag = np.zeros(n)
        diag[:-2] += strength
        diag[1:-1] += 4 * strength
        diag[2:] += strength
        bands[1, :-2] -= 2 * strength
        bands[1, 1:-1] -= 2 * strength
        bands[2, :-2] = strength
        z = x
        for _ in range(6):
            w = 1 / np.sqrt(1 + ((z-x)/tolerance)**2)
            bands[0] = diag + w
            z = solveh_banded(bands, w*x, lower=True)
        return z

    data = np.array(rows, dtype=float)
    indices = data[:, 0]
    breaks = np.flatnonzero((np.diff(indices) != 1) | np.isin(indices[1:], list(cuts))) + 1
    for segment in np.split(data, breaks):
        if len(segment) < 3:
            continue
        a, b, c, d = segment[:, 1:].T
        x = (c*b+d)/(1-c*a)
        y = a*x+b
        u, v = fit(x, 6, 2/scale), fit(y, 6, 2/scale)
        p, q = fit(a, 65, .012), fit(c, 65, .012)
        segment[:, 1:] = np.column_stack((p, v-p*u, q, u-q*v))
    return [[int(i), *values] for i, *values in data.tolist()]

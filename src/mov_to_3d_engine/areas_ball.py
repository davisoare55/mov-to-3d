"""Closed spherical guide and position from perspective silhouette rays.

A sphere subtends a cone. Its unit tangent rays lie on one small circle on the
viewing sphere. This constrains position in radii, but not spin or absolute scale.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares


NAMES = frozenset({
    "ball", "basketball", "soccer ball", "volleyball", "tennis ball", "golf ball",
    "baseball", "softball", "ping pong ball", "table tennis ball", "bowling ball",
    "bola", "bola de basquete", "bola de futebol", "bola de tênis",
})


@dataclass
class Limb:
    axis: np.ndarray
    angle: float
    center_px: np.ndarray
    radius_px: float
    error_px: float
    quality: float
    box: np.ndarray

    @property
    def center_in_radii(self):
        return self.axis / np.sin(self.angle)


def _rays(pixels, focal, principal):
    uv = (pixels - principal) / focal
    ray = np.column_stack((uv, np.ones(len(uv))))
    return ray / np.linalg.norm(ray, axis=1, keepdims=True)


def _coverage(points, center):
    direction = points - center
    phase = np.mod(np.arctan2(direction[:, 1], direction[:, 0]), 2 * np.pi)
    bins = np.unique(np.floor(phase * 24 / (2 * np.pi)).astype(int))
    gap = np.max(np.diff(np.r_[bins, bins[0] + 24]))
    return len(bins) / 24, 1 - gap / 24


def _circle(pixels, focal, principal, box, scale):
    rays = _rays(pixels, focal, principal)
    rng = np.random.default_rng(473)
    samples = rays[rng.integers(len(rays), size=(384, 3))]
    axes = np.cross(samples[:, 1] - samples[:, 0], samples[:, 2] - samples[:, 0])
    length = np.linalg.norm(axes, axis=1)
    axes = axes[length > 1e-9] / length[length > 1e-9, None]
    axes *= np.where(axes[:, 2:3] < 0, -1.0, 1.0)
    indices = np.flatnonzero(length > 1e-9)
    if not len(axes):
        return None
    plane = np.einsum("ij,ij->i", axes, samples[indices, 0])
    angles = np.arccos(np.clip(plane, -1, 1))
    span = float(np.max(box[2:] - box[:2]))
    radius = np.tan(angles) * focal
    plausible = (angles > 0) & (angles < .55) & (radius > .32 * span) & (radius < .85 * span) & (axes[:, 2] > .6)
    axes, angles = axes[plausible], angles[plausible]
    if not len(angles):
        return None
    px = principal + focal * axes[:, :2] / axes[:, 2:3]
    close = ((px > box[:2] - .33 * span) & (px < box[2:] + .33 * span)).all(1)
    axes, angles, px = axes[close], angles[close], px[close]
    if not len(angles):
        return None
    limit = float(np.clip(.037 * span, 1.35 / scale, 3.3 / scale))
    residual = abs(np.arccos(np.clip(axes @ rays.T, -1, 1)) - angles[:, None]) * focal
    inlier = residual < limit
    counts = inlier.sum(1)
    order = np.argsort(-counts, kind="stable")[:16]
    hypotheses = []
    for i in order:
        good = inlier[i]
        if good.mean() < .46:
            continue
        occupied, span_arc = _coverage(pixels[good], px[i])
        if occupied >= .46 and span_arc >= .52:
            hypotheses.append((good.mean() * (.65 + occupied) + .18 * span_arc, int(i)))
    if not hypotheses:
        return None
    _, i = max(hypotheses)
    fit_rays = rays[residual[i] < 1.22 * limit]

    def unpack(params):
        axis = np.r_[params[:2], 1.]
        return axis / np.linalg.norm(axis), params[2]

    def miss(params, samples):
        axis, angle = unpack(params)
        return focal * (np.arccos(np.clip(samples @ axis, -1, 1)) - angle)

    guess = np.r_[axes[i, :2] / axes[i, 2], angles[i]]
    fit = least_squares(miss, guess, args=(fit_rays,), loss="cauchy", f_scale=.52 * limit, max_nfev=18)
    axis, angle = unpack(fit.x)
    center = principal + focal * axis[:2] / axis[2]
    rad = float(focal * np.tan(angle))
    if not (.32 * span < rad < .85 * span and 0 < angle < .55):
        return None
    errors = abs(miss(fit.x, rays))
    good = errors < limit
    if good.mean() < .49:
        return None
    occupied, span_arc = _coverage(pixels[good], center)
    if occupied < .50 or span_arc < .55:
        return None
    quality = good.mean() * (.65 + occupied) + .18 * span_arc
    return Limb(axis, float(angle), center, rad, float(np.median(errors[good])), float(quality), box)


def fit_mask(mask, focal, principal, scale=1.):
    """Up to three plausible components; occluder edges are outliers, never tangent evidence."""
    contours, _ = cv2.findContours(np.asarray(mask, np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    height, width = mask.shape
    candidates = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:4]:
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < 6 or cv2.contourArea(contour) < 25 or max(w, h) > .85 * max(width, height):
            continue
        points = contour[:, 0]
        # An image border is a censoring line, not a part of the sphere.
        inside = (points[:, 0] > 0) & (points[:, 0] < width - 1) & (points[:, 1] > 0) & (points[:, 1] < height - 1)
        points = points[inside]
        if len(points) < 18:
            continue
        points = points[np.linspace(0, len(points) - 1, min(176, len(points))).astype(int)]
        pixels = (points + .5) / scale - .5
        box = (np.array([x, y, x + w, y + h], float) + .5) / scale - .5
        fit = _circle(pixels, focal, principal, box, scale)
        if fit and cv2.contourArea(contour) >= .24 * np.pi * (fit.radius_px * scale) ** 2:
            candidates.append(fit)
    return sorted(candidates, key=lambda fit: fit.quality, reverse=True)


def _select(candidates, zoom, shots):
    """Prefer coherent components and reject an isolated large jump supported only by the mask."""
    result = []
    previous = []
    for i, fits in enumerate(candidates):
        if i == 0 or shots[i] != shots[i - 1]:
            previous = []
        if previous and i - previous[-1][0] > 3:
            previous = []
        if fits and previous:
            frame, old = previous[-1]
            speed = np.zeros(2)
            if len(previous) == 2:
                earlier, start = previous[0]
                speed = (old.center_px - start.center_px) / (frame - earlier)
            predicted = old.center_px + speed * (i - frame)
            expected = old.radius_px * zoom[i] / zoom[frame]
            choice = max(fits, key=lambda new: new.quality
                         - .34 * min(3, np.linalg.norm(new.center_px - predicted) / (expected * (i - frame)))
                         - .85 * abs(np.log(new.radius_px / expected)))
        else:
            choice = fits[0] if fits else None
        result.append(choice)
        if choice:
            previous = (previous + [(i, choice)])[-2:]
    for i in range(1, len(result) - 1):
        before, here, after = result[i - 1:i + 2]
        if not (before and here and after and shots[i - 1] == shots[i] == shots[i + 1]):
            continue
        typical = np.sqrt(before.radius_px * after.radius_px)
        smooth = np.linalg.norm(before.center_px - after.center_px) < 4 * typical
        jump = np.linalg.norm(here.center_px - .5 * (before.center_px + after.center_px))
        radius_ratio = here.radius_px / typical
        if smooth and (jump > 2.15 * typical or not .60 < radius_ratio < 1.66):
            result[i] = None
    return result


def _radius(fits, depth, principal, zoom):
    if depth is not None:
        estimates = []
        for j, frame in enumerate(depth.f):
            fit = fits[frame]
            if fit is None:
                continue
            q = principal + (fit.center_px - principal) / zoom[frame]
            d = float(np.asarray(depth.raw(j, q[None]))[0]) * depth.scale[j]
            near_z = fit.center_in_radii[2] - fit.axis[2]
            if np.isfinite(d) and d > 0 and near_z > 0:
                estimates.append(d / near_z)
        if estimates:
            return float(np.median(estimates)), "profundidade_estimada"
    median_z = np.median([fit.center_in_radii[2] for fit in fits if fit is not None])
    return 1 / float(median_z), "escala_relativa"


def sphere(radius, longitude=20, latitude=12):
    """Vertices and outward triangles with shared poles and wrap-around indices."""
    vertices = [[0., 0., 1.]]
    for k in range(1, latitude):
        theta = np.pi * k / latitude
        for j in range(longitude):
            phi = 2 * np.pi * j / longitude
            vertices.append([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
    vertices.append([0., 0., -1.])
    faces = []
    last = len(vertices) - 1
    for j in range(longitude):
        nxt = (j + 1) % longitude
        faces.append([0, 1 + j, 1 + nxt])
        for k in range(latitude - 2):
            a, b = 1 + k * longitude + j, 1 + k * longitude + nxt
            faces.extend(([a, a + longitude, b], [b, a + longitude, b + longitude]))
        faces.append([last, last - longitude + nxt, last - longitude + j])
    return np.asarray(vertices) * radius, faces


def solve_ball(row, lens, depth=None, camera=None):
    """Return camera-space sphere pose, with conservative visibility and no measured rotation."""
    if row["nome"] not in NAMES or "m" not in row:
        return None
    masks = row["m"]
    n = len(masks)
    have = np.asarray(row.get("tem", np.ones(n, bool)), bool)
    zoom = np.asarray(row.get("zoom", np.ones(n)), float)
    shots = lens.shots(n)
    scale = float(row["escala"])
    fits = _select([fit_mask(mask, lens.f * zoom[i], lens.c, scale) if have[i] else []
                    for i, mask in enumerate(masks)], zoom, shots)
    observed = np.flatnonzero([fit is not None for fit in fits])
    if len(observed) < min(n, 3) or not len(observed):
        return None
    radius, scale_status = _radius(fits, depth, lens.c, zoom)
    centers = np.zeros((n, 3))
    centers[observed] = np.array([fits[i].center_in_radii for i in observed]) * radius
    rotations = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
    world_rotation = np.asarray((camera or {}).get("R", ()))
    if world_rotation.shape == rotations.shape and np.isfinite(world_rotation).all():
        rotations[:] = world_rotation  # arbitrary world axes, not a measurement of spin
    states = np.full(n, "ausente", dtype=object)
    states[observed] = "detectada"
    for a, b in zip(observed[:-1], observed[1:]):
        if not (1 < b - a <= 4 and shots[a] == shots[b]):
            continue
        first, last = fits[a], fits[b]
        if np.linalg.norm(last.center_px - first.center_px) > (b - a) * 1.3 * max(first.radius_px, last.radius_px):
            continue
        weight = np.arange(1, b - a)[:, None] / (b - a)
        centers[a + 1:b] = (1 - weight) * centers[a] + weight * centers[b]
        states[a + 1:b] = "estimada"
    boxes = np.asarray([[i, *(lens.c + (fits[i].box.reshape(2, 2) - lens.c) / zoom[i]).ravel()] for i in observed])
    points, faces = sphere(radius)
    errors = [None if q is None else q.error_px / zoom[i] for i, q in enumerate(fits)]
    return dict(movimento="rigido", forma_rigida="esfera", centro=centers, t=centers.copy(), R=rotations, pontos=points,
                caixas=boxes, estado=states.tolist(), origem_rotacao=["indeterminada"] * n, erro_px=errors,
                geometria=dict(vertices=points, faces=faces, metodo="esfera_cone_tangente", estimada=True, raio=radius,
                               escala=scale_status, quadros_ajustados=observed.tolist(),
                               quadros_interpolados=np.flatnonzero(states == "estimada").tolist()))

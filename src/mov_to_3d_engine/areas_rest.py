"""Sólidos redondos parados no apoio, medidos nos recortes de muitas vistas.

Os pontos seguidos numa garrafa se misturam com o que passa na frente dela. O volume que nasce
deles herda a mistura. Aqui um só sólido de revolução, de pé no mundo, explica todos os recortes.
O que outro objeto encobre não conta. Metade das vistas ajusta e a outra metade decide.
"""
from pathlib import Path

import cv2
import numpy as np

RINGS = {"bottle": 6, "vase": 6, "wine glass": 6, "jar": 5, "cup": 3, "glass": 3, "mug": 3}
SIDES = 24


def _area(mask):
    return int(np.count_nonzero(mask))


class _Views:
    """Recortes reduzidos do objeto e do que pode estar na frente dele."""

    def __init__(self, data, cache):
        self.cache, self.size, self.bits = Path(cache), data["tamanho"], {}
        for key, a in data["areas"].items():
            q = a.get("recorte")
            if not q:
                continue
            with np.load(self.cache / Path(q["arquivo"]).name, allow_pickle=False) as z:
                self.bits[key] = z[q["parte"]], q["lados"]

    def mask(self, key, i):
        bits, (w, h) = self.bits[key]
        full = np.unpackbits(bits[i], count=w * h).reshape(h, w)
        k = 640 / max(w, h)
        return cv2.resize(full, (round(w * k), round(h * k)), interpolation=cv2.INTER_NEAREST) if k < 1 else full

    def front(self, key, i, shape):
        cover = np.zeros(shape, np.uint8)
        for other, (bits, _) in self.bits.items():
            if other != key and i < len(bits) and bits[i].any():
                m = self.mask(other, i)
                if m.shape == shape:
                    cover |= m
        return cv2.dilate(cover, np.ones((5, 5), np.uint8))


def _draw(points, faces_of, pose, scale, shape):
    C, R, f, c = pose
    q = (points - C) @ R
    if not np.isfinite(q).all() or q[:, 2].min() <= 1e-6:
        return None
    uv = (q[:, :2] / q[:, 2:] * f + c) * scale
    if abs(uv).max() > 1e5:
        return None
    image, uv = np.zeros(shape, np.uint8), np.rint(uv).astype(np.int32)
    for ids in faces_of:
        cv2.fillConvexPoly(image, cv2.convexHull(uv[list(ids)]), 1)
    return image


def _match(image, mask, cover):
    if image is None:
        return 0.
    clear = cover == 0
    drawn, seen = image.astype(bool) & clear, mask.astype(bool) & clear
    return _area(drawn & seen) / max(1, _area(drawn | seen))


def _sample(ids, n):
    return ids[np.linspace(0, len(ids) - 1, min(n, len(ids))).astype(int)]


def _fit(key, a, views, down, poses):
    from scipy.optimize import minimize
    from areas_static import _meet

    C, R, f, c = poses
    bits, (w, _) = views.bits[key]
    if len(bits) != len(C):
        return None
    masks = {int(i): views.mask(key, i) for i in np.flatnonzero(bits.any(1))}
    masks = {i: m for i, m in masks.items() if _area(m) > 150}
    ids = np.array(sorted(masks), int)
    if len(ids) < 48:
        return None
    shape = masks[ids[0]].shape
    scale = shape[1] / views.size[0]
    covers = {i: views.front(key, i, shape) for i in masks}
    train, test = ids[::2], ids[1::2]
    box = {i: cv2.boundingRect(masks[i]) for i in train}

    def hidden(i):
        x, y, bw, bh = box[i]
        if x <= 2 or y <= 2 or x + bw >= shape[1] - 2 or y + bh >= shape[0] - 2:
            return 1.
        rim = cv2.dilate(masks[i], np.ones((9, 9), np.uint8)) & (1 - masks[i])
        return _area(rim & covers[i]) / max(1, _area(rim))

    order = np.array([hidden(i) for i in train])
    whole = train[np.argsort(order, kind="stable")[:16]][:int((order < .5).sum())]
    if len(whole) < 6:
        return None
    middle = np.array([[box[i][0] + box[i][2] / 2, box[i][1] + box[i][3] / 2] for i in whole]) / scale
    rays = np.c_[(middle - c) / f[whole, None], np.ones(len(whole))]
    met = _meet(C[whole], (R[whole] @ rays[..., None])[..., 0])
    if met is None or met[1] < 1 or not np.isfinite(met[0]).all():
        return None
    i = whole[0]
    z = ((met[0] - C[i]) @ R[i])[2]
    if z <= 0:
        return None
    height, radius = box[i][3] / scale * z / f[i], box[i][2] / scale * z / f[i] / 2
    side = np.cross(down, np.eye(3)[np.argmin(abs(down))])
    side /= np.linalg.norm(side)
    angle = np.arange(SIDES) * 2 * np.pi / SIDES
    circle = np.cos(angle)[:, None] * side + np.sin(angle)[:, None] * np.cross(side, down)
    levels = np.linspace(0, 1, RINGS[a["nome"]])
    bands = [np.arange(2 * SIDES) + k * SIDES for k in range(len(levels) - 1)]

    def solid(x):
        rings = np.exp(x[4:])[:, None, None] * circle + (levels * np.exp(x[3]))[:, None, None] * down
        return rings.reshape(-1, 3) + x[:3]

    def score(points, i, parts=bands):
        return _match(_draw(points, parts, (C[i], R[i], f[i], c), scale, shape), masks[i], covers[i])

    pick = np.union1d(_sample(train, 14), whole[:4])
    start = np.r_[met[0] - down * height / 2, np.log(height), np.full(len(levels), np.log(radius))]
    reach = np.r_[np.full(3, height * .6), .7, np.full(len(levels), 1.2)]
    x = start
    for _ in range(2):
        x = minimize(lambda q: 1 - np.mean([score(solid(q), i) for i in pick]), x, method="Powell",
                     bounds=list(zip(start - reach, start + reach)),
                     options=dict(maxfev=900, xtol=.002, ftol=1e-4)).x
    V = solid(x)
    return V, test, score


def _previous(a, i, poses, base):
    """O volume que seria desenhado hoje neste quadro, em coordenadas do mundo."""
    C, R, f, _ = poses
    g = a["geometria"]
    locks = g.get("fixos") or []
    if locks:
        return np.asarray(locks[0]["vertices"], float)
    r, t = np.asarray(g.get("R", a["R"])[i], float), np.asarray(g.get("t", a["t"])[i], float)
    q = (np.asarray(g["vertices"], float) @ r.T + t) * [1, 1, f[i] / base]
    return q @ R[i].T + C[i]


def refine_resting_solids(data, cache):
    """Troca o volume só quando o sólido parado vence em vistas que não participaram do ajuste."""
    from areas_place import _rings_faces

    world = data.get("mundo") or {}
    if not cache or data.get("cortes") or len(world.get("alinhamento") or []) != 1:
        return
    ground = world["alinhamento"][0]
    if ground.get("estado") != "automatico" or ground.get("rotacao") is None or len(set(world["tomada"])) != 1:
        return
    chosen = []
    for key, a in data["areas"].items():
        rows = a.get("fixo") or []
        if (a.get("nome") in RINGS and a.get("tipo") == "objeto" and a.get("movimento") == "rigido"
                and a.get("recorte") and a.get("geometria") and not a.get("inicio") and "ancoras_locais" not in a
                and len(rows) == 1 and not rows[0].get("forcado") and rows[0].get("movel_desde") is None):
            chosen.append(key)
    if not chosen:
        return
    down = np.asarray(ground["rotacao"], float)[1]
    poses = tuple(np.asarray(world[k], float) for k in ("origem_camera", "rotacao_camera", "focal_px", "centro_px"))
    C, R = poses[:2]
    try:
        views = _Views(data, cache)
    except (OSError, ValueError, KeyError):
        return
    for key in chosen:
        a = data["areas"][key]
        try:
            fitted = _fit(key, a, views, down / np.linalg.norm(down), poses)
            if fitted is None:
                continue
            V, test, score = fitted
            after = np.array([score(V, i) for i in test])
            before = np.array([score(_previous(a, i, poses, data["focal_px"]), i, a["geometria"]["faces"]) for i in test])
        except (ValueError, KeyError, IndexError, TypeError, cv2.error, np.linalg.LinAlgError):
            continue
        # Uma saída do apoio aparece como vistas seguidas sem encaixe.
        lost = np.convolve(after < .5, np.ones(4), "valid").max(initial=0) >= 4
        if (lost or np.median(after) < .80 or np.percentile(after, 10) < .65
                or np.mean(after - before) < .03 or np.percentile(after, 10) < np.percentile(before, 10)):
            continue
        origin = V.mean(0)
        local = V - origin
        center = ((origin - C)[:, None] @ R)[:, 0]
        center[:, 2] *= data["focal_px"] / poses[2]
        turn = R.transpose(0, 2, 1).copy()
        turn[:, 2] *= (data["focal_px"] / poses[2])[:, None]
        states = ["ausente" if s == "ausente" else "estimada" for s in a["estado"]]
        far = a.get("distancia_camera")
        if far:
            reach = [None if s == "ausente" else float(d) for s, d in zip(states, np.linalg.norm(origin - C, axis=1))]
            first = next((i for i, v in enumerate(far["relativa"]) if v is not None and reach[i]), None)
            far.update(valor=reach, relativa=[v / reach[first] if v is not None and first is not None else None for v in reach])
        if "centro" in (a.get("mundo") or {}):
            a["mundo"]["centro"] = [origin.tolist()] * len(states)
        for name in ("origem_rotacao", "ajuste_cenario", "teste_rigido_px"):
            a.pop(name, None)
        a.update(pontos=local.tolist(), vertices=local.tolist(), estado=states, erro_px=[None] * len(states),
                 centro=center.tolist(), R=turn.tolist(), t=center.tolist(),
                 fixo=[dict(tomada=int(world["tomada"][0]), estado="fixo", vertices=V.tolist(), ancorado=True,
                            quadros_teste=len(test), motivo="sólido parado conferido em vistas separadas")],
                 geometria=dict(vertices=local.tolist(), faces=[list(map(int, x)) for x in _rings_faces(local, SIDES)],
                                metodo="revolucao_multivista", estimada=True,
                                conferencia_vistas=dict(verificadas=len(test), antes=round(float(np.median(before)), 3),
                                                        depois=round(float(np.median(after)), 3)),
                                fixos=[dict(tomada=int(world["tomada"][0]), vertices=V.tolist(), quadros_fora=[])]))

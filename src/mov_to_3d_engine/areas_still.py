"""Celular, notebook e outros sólidos parados: uma só pose e uma só forma para todas as vistas da tomada.

A pose fixa nasce das vistas onde ele aparece melhor. Aqui ela é resolvida contra os recortes do trecho
inteiro. Metade das vistas ajusta, a outra metade decide se o resultado entra.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from areas_rest import _area, _draw, _match, _sample, _Views
from areas_held import HANDS

TRAIN = 28          # vistas usadas no ajuste


def _box(p, wide, long, thick):
    """Placa de 8 pontos com largura, comprimento e espessura em fator, a partir do primeiro lado (0-1)."""
    a, b, c = (p[1] + p[2] - p[0] - p[3]) / 2, (p[0] + p[1] - p[3] - p[2]) / 2, (p[4:].mean(0) - p[:4].mean(0))
    m = (p[2] + p[3]) / 2
    top = np.array([m + s * a * wide / 2 + r * b * long for s, r in ((-1, 1), (1, 1), (1, 0), (-1, 0))])
    return np.concatenate([top, top + c * thick])


def _turned(p, pivot, turn):
    return (p - pivot) @ cv2.Rodrigues(np.asarray(turn, float))[0].T + pivot


def _shape(V, x):
    """x: giro (3), andar (3, em tamanhos), largura, base; no notebook também tampa e dobradiça."""
    size, mid = np.linalg.norm(np.ptp(V, 0)), V.mean(0)
    if len(V) == 16:
        base = _box(V[:8], np.exp(x[6]), np.exp(x[7]), 1)
        lid = V[8:][[2, 3, 0, 1, 6, 7, 4, 5]]                # primeiro lado em cima, 2-3 na dobradiça
        lid = _box(lid, np.exp(x[6]), np.exp(x[8]), 1)
        hinge = lid[2] - lid[3]
        lid = _turned(lid, (lid[2] + lid[3]) / 2, hinge / np.linalg.norm(hinge) * x[9])
        out = np.concatenate([base, lid[[2, 3, 0, 1, 6, 7, 4, 5]]])
    else:
        out = _box(V, np.exp(x[6]), np.exp(x[7]), 1)
    return _turned(out, mid, x[:3]) + x[3:6] * size


def refine_still(data, cache, mesh_path=None, log=print):
    from scipy.optimize import minimize
    world = data.get("mundo") or {}
    if not cache or len(set(world.get("tomada") or [])) != 1:
        return
    chosen = []
    for key, a in data["areas"].items():
        g, fixed = a.get("geometria") or {}, a.get("fixo") or []
        if (a.get("tipo") == "objeto" and a.get("recorte") and not a.get("inicio") and g.get("metodo") == "modelo_cenario"
                and len(fixed) == 1 and fixed[0].get("estado") == "fixo" and not fixed[0].get("forcado")
                and "movel_desde" not in fixed[0] and len(g.get("fixos") or []) == 1
                and np.shape(fixed[0].get("vertices")) in ((8, 3), (16, 3))
                and np.shape(g["vertices"]) == np.shape(fixed[0]["vertices"]) == np.shape(g["fixos"][0]["vertices"])):
            chosen.append(key)
    if not chosen:
        return
    try:
        views = _Views(data, cache)
    except (OSError, ValueError, KeyError):
        return
    C, R, f, c = (np.asarray(world[k], float) for k in ("origem_camera", "rotacao_camera", "focal_px", "centro_px"))
    prints = {}
    if mesh_path and Path(mesh_path).is_file():
        from areas_body import skin
        try:
            with np.load(mesh_path, allow_pickle=False) as z:
                z = dict(z)
                own = np.asarray(skin(z).argmax(1)).ravel()
                hand = np.flatnonzero(np.isin(own, [*HANDS[0], *HANDS[1]]))
                prints = {int(t): p for t, p in zip(z["linhas"][:, 0], z["malha"][:, hand])}
        except (OSError, ValueError, KeyError, RuntimeError):
            prints = {}

    def settle(key):
        a = data["areas"][key]
        g, V = a["geometria"], np.asarray(a["fixo"][0]["vertices"], float)
        faces, bits = [list(q) for q in g["faces"]], views.bits[key][0]
        if len(bits) != len(C):
            return
        masks = {int(i): views.mask(key, i) for i in np.flatnonzero(bits.any(1))}
        masks = {i: m for i, m in masks.items() if _area(m) > 300}
        ids = np.array(sorted(masks), int)
        if len(ids) < 40:
            return
        shape = masks[ids[0]].shape
        scale, covers = shape[1] / views.size[0], {}
        for i in ids:
            cover = views.front(key, i, shape)
            if i in prints:
                q = prints[i].astype(float)
                q = q[q[:, 2] > 1e-6]
                uv = np.rint((q[:, :2] / q[:, 2:] * f[i] + c) * scale).astype(int)
                uv = uv[((uv >= 0) & (uv < shape[::-1])).all(1)]
                mark = np.zeros(shape, np.uint8)
                mark[uv[:, 1], uv[:, 0]] = 1
                cover |= cv2.dilate(mark, np.ones((9, 9), np.uint8))
            covers[i] = cover & (1 - masks[i])
        train, test = _sample(ids[::2], TRAIN), _sample(ids[1::2], 80)

        def score(points, i):
            return _match(_draw(points, faces, (C[i], R[i], f[i], c), scale, shape), masks[i], covers[i])

        many = 10 if len(V) == 16 else 8
        reach = np.r_[[.35] * 3, [.35] * 3, [.35] * (many - 6)]
        weight = np.r_[[.02] * 3, [0] * 3, [.02] * (many - 6)]

        def loss(x):
            miss = 1 - np.array([score(_shape(V, x), i) for i in train])
            return miss.mean() + .5 * np.sort(miss)[-len(miss) // 4:].mean() + weight @ (x / reach) ** 2

        x = np.zeros(many)
        for step in (.02, .01, .004, .002):            # primeiro o grosso, depois o fino
            x = minimize(loss, x, method="Powell", bounds=list(zip(-reach, reach)),
                         options=dict(maxfev=1500, xtol=step, ftol=1e-4)).x
        new = _shape(V, x)
        old_fit, new_fit = (np.array([score(p, i) for i in test]) for p in (V, new))
        kept = new_fit.mean() > old_fit.mean() + .005 and np.quantile(new_fit, .1) >= np.quantile(old_fit, .1) - .01
        log(f"{key}: pose parada {'resolvida em todas as vistas' if kept else 'mantida'}, recorte de "
            f"{old_fit.mean():.2f} para {new_fit.mean():.2f}, piores vistas de {np.quantile(old_fit, .1):.2f} para {np.quantile(new_fit, .1):.2f}")
        if not kept:
            return
        for row in (a["fixo"][0], g["fixos"][0]):
            row["vertices"] = new.tolist()
        if a.get("vertices") is not None and np.shape(a["vertices"]) == new.shape:
            a["vertices"] = (new - new.mean(0)).tolist()
        g["vertices"] = (new - new.mean(0)).tolist()
        a["pose_parada"] = dict(antes=round(float(old_fit.mean()), 3), depois=round(float(new_fit.mean()), 3), vistas=len(test))

    with ThreadPoolExecutor(min(4, len(chosen))) as pool:
        list(pool.map(settle, chosen))

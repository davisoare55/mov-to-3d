"""Leva cada área à mesma distância da câmera que a prévia mostra. Só NumPy: serve ao Blender e ao After.

O resultado bruto guarda cada camada na sua própria escala; o ajuste vem em ajuste_cenario (por tomada),
fator_apoio (por quadro) e fixo (preso ao cenário). Aqui tudo vira coordenada local da câmera já corrigida.
"""
import copy

import numpy as np


def _fit(model, target):
    """Rotação, escala e posição que levam o modelo ao alvo."""
    a, b = model - model.mean(0), target - target.mean(0)
    u, s, vt = np.linalg.svd(b.T @ a)
    d = np.diag([1, 1, np.sign(np.linalg.det(u @ vt)) or 1])
    r = u @ d @ vt
    k = float((s * np.diag(d)).sum() / max((a * a).sum(), 1e-12))
    return r, k, target.mean(0) - k * r @ model.mean(0)


def place(data):
    data = copy.deepcopy(data)
    world, base = data.get("mundo"), data["focal_px"]
    if not world:
        return data
    cam, origin = np.asarray(world["rotacao_camera"], float), np.asarray(world["origem_camera"], float)
    zoom, shot = np.asarray(world["focal_px"], float) / base, np.asarray(world["tomada"])

    def back(points, i):
        """Ponto do mundo para o espaço local do quadro i."""
        q = (np.asarray(points, float) - origin[i]) @ cam[i]
        q[..., 2] /= zoom[i]
        return q

    for a in data["areas"].values():
        state = a.get("estado")
        if a["tipo"] in ("camera", "cenario") or not state:
            continue
        first, m = a.get("inicio") or 0, len(state)
        at = np.clip(np.arange(m) + first, 0, len(shot) - 1)
        k = np.ones(m)
        for row in a.get("ajuste_cenario") or []:
            if row.get("aplicado"):
                k[shot[at] == row["tomada"]] = row["fator"]
        foot = np.asarray(a.get("fator_apoio") or [], float)[:m]
        k[:len(foot)] *= foot
        rigid = a["tipo"] != "ponto" and "R" in a and "t" in a
        for name in ("pontos3d", "pontos_vivos", "centro", "t"):
            if a.get(name) is None:
                continue
            a[name] = [None if p is None else (np.asarray(p, float) * s).tolist() for p, s in zip(a[name], k)]
        if rigid:
            a["tamanho_quadro"] = k.tolist()
        model = np.asarray(a.get("vertices") or a.get("pontos") or [], float) if rigid else None
        for row in a.get("fixo") or []:
            v = row.get("vertices")
            if row.get("estado") != "fixo" or not v:
                continue
            v, last = np.asarray(v, float), row.get("movel_desde")
            fit = _fit(model, v) if rigid and len(model) == len(v) and len(v) > 2 else None
            for j in np.flatnonzero((shot[at] == row["tomada"]) & (at < (np.inf if last is None else last))):
                if state[j] == "ausente":
                    continue
                i = at[j]
                local = back(v, i)
                if rigid:
                    if fit:
                        a["R"][j], a["tamanho_quadro"][j] = (cam[i].T @ fit[0]).tolist(), fit[1]
                        a["t"][j] = back(fit[2], i).tolist()
                    else:
                        now = (np.asarray(a["R"][j]) @ model.mean(0)) * a["tamanho_quadro"][j]
                        a["t"][j] = (local.mean(0) - now).tolist()
                for name in ("pontos3d", "pontos_vivos"):
                    p = a.get(name)
                    if p is None or p[j] is None:
                        continue
                    p, one = np.asarray(p[j], float), np.ndim(p[j]) == 1
                    a[name][j] = (local.mean(0) if one else local if p.shape == local.shape
                                  else p + np.median(local, 0) - np.median(p, 0)).tolist()
                if a.get("centro") is not None:
                    a["centro"][j] = local.mean(0).tolist()
    return data

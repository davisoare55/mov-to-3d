"""Desfaz o zoom da lente antes de medir as coisas da cena.

As contas de pose usam uma lente de focal constante. Quando a lente aproxima, a imagem cresce sem
nada ter chegado perto, e um objeto parado pareceria vir na direção da câmera e se achatar. Aqui cada
quadro volta ao tamanho que teria sem zoom, a pose sai certa, e só então ela vai para o
contrato do resultado: z local dividido pelo zoom, que `areas_space` devolve ao mundo.
"""
import copy
import numpy as np


def moves(camera, least=.02):
    return bool(camera) and np.ptp(np.log(np.asarray(camera["zoom"], float))) > least


def flat(uv, zoom, c):
    """uv (..., T, 2) ou (T, P, 2+) nas coordenadas de focal constante."""
    return (uv - c) / zoom + c


def flat_data(data, zoom, c):
    out = dict(data)
    z = np.asarray(zoom, float)
    if "tracks" in out:
        out["tracks"] = flat(out["tracks"], z[None, :, None], c).astype(np.float32)
    def face(a):
        a = np.array(a, float)
        a[..., :2] = flat(a[..., :2], z[:, None, None], c)
        a[..., 2:] /= z[:, None, None]
        return a
    for k in ("face", "body"):
        if k in out:
            out[k] = face(out[k])
    for k in ("faces_extra", "bodies_extra"):
        if k in out:
            out[k] = [face(a) for a in out[k]]
    if "hands" in out:
        out["hands"] = flat(np.array(out["hands"], float), z[None, :, None, None], c)
    return out


def flat_rows(rows, zoom, c):
    z = np.asarray(zoom, float)
    out = []
    for r in rows:
        s = np.array(r["medidas"], float)       # área, centro, caixa
        s[:, 0] /= z**2
        s[:, 1:3] = flat(s[:, 1:3], z[:, None], c)
        s[:, 3:5] = flat(s[:, 3:5], z[:, None], c)
        s[:, 5:7] = flat(s[:, 5:7], z[:, None], c)
        out.append(dict(r, trilhas=flat(r["trilhas"], z[None, :, None], c).astype(np.float32), medidas=s, zoom=z))
    return out


def flat_depth(depth, camera, zoom, lens, O):
    """(profundidade para as contas sem zoom, profundidade para as etapas que usam o contrato).

    A escala de cada quadro-chave é refeita pela câmera: o leitor não sabe que a lente mudou.
    """
    if depth is None:
        return None, None
    a, b = copy.copy(depth), copy.copy(depth)
    a.scale, b.scale = depth.scale.copy(), depth.scale.copy()
    z = np.asarray(zoom, float)
    if "t" in camera:
        for i, f in enumerate(depth.f):
            q = np.isfinite(O[:, f, 0]) & np.isfinite(camera["X"][:, 0]) & (camera["d"][:, f] < 3)
            if q.sum() >= 20:
                real = (camera["X"][q] @ camera["R"][f].T + camera["t"][f])[:, 2]
                read = depth.raw(i, O[q, f])
                k = (real > 0) & (read > 0)
                if k.sum() >= 20:
                    a.scale[i] = np.median(real[k] / read[k])
    a.zoom = z[depth.f]
    b.scale = a.scale / z[depth.f]
    return a, b


def to_contract(area, zoom, center):
    """Pose verdadeira para o contrato do resultado, em que o zoom mora no eixo z local."""
    if area["tipo"] in ("camera", "cenario"):
        return area
    start = int(area.get("inicio", 0))
    z = np.asarray(zoom, float)[start:start + len(area["estado"])]
    out = dict(area)
    # Caixas de flat_rows são esparsas. O primeiro campo indica o quadro, não o índice da linha.
    if "recorte" in area and len(area.get("caixas", [])):
        boxes = np.array(area["caixas"], float, copy=True)
        factor = np.asarray(zoom, float)[boxes[:, 0].astype(int), None]
        for col in (1, 3):
            boxes[:, col:col+2] = center + (boxes[:, col:col+2] - center) * factor
        out["caixas"] = boxes
    if "R" in out:
        out["R"] = np.array(out["R"], float)
        out["R"][:, 2] /= z[:, None]
    for k in ("t", "centro"):
        if k in out:
            out[k] = np.array(out[k], float)
            out[k][:, 2] /= z
    for k in ("pontos3d", "pontos_vivos"):
        if k in out:
            p = np.array(out[k], float)
            p[..., 2] /= z if p.ndim == 2 else z[:, None]
            out[k] = p
    if "erro_px" in out:
        out["erro_px"] = [None if e is None else float(e * k) for e, k in zip(out["erro_px"], z)]
    if "pontos2d" in out:       # de volta aos pixels do vídeo
        uv = np.asarray(out["pontos2d"], float)
        out["pontos2d"] = center + (uv - center) * z.reshape((-1,) + (1,) * (uv.ndim - 1))
    if "normal" in out:
        out["normal"] = np.array(out["normal"], float)
        out["normal"][:, 2] *= z
    return out

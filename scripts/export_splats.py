"""Lê o Gaussian 4D (TA4D0002) e o prepara para o Blender (.npz, nativo)."""
import hashlib, json, struct
import numpy as np

SH = .28209479

def read(path, result, n):
    raw = path.read_bytes()
    if raw[:8] != b"TA4D0002" or raw[8:40] != hashlib.sha256(result.read_bytes()).digest() or struct.unpack("<I", raw[40:44])[0] != n:
        raise ValueError("Os gaussianos não são deste resultado. Gere a prévia 4D de novo.")
    index = np.frombuffer(raw, "<u4", n * 4, 44).reshape(n, 4).astype(int)
    return index, np.frombuffer(raw, "<f4", offset=44 + 16 * n).reshape(-1, 19)

def shots(index):
    """(primeiro, fim, fixos, móveis) de cada tomada."""
    cut = np.r_[0, np.flatnonzero(np.any(np.diff(index[:, :2], axis=0) != 0, 1)) + 1, len(index)]
    for a, b in zip(cut[:-1], cut[1:]):
        live = index[a:b][index[a:b, 3] > 0]
        lo, hi = (live[:, 2].min(), (live[:, 2] + live[:, 3]).max()) if len(live) else (0, 0)
        yield int(a), int(b), slice(index[a, 0], index[a, 0] + index[a, 1]), slice(lo, hi)

def shape(rows):
    """Covariância para tamanho e rotação (colunas = eixos)."""
    c = rows[:, [3, 4, 5, 4, 6, 7, 5, 7, 8]].astype(float).reshape(-1, 3, 3)
    size, axes = np.linalg.eigh(c)
    axes[np.linalg.det(axes) < 0, :, 0] *= -1
    return np.sqrt(np.maximum(size, 1e-14)), axes

def clean(rows):
    return rows[np.isfinite(rows).all(1) & (rows[:, 12] > .02)]

def npz(path, index, rows):
    """Nuvens prontas para o Blender: nome, quadros e atributos."""
    from scipy.spatial.transform import Rotation
    out, names = {}, []
    for a, b, still, live in shots(index):
        f, m = clean(rows[still]), clean(rows[live])
        for label, r in (("Cenário", f[f[:, 13] >= 0]), ("Cenário completado", f[f[:, 13] < 0]), ("Movimento", m)):
            if not len(r):
                continue
            size, axes = shape(r)
            k = len(names)
            names.append([label, a, b])
            out[f"p{k}"], out[f"s{k}"] = r[:, :3], size.astype("f4")
            out[f"r{k}"] = Rotation.from_matrix(axes).as_quat()[:, [3, 0, 1, 2]].astype("f4")
            out[f"c{k}"] = np.c_[(r[:, 9:12] - .5) / SH, r[:, 12].clip(0, 1)].astype("f4")
            if label == "Movimento":
                out[f"t{k}"], out[f"v{k}"] = r[:, 14:16], r[:, 16:19]
    np.savez(path, nomes=json.dumps(names), **out)
    return sum(len(out[f"p{k}"]) for k in range(len(names)))

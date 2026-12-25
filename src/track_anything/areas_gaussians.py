"""Protótipo de gaussians 4D a partir do próprio vídeo e do resultado das áreas.

Uso: python areas_gaussians.py video.mp4 areas.json pasta_de_saida
Dois conjuntos separados:
  estatico.ply    cenário, uma única posição no mundo durante todo o trecho (formato 3DGS comum)
  dinamico.npz    pessoas; a mesma linha é o mesmo gaussian em todos os quadros, com posição e rotação por quadro
  manifesto.json  o que foi observado, o que é estimado e o erro contra o vídeo
Partes que nenhum quadro mostrou ficam vazias. A profundidade é sempre estimada por modelo.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
WIDTH = 640
WORKERS = os.cpu_count() or 4   # todos os núcleos; a ordem dos resultados não muda
ABSENT, SEEN, GUESSED = 0, 1, 2      # ausente, observado, estimado


class Camera:
    """Câmera resolvida pelo motor, na largura de trabalho."""

    def __init__(self, result, w, h):
        m = result["mundo"]
        self.R, self.C = np.asarray(m["rotacao_camera"], float), np.asarray(m["origem_camera"], float)
        self.f = np.asarray(m["focal_px"], float) * w / result["tamanho"][0]
        self.w, self.h, self.c = w, h, np.array([w, h]) / 2

    def to_camera(self, P, t):
        return (P - self.C[t]) @ self.R[t]

    def project(self, P, t):
        q = self.to_camera(P, t)
        z = np.where(q[:, 2] > 1e-6, q[:, 2], np.nan)
        return q[:, :2] / z[:, None] * self.f[t] + self.c, z

    def lift(self, uv, z, t):
        ray = np.column_stack(((uv - self.c) / self.f[t], np.ones(len(uv))))
        return ray * np.asarray(z)[:, None] @ self.R[t].T + self.C[t]


def quaternion(R):
    """Matrizes (N,3,3) para wxyz."""
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(R).as_quat()[:, [3, 0, 1, 2]]
    return q * np.where(q[:, :1] < 0, -1, 1)


def matrix(q):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(np.asarray(q)[:, [1, 2, 3, 0]]).as_matrix()


def _splat(cam, t, xyz, R, scale, opacity):
    """Pixels tocados por cada gaussian: quem, onde, com que opacidade e a distância de todos."""
    W, H = cam.w, cam.h
    q = cam.to_camera(xyz, t)
    z = q[:, 2]
    k = np.flatnonzero(np.isfinite(z) & (z > 1e-4))
    uv = q[k, :2] / z[k, None] * cam.f[t] + cam.c
    inside = ((uv > -8) & (uv < [W + 8, H + 8])).all(1)
    k, uv = k[inside], uv[inside]
    J = np.zeros((len(k), 2, 3))
    J[:, 0, 0] = J[:, 1, 1] = cam.f[t] / z[k]
    J[:, :, 2] = -cam.f[t] * q[k, :2] / z[k, None] ** 2
    A = J @ (cam.R[t].T @ R[k]) * scale[k, None]
    S = A @ A.transpose(0, 2, 1) + .12 * np.eye(2)
    I = np.linalg.inv(S)
    reach = np.clip(np.ceil(2.6 * np.sqrt(np.maximum(S[:, 0, 0], S[:, 1, 1]))), 1, 12).astype(int)
    who, pix, alpha = [], [], []
    for r in np.unique(reach):
        g = np.flatnonzero(reach == r)
        y, x = np.mgrid[-r:r+1, -r:r+1]
        at = np.round(uv[g]).astype(int)[:, None] + np.column_stack((x.ravel(), y.ravel()))
        d = at - uv[g][:, None]
        dx,dy=d[...,0],d[...,1]
        m=I[g]
        radius2=dx*(m[:,0,0,None]*dx+2*m[:,0,1,None]*dy)+m[:,1,1,None]*dy*dy
        a = opacity[k[g], None] * np.exp(-.5 * radius2)
        ok = (a > .01) & (at >= 0).all(2) & (at < [W, H]).all(2)
        i, j = np.nonzero(ok)
        who.append(k[g[i]]); pix.append(at[i, j, 1] * W + at[i, j, 0]); alpha.append(a[i, j])
    if not who or not any(len(ids) for ids in who):
        return None
    return (*map(np.concatenate, (who, pix, alpha)), z)


def _spread(work, items):
    """Contas independentes em paralelo, na ordem pedida. O numpy solta o processador nas partes pesadas."""
    items = list(items)
    if len(items) < 2:
        return [work(x) for x in items]
    with ThreadPoolExecutor(min(WORKERS, len(items))) as pool:
        return list(pool.map(work, items))


def shade(cam, t, xyz, R, scale, opacity):
    """Só a cobertura, em logaritmo: soma direta, sem ordenar por distância. Conjuntos separados somam."""
    got = _splat(cam, t, xyz, R, scale, opacity)
    if got is None:
        return np.zeros(cam.h*cam.w)
    _, pix, alpha, _ = got
    return np.bincount(pix, np.log1p(-np.minimum(alpha, .999)), cam.h*cam.w)


def render(cam, t, xyz, R, scale, color, opacity, *, contribution=None):
    """Mistura os gaussians de frente para trás. Devolve imagem, cobertura e profundidade."""
    W, H = cam.w, cam.h
    got = _splat(cam, t, xyz, R, scale, opacity)
    if got is None:
        return np.zeros((H, W, 3)), np.zeros((H, W)), np.full((H, W), np.nan)
    who, pix, alpha, z = got
    o = np.lexsort((z[who], pix))
    who, pix, alpha = who[o], pix[o], np.minimum(alpha[o], .999)
    logs = np.log1p(-alpha)
    before = np.cumsum(logs) - logs
    first = np.r_[True, pix[1:] != pix[:-1]]
    before -= before[first][np.cumsum(first) - 1]
    weight = alpha * np.exp(before)
    cover = np.bincount(pix, weight, W * H)
    image = np.column_stack([np.bincount(pix, weight * color[who, c], W * H) for c in range(3)])
    if contribution is not None:
        contribution(who, pix, weight, image, cover)
    deep = np.bincount(pix, weight * z[who], W * H) / np.maximum(cover, 1e-9)
    return image.reshape(H, W, 3), cover.reshape(H, W), np.where(cover > .3, deep, np.nan).reshape(H, W)


def look(result, video, frames, cache, log):
    """Profundidade e máscaras de pessoa nos quadros-chave, guardadas para a próxima vez."""
    from areas_sensor import MODELS, digest, load_part, save_part
    here = Path(__file__).resolve()
    keys = np.unique(np.linspace(0, len(frames) - 1, min(26, max(2, len(frames) // 6 + 1))).astype(int))
    images = np.stack([frames[i] for i in keys])
    path = Path(cache) / f"gaussians-{digest(images, keys.tolist())}.npz"
    z = load_part(path) if path.is_file() else None
    if z is None:
        python = os.environ.get("TRACK_ANYTHING_SAM31_PYTHON", str(here.parents[2] / ".venv-sam31/bin/python"))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            np.save(tmp / "k.npy", images)
            (tmp / "j.json").write_text(json.dumps(dict(frames=str(tmp / "k.npy"), out=str(tmp / "o.npz"), names=["person"],
                                                        depth=str(MODELS / "da3-small"), sam=str(MODELS / "sam31-mlx"), score=.4)))
            r = subprocess.run([python, str(here.with_name("areas_world.py")), str(tmp / "j.json")], capture_output=True, text=True, timeout=900)
            if r.returncode:
                raise RuntimeError(r.stderr.strip()[-400:])
            with np.load(tmp / "o.npz") as o:
                z = {k: o[k] for k in o.files}
        log(f"Profundidade e máscaras: {z.pop('times')}")
        Path(cache).mkdir(parents=True, exist_ok=True)
        save_part(path, z)
    h, w = images.shape[1:3]
    masks = np.zeros((len(keys), h, w), np.uint8)      # 0 = cenário, 1.. = pessoa naquele quadro
    for i in range(len(keys)):
        rows = [j for j in np.flatnonzero(z["obj"][:, 0] == i)]
        for n, j in enumerate(sorted(rows, key=lambda j: z["obj"][j, 2]), 1):
            masks[i][np.unpackbits(z["obj_masks"][j], count=h * w).reshape(h, w) > 0] = n
    depth = np.stack([cv2.resize(d.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) for d in z["depth"]])
    return keys, depth, masks


def fit_depth(result, cam, keys, depth, masks):
    """Leva cada mapa de profundidade à escala da câmera resolvida.

    Duas réguas, resolvidas juntas: os pontos do cenário no próprio quadro e o pedaço de cenário que ele divide
    com os quadros-chave vizinhos. Quadro tomado por gente ou desfocado quase não tem pontos: a vizinhança o segura.
    Com a câmera só girando a distância dos pontos é fraca, e a vizinhança impede a cena de pulsar.
    """
    area = result["areas"].get("Cenario")
    if not area or not len(area["pontos"]):
        raise ValueError("O resultado precisa da câmera e da profundidade para gerar gaussians")
    P, n = np.asarray(area["pontos"], float), len(keys)
    shots = np.asarray(area.get("tomada_por_ponto", np.zeros(len(P))))
    error, own, rows, goal = np.full(n, np.nan), np.full(n, np.nan), [], []
    for i, t in enumerate(keys):
        uv, z = cam.project(P[shots == result["mundo"]["tomada"][t]], t)
        ok = np.isfinite(z) & (uv > 1).all(1) & (uv < [cam.w - 2, cam.h - 2]).all(1)
        x, y = uv[ok].astype(int).T
        ok2 = masks[i][y, x] == 0
        ratio = z[ok][ok2] / depth[i][y[ok2], x[ok2]]
        ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
        if len(ratio) < 20:
            continue
        own[i] = np.log(np.median(ratio))
        error[i] = np.median(np.abs(ratio / np.exp(own[i]) - 1))
        row = np.zeros(n)
        row[i] = 1 / max(.01, error[i])
        rows.append(row)
        goal.append(own[i] * row[i])
    known = np.isfinite(own)
    if not known.any():
        raise ValueError("Poucos pontos do cenário em todos os quadros")
    scale = np.interp(np.arange(n), np.flatnonzero(known), own[known])
    y, x = (a.ravel() for a in np.mgrid[2:cam.h-2:4, 2:cam.w-2:4])
    for _ in range(2):              # a sobreposição depende da escala quando a câmera anda
        links, aim = [], []
        for i in range(n):
            free = masks[i][y, x] == 0
            uv = np.column_stack((x, y))[free]
            if len(uv) < 50:
                continue
            Q = cam.lift(uv.astype(float), depth[i][uv[:, 1], uv[:, 0]] * np.exp(scale[i]), keys[i])
            for j in (i + 1, i + 2):
                if j >= n:
                    break
                to, z = cam.project(Q, keys[j])
                ok = np.isfinite(z) & (to > 1).all(1) & (to < [cam.w - 2, cam.h - 2]).all(1)
                u, v = to[ok].astype(int).T
                good = masks[j][v, u] == 0
                r = np.log(z[ok][good] / depth[j][v[good], u[good]]) - scale[i]
                r = r[np.isfinite(r)]
                if len(r) < 50:
                    continue
                m = np.median(r)
                w = 1 / max(.01, .5 * np.median(np.abs(r - m)))
                row = np.zeros(n)
                row[[i, j]] = -w, w
                links.append(row)
                aim.append(m * w)
        hold = 1e-3 * np.eye(n)                 # quadro sem ponto e sem vizinhança fica na interpolação
        A, b, w = np.array(rows + links), np.array(goal + aim), np.ones(len(rows) + len(links))
        start = scale
        for _ in range(15):
            scale = np.linalg.lstsq(np.r_[A * w[:, None], hold], np.r_[b * w, 1e-3 * start], rcond=None)[0]
            w = 1 / np.sqrt(1 + ((A @ scale - b) / 1.5)**2)
    depth = depth * np.exp(scale).astype(depth.dtype)[:, None, None]
    return depth, [float(e) for e in error[known]]


def patches(cam, t, uv, depth, step):
    """Gaussians achatados sobre a superfície vista: posição, orientação e tamanho."""
    x, y = uv.astype(int).T
    H, W = depth.shape
    x0, x1, y0, y1 = np.maximum(x - 2, 0), np.minimum(x + 2, W - 1), np.maximum(y - 2, 0), np.minimum(y + 2, H - 1)
    z = depth[y, x]
    at = lambda a, b: cam.lift(np.column_stack((a, b)).astype(float), depth[b, a], t)
    n = np.cross(at(x1, y) - at(x0, y), at(x, y1) - at(x, y0))
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    P = cam.lift(uv, z, t)
    ray = P - cam.C[t]
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    n *= np.where((n * ray).sum(1) > 0, -1, 1)[:, None]
    cos = np.clip(-(n * ray).sum(1), .3, 1)
    a = np.cross(n, ray)
    flat = np.linalg.norm(a, axis=1) < 1e-3
    a[flat] = np.cross(n[flat], np.roll(n[flat], 1, 1) + [.3, .1, .2])
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    size = .62 * step * z / cam.f[t]
    edge = np.abs(np.stack([depth[y, x1] - z, depth[y, x0] - z, depth[y1, x] - z, depth[y0, x] - z])).max(0) > .06 * z
    return P, np.stack((a, np.cross(n, a), n), 2), np.column_stack((size, size / cos, size * .15)), edge


def spread_masks(masks, keys, go, back):
    """Leva as máscaras de cada quadro-chave aos vizinhos pelo movimento da imagem.

    O modelo às vezes perde uma pessoa por um quadro. Devolve onde algum vizinho a viu
    (bloqueia o cenário) e as máscaras completadas onde os dois vizinhos concordam.
    """
    h, w = masks[0].shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)

    def carry(i, j):
        """Máscara do quadro-chave j vista no quadro-chave i."""
        px, py = x.copy(), y.copy()
        t, way = keys[i], 1 if keys[j] > keys[i] else -1
        while t != keys[j]:
            d = go[t] if way > 0 else back[t-1]
            dx, dy = (cv2.remap(d[..., c], px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for c in (0, 1))
            px, py, t = px + dx, py + dy, t + way
        return cv2.remap(masks[j], px, py, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    blocked, full = [], []
    for i, m in enumerate(masks):
        sides = [carry(i, j) for j in (i - 1, i + 1) if 0 <= j < len(masks)]
        seen = m > 0
        for q in sides:
            seen |= q > 0
        blocked.append(cv2.dilate(seen.astype(np.uint8), np.ones((17, 17))) > 0)
        m = m.copy()
        if len(sides) == 2:
            miss = cv2.morphologyEx(((m == 0) & (sides[0] > 0) & (sides[0]==sides[1])).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9)))
            count, parts = cv2.connectedComponents(miss)
            for k in range(1, count):
                if (parts == k).sum() > .002 * h * w:
                    region=(parts==k) & (sides[0]==sides[1])
                    m[region] = sides[0][region]
        full.append(m)
    return blocked, np.stack(full)


def agreement(cam, frames, keys, depth, free, P, color):
    """Em quantas vistas livres a peça aparece igual e em quantas o vídeo a desmente."""
    same, against = np.zeros(len(P), int), np.zeros(len(P), int)
    for i, t in enumerate(keys):
        uv, z = cam.project(P, t)
        ok = np.isfinite(z) & (uv >= 0).all(1) & (uv < [cam.w - 1, cam.h - 1]).all(1)
        j = np.flatnonzero(ok)
        x, y = uv[ok].astype(int).T
        j, x, y = (v[free[i][y, x]] for v in (j, x, y))
        near = z[j] / depth[i][y, x]
        close = np.abs(cv2.blur(frames[t], (3, 3))[y, x] / 255. - color[j]).max(1) < .14
        hit = np.abs(near - 1) < .1
        same[j[hit & close]] += 1
        against[j[(hit & ~close) | (near < .9)]] += 1       # cor diferente, ou o vídeo vê através dela
    return same, against


def static_set(cam, frames, keys, depth, blocked, step):
    """Um conjunto fixo no mundo. Cada quadro-chave só acrescenta o que ainda estava vazio e as outras vistas não desmentem."""
    H, W = cam.h, cam.w
    v, u = np.mgrid[step // 2:H:step, step // 2:W:step]
    grid = np.column_stack((u.ravel(), v.ravel()))
    free = [~m for m in blocked]
    P, R, S, birth = np.zeros((0, 3)), np.zeros((0, 3, 3)), np.zeros((0, 3)), np.zeros(0, int)
    order = sorted(range(len(keys)), key=lambda i: abs(i - len(keys) // 2))
    hidden = np.zeros((len(keys), H * W))
    for at, i in enumerate(order):
        need = free[i].copy()
        if len(P):
            cover = (1 - np.exp(hidden[i])).reshape(H, W)
            need &= cv2.erode(cover, np.ones((step, step))) < .5
        uv = grid[need[grid[:, 1], grid[:, 0]]]
        if not len(uv):
            continue
        p, r, s, edge = patches(cam, keys[i], uv.astype(float), depth[i], step)
        x, y = uv.T
        same, against = agreement(cam, frames, keys, depth, free, p, cv2.blur(frames[keys[i]], (3, 3))[y, x] / 255.)
        good = ~edge & (same > against)
        P, R, S = np.r_[P, p[good]], np.r_[R, r[good]], np.r_[S, s[good]]
        birth = np.r_[birth, np.full(good.sum(), keys[i])]
        # Cada peça nova é somada uma vez nas vistas que faltam, em vez de redesenhar tudo a cada vista.
        if good.any():
            rest = order[at + 1:]
            piece = p[good], r[good], s[good], np.full(good.sum(), .95)
            for j, extra in zip(rest, _spread(lambda j: shade(cam, keys[j], *piece), rest)):
                hidden[j] += extra
    # Cor: mediana dos quadros em que o ponto está livre e na frente. Conta as vistas que concordam.
    seen = np.full((len(keys), len(P), 3), np.nan)
    for i, t in enumerate(keys):
        uv, z = cam.project(P, t)
        ok = np.isfinite(z) & (uv >= 0).all(1) & (uv < [W - 1, H - 1]).all(1)
        x, y = uv[ok].astype(int).T
        good = free[i][y, x] & (np.abs(z[ok] / depth[i][y, x] - 1) < .1)
        j = np.flatnonzero(ok)[good]
        seen[i, j] = cv2.blur(frames[t], (3, 3))[y[good], x[good]] / 255.
    keep = np.isfinite(seen[..., 0]).any(0)
    P, R, S, birth, seen = P[keep], R[keep], S[keep], birth[keep], seen[:, keep]
    color = np.nanmedian(seen, 0)
    views = (np.abs(seen - color).max(2) < .12).sum(0)
    # Superfícies quase tangentes à câmera geram riscos em vistas oblíquas.
    S[:, 1] = np.minimum(S[:, 1], S[:, 0] * 1.85)
    opacity = np.where((views==1) & (len(keys)>3), .65, .95)
    return dict(xyz=P, R=R, scale=S, color=color, opacity=opacity, views=views, birth=birth)


def flows(frames):
    """Movimento da imagem de cada quadro para o seguinte e para o anterior."""
    g = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    def run(pairs):
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        return [dis.calc(a, b, None) for a, b in pairs]
    pairs = [*zip(g, g[1:]), *zip(g[1:], g)]
    size = max(1, -(-len(pairs) // WORKERS))
    out = sum(_spread(run, [pairs[i:i + size] for i in range(0, len(pairs), size)]), [])
    return out[:len(g) - 1], out[len(g) - 1:]


def sample(field, uv):
    m = uv.astype(np.float32)
    return cv2.remap(field, m[:, :1], m[:, 1:], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]


def follow(uv, start, go, back, masks, keys, size, patience=4):
    """Segue as sementes para a frente e para trás. Volta que não fecha usa os vizinhos por poucos quadros."""
    n = len(go) + 1
    path, state = np.full((n, len(uv), 2), np.nan), np.zeros((n, len(uv)), np.uint8)
    path[start], state[start] = uv, SEEN
    at = {int(t): m for t, m in zip(keys, masks)}
    for way in (1, -1):
        p, alive, gap, t = uv.copy(), np.ones(len(uv), bool), np.zeros(len(uv), int), start
        while 0 <= t + way < n and alive.any():
            f, b = (go[t], back[t]) if way > 0 else (back[t-1], go[t-1])
            d = sample(f, p)
            miss = np.linalg.norm(d + sample(b, p + d), axis=1)
            fine = alive & (miss < 1 + .05 * np.linalg.norm(d, axis=1))
            if fine.sum() < 6:
                break
            tree = cKDTree(p[fine])
            lost = np.flatnonzero(alive & ~fine)
            if len(lost):
                far, near = tree.query(p[lost], k=6)
                d[lost] = np.median(d[fine][near], 1)
                gap[lost[far[:, 0] > 25]] = patience + 1
            gap = np.where(fine, 0, gap + 1)
            p, t = p + d, t + way
            alive &= (gap <= patience) & (p >= 0).all(1) & (p < np.array(size) - 1).all(1)
            if t in at:
                x, y = np.clip(np.nan_to_num(p), 0, np.array(size) - 1).astype(int).T
                alive &= cv2.dilate((at[t] > 0).astype(np.uint8), np.ones((3, 3)))[y, x] > 0
            path[t, alive], state[t, alive] = p[alive], np.where(fine, SEEN, GUESSED)[alive]
    # Estimativa no fim da vida não foi confirmada por nada depois dela.
    for way in (range(n), range(n-1, -1, -1)):
        open_ = np.ones(len(uv), bool)
        for t in way:
            cut = open_ & (state[t] == GUESSED)
            state[t, cut], path[t, cut] = ABSENT, np.nan
            open_ &= state[t] != SEEN
    return path, state


def inner_depth(depth, mask):
    """Na borda da pessoa o mapa mistura frente e fundo; usa a profundidade do miolo mais próximo."""
    core = cv2.erode((mask > 0).astype(np.uint8), np.ones((7, 7))).astype(np.float32)
    top, low = cv2.GaussianBlur(depth * core, (0, 0), 5), cv2.GaussianBlur(core, (0, 0), 5)
    out = np.where(low > .02, top / np.maximum(low, 1e-6), depth)
    return np.where((core > 0) | (mask == 0), depth, out).astype(np.float32)


def track_masks(frames, keys, masks):
    """Associação recíproca por cor da região e continuidade. Uma reaparição
    precisa ser distinta das demais, inclusive de quem ficou fora da vista."""
    out = np.zeros_like(masks, dtype=np.uint16)
    gallery = {}
    recovered = []
    for i, (t, local) in enumerate(zip(keys, masks)):
        hsv = cv2.cvtColor(frames[t], cv2.COLOR_BGR2HSV)
        regions = []
        for value in np.unique(local[local>0]):
            m = (local==value).astype(np.uint8)
            core = cv2.erode(m, np.ones((3,3)))
            if core.sum() < 50:
                core = m
            hist = cv2.calcHist([hsv], [0,1], core, [18,4], [0,180,0,256]).ravel()
            y,x = np.nonzero(core)
            regions.append((value, np.sqrt(hist/hist.sum()), np.array([x.mean(),y.mean()]),len(x)))
        prior = list(gallery)
        scores = np.zeros((len(regions),len(prior)))
        sim = np.zeros_like(scores)
        for j,(_,h,pos,area) in enumerate(regions):
            for k,old in enumerate(prior):
                last,ref,center,total = gallery[old]
                d = np.linalg.norm(pos-center)/np.sqrt(max(total,area))
                color = float(h@ref)
                sim[j,k] = color
                ratio = min(total,area)/max(total,area)
                if i-last==1 and d<2.3 and ratio>.22 and color>.64:
                    scores[j,k] = .78*color + .22*np.exp(-d)
                elif 1<i-last<=14 and keys[i]-keys[last]<=90 and d<4 and ratio>.32 and color>.93:
                    scores[j,k] = .84*color
        for j,(val,h,pos,area) in enumerate(regions):
            label = len(gallery)+1
            if prior:
                k = int(scores[j].argmax())
                margin = scores[j,k] - max(np.delete(scores[j],k).max(initial=0),
                                             np.delete(scores[:,k],j).max(initial=0))
                candidate = prior[k]
                last,ref,_,_ = gallery[candidate]
                distinct = sim[j,k] - max(np.delete(sim[j],k).max(initial=0),
                                            np.delete(sim[:,k],j).max(initial=0))
                if scores[j,k]>.60 and margin>.07 and (i-last==1 or distinct>.12):
                    label = candidate
                    if i-last>1:
                        recovered.append(dict(id=label, anterior=int(keys[last]), retorno=int(t)))
                    h = .85*ref+.15*h
                    h /= np.linalg.norm(h)
            gallery[label] = i,h,pos,area
            out[i,local==val] = label
    return out, recovered


def exclude_residue(frames,keys,groups,blocked,visible=None):
    """Em lacunas, exclui do fundo apenas cores muito características do
    alvo dentro da vizinhança entre as duas vistas. Não cria geometria."""
    hsv = [cv2.cvtColor(frames[t],cv2.COLOR_BGR2HSV) for t in keys]
    for label in np.unique(groups[groups>0]):
        hits = np.flatnonzero((groups==label).any((1,2)))
        for a,b in zip(hits,hits[1:]):
            if b-a<=1 or b-a>14 or keys[b]-keys[a]>90:
                continue
            boxes,select = [],None
            for i in (a,b):
                m=(groups[i]==label).astype(np.uint8)
                x,y,bw,bh = cv2.boundingRect(m)
                boxes.append((x,y,x+bw,y+bh))
                def hist(mask):
                    v=cv2.calcHist([hsv[i]],[0,1],mask,[18,4],[0,180,0,256])
                    return v/max(v.sum(),1.)
                person = hist(m)
                bg = hist((groups[i]==0).astype(np.uint8))
                strong = (person>.03) & (person>12*bg) & (np.arange(4)[None,:]>=1)
                select = strong if select is None else select & strong
            if not select.any():
                continue
            x0,y0=np.min(boxes,axis=0)[:2]
            x1,y1=np.max(boxes,axis=0)[2:]
            for i in range(a+1,b):
                hue,sat,_ = cv2.split(hsv[i])
                keep = select[hue//10,sat//64].astype(np.uint8)
                keep[:max(0,y0-25)] = 0
                keep[y1+25:] = 0
                keep[:,:max(0,x0-25)] = 0
                keep[:,x1+25:] = 0
                keep=cv2.morphologyEx(keep,cv2.MORPH_OPEN,np.ones((3,3)))
                blocked[i] |= cv2.dilate(keep,np.ones((11,11)))>0
                if visible is None:
                    continue
                # Só recuperar pixels observados, com cor distintiva nas duas
                # pontas, região compacta e sem invadir outra identificação.
                keep[visible[i]>0]=0
                n,parts,stats,_=cv2.connectedComponentsWithStats(keep)
                area=min(np.sum(groups[a]==label),np.sum(groups[b]==label))
                for j in range(1,n):
                    x,y,w,h,size=stats[j]
                    if max(60,.05*area)<size<1.6*area and min(w,h)>8 and size>.23*w*h:
                        visible[i][parts==j]=label


def dynamic_set(cam, frames, keys, depth, masks, step, go, back):
    groups,recovery = track_masks(frames, keys, masks)
    return _dynamic_groups(cam,frames,keys,depth,groups,step,go,back,recovery)


def _dynamic_groups(cam,frames,keys,depth,masks,step,go,back,recovery):
    H, W = cam.h, cam.w
    depth = [inner_depth(d, m) for d, m in zip(depth, masks)]
    v, u = np.mgrid[step // 2:H:step, step // 2:W:step]
    grid = np.column_stack((u.ravel(), v.ravel()))
    core = [m * (cv2.erode((m > 0).astype(np.uint8), np.ones((3, 3)))) for m in masks]
    path, state, birth, label = [], [], [], []
    order = sorted(range(len(keys)), key=lambda i: abs(i - len(keys) // 2))
    groups = masks
    for i in order:
        t = keys[i]
        busy = np.zeros((H, W), np.uint8)
        old = np.concatenate([p[t] for p in path]) if path else np.zeros((0, 2))
        ok = np.isfinite(old[:, 0])
        x, y = old[ok].astype(int).T
        busy[y, x] = 1
        busy = cv2.dilate(busy, np.ones((2 * step - 1, 2 * step - 1)))
        want = (core[i] > 0) & (busy == 0)
        uv = grid[want[grid[:, 1], grid[:, 0]]]
        if len(uv) < 12:
            continue
        p, s = follow(uv.astype(float), t, go, back, masks, keys, (W, H))
        # Não deixar um ponto migrar de uma pessoa para outra num cruzamento.
        owner = groups[i,uv[:,1],uv[:,0]]
        for direction in (1,-1):
            stop = np.zeros(len(uv),bool)
            for j in range(i+direction, len(keys) if direction>0 else -1, direction):
                f = keys[j]
                x,y = np.nan_to_num(p[f]).astype(int).T
                seen = groups[j,y,x]
                changed = (~stop) & (seen!=0) & (owner!=seen) & (s[f]>0)
                if changed.any():
                    cut = slice(f,None) if direction>0 else slice(None,f+1)
                    p[cut,changed],s[cut,changed] = np.nan,ABSENT
                    stop |= changed
        life = (s > 0).sum(0)
        good = life >= 4                        # menos que isso não é o mesmo ponto em vários quadros
        path.append(p[:, good]); state.append(s[:, good]); birth.append(np.full(good.sum(), t))
        label.append(owner[good])
    if not path or not any(len(v) for v in birth):
        return None
    path, state, birth, label = np.concatenate(path, 1), np.concatenate(state, 1), np.concatenate(birth), np.concatenate(label)
    n, count = state.shape
    # Profundidade medida nos quadros-chave e ligada entre eles.
    logs = np.full((len(keys), count), np.nan)
    for i, t in enumerate(keys):
        ok = state[t] > 0
        x, y = path[t, ok].astype(int).T
        inside = (core[i][y, x] > 0) & (groups[i,y,x]==label[ok])
        logs[i, np.flatnonzero(ok)[inside]] = np.log(depth[i][y[inside], x[inside]])
    xyz, measured = np.full((n, count, 3), np.nan), np.zeros((n, count), bool)
    z = np.full((n, count), np.nan)
    for j in range(count):
        k = np.isfinite(logs[:, j])
        z[:, j] = np.exp(np.interp(np.arange(n), keys[k], logs[k, j])) if k.any() else np.nan
        measured[keys[k], j] = True
    alive = (state > 0) & np.isfinite(z)
    state[~alive] = ABSENT
    for t in range(n):
        xyz[t, alive[t]] = cam.lift(path[t, alive[t]], z[t, alive[t]], t)
    keep = alive[birth, np.arange(count)]
    xyz, state, birth, label, path, measured = xyz[:, keep], state[:, keep], birth[keep], label[keep], path[:, keep], measured[:, keep]
    count = len(birth)
    R0, scale = np.zeros((count, 3, 3)), np.zeros((count, 3))
    color = np.zeros((count, 3))
    for i, t in enumerate(keys):
        g = birth == t
        if g.any():
            _, R0[g], scale[g], _ = patches(cam, t, path[t, g], cv2.GaussianBlur(depth[i], (0, 0), 3), step)
            scale[g, 1] = np.minimum(scale[g, 1], 1.5 * scale[g, 0])       # sem lâminas compridas na silhueta
            x, y = path[t, g].astype(int).T
            color[g] = frames[t][y, x] / 255.
    turn = rotations(cam, xyz, state, birth, label)
    q = np.full((n, count, 4), np.nan, np.float32)
    for t in range(n):
        a = state[t] > 0
        if a.any():
            q[t, a] = quaternion(turn[t, a] @ R0[a])
    return dict(xyz=xyz.astype(np.float32), q=q, state=state, measured=measured, scale=scale, color=color,
                opacity=np.full(count, .95), label=label, birth=birth, retornos=recovery)


def rotations(cam, xyz, state, birth, label, near=14):
    """Giro de cada gaussian desde o nascimento: o giro rígido que melhor leva os vizinhos de lá para cá."""
    n, count = state.shape
    out = np.tile(np.eye(3), (n, count, 1, 1))
    for t0 in np.unique(birth):
        for who in np.unique(label[birth == t0]):
            g = np.flatnonzero((birth == t0) & (label == who))
            pool = np.flatnonzero((state[t0] > 0) & (label == who))
            if len(pool) < near + 1:
                continue
            _, k = cKDTree(xyz[t0, pool]).query(xyz[t0, g], k=near)
            k = pool[k]
            for t in np.flatnonzero((state[:,g]>0).any(1)):
                w = ((state[t, k] > 0) & (state[t, g] > 0)[:, None]).astype(float)
                ok = w.sum(1) >= 6
                if not ok.any() or t == t0:
                    continue
                a, b, v = xyz[t0, k[ok]].astype(float), np.nan_to_num(xyz[t, k[ok]].astype(float)), w[ok][..., None]
                a = (a - (a * v).sum(1, keepdims=True) / v.sum(1, keepdims=True)) * v
                b = (b - (b * v).sum(1, keepdims=True) / v.sum(1, keepdims=True)) * v
                M = b.transpose(0, 2, 1) @ a
                # Vizinhança quase plana e ruidosa: puxa de leve para "não girou".
                M += .04 * np.linalg.norm(M, axis=(1, 2))[:, None, None] * np.eye(3)
                U, _, V = np.linalg.svd(M)
                U[:, :, 2] *= np.sign(np.linalg.det(U @ V))[:, None]
                out[t, g[ok]] = U @ V
    return out


def save_ply(path, s):
    """Arquivo 3DGS comum: cor em harmônico de grau zero, opacidade logit, escala log e quaternion wxyz."""
    names = "x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3".split()
    rows = np.column_stack((s["xyz"], (s["color"][:, ::-1] - .5) / .28209479177387814, np.log(s["opacity"] / (1 - s["opacity"])),
                            np.log(s["scale"]), quaternion(s["R"]))).astype("<f4")
    head = "\n".join(["ply", "format binary_little_endian 1.0", f"element vertex {len(rows)}", *(f"property float {k}" for k in names), "end_header", ""])
    tmp = Path(str(path) + ".tmp")
    tmp.write_bytes(head.encode() + rows.tobytes())
    os.replace(tmp, path)


def join(static, dyn, t):
    if dyn is None:
        return [static[k] for k in ("xyz", "R", "scale", "color", "opacity")]
    a = dyn["state"][t] > 0
    return [np.r_[static["xyz"], dyn["xyz"][t, a]], np.r_[static["R"], matrix(dyn["q"][t, a])] if a.any() else static["R"],
            np.r_[static["scale"], dyn["scale"][a]], np.r_[static["color"], dyn["color"][a]], np.r_[static["opacity"], dyn["opacity"][a]]]


def psnr(a, b, k):
    return round(float(-10 * np.log10(np.mean((a[k] - b[k]) ** 2) + 1e-12)), 2) if k.sum() > 50 else None


def classified_masks(result,cam,keys,masks,depth=None):
    """Máscaras de pessoas têm prioridade sobre planos atrás delas.
    Para objetos sem máscara, restringe a inclusão aos pontos medidos."""
    from areas_static import _local
    tally={"movel":0,"fixo":0}
    for area in result["areas"].values():
        poses={r["tomada"]:r for r in area.get("fixo",[])}
        if not poses:
            continue
        local=_local(area)
        for i,t in enumerate(keys):
            row=poses.get(result["mundo"]["tomada"][t])
            j=t-int(area.get("inicio",0))
            if not row or not 0<=j<len(area["estado"]) or area["estado"][j]=="ausente":
                continue
            moving=row["estado"]=="movel" or t>=row.get("movel_desde",t+1)
            if moving and depth is None and local is not None:
                p=local[j]
                if "visivel" in area:
                    p=p[np.asarray(area["visivel"][j],bool)]
                p=p[np.isfinite(p).all(1)&(p[:,2]>0)]
                uv=p[:,:2]/p[:,2:]*result["focal_px"]*cam.w/result["tamanho"][0]+cam.c
                region=np.zeros_like(masks[i])
                pixels=np.rint(np.clip(uv,-10000,10000)).astype(np.int32)
                if area["tipo"]=="superficie" and len(pixels)==4:
                    cv2.fillConvexPoly(region,pixels,1)
                else:
                    for pt in pixels:
                        cv2.circle(region,tuple(pt),5,1,-1)
                sel=(region>0)&(masks[i]==0)
                label=int(masks[i].max())+1
                if label<255:
                    masks[i][sel]=label
                    tally["movel"]+=int(sel.sum())
            if not moving and row["estado"]=="fixo" and depth is not None and area["tipo"]=="superficie":
                V=np.asarray(row["vertices"])
                uv,z=cam.project(V,t)
                if not np.isfinite(uv).all() or len(V)!=4:
                    continue
                region=np.zeros_like(masks[i])
                cv2.fillConvexPoly(region,np.rint(np.clip(uv,-10000,10000)).astype(np.int32),1)
                y,x=np.where((region>0)&(masks[i]==0))
                n=np.cross(V[1]-V[0],V[3]-V[0])
                dirs=np.c_[(np.c_[x,y]-cam.c)/cam.f[t],np.ones(len(x))]@cam.R[t].T
                with np.errstate(divide="ignore",invalid="ignore"):
                    plane=((V[0]-cam.C[t])@n)/(dirs@n)
                keep=(plane>0)&(np.abs(plane-depth[i,y,x])<.2*plane)
                depth[i,y[keep],x[keep]]=plane[keep]
                tally["fixo"]+=int(keep.sum())
    return tally


def fit_colors(cam, frames, keys, static, dyn):
    """Uma passada de mínimos quadrados robustos nas cores. Acumula o
    resíduo da imagem com a contribuição real de cada elipse após oclusão.
    A validação usa outros quadros, separados também do relatório final."""
    n = len(frames)
    ns = len(static["xyz"])
    nd = len(dyn["birth"]) if dyn is not None else 0
    train = keys[np.unique(np.linspace(0,len(keys)-1,min(len(keys),6)).astype(int))]
    excluded = set(keys)
    for t in range(3,n,10):
        excluded.add(t+int(t in keys))
    available = sorted(set(range(n))-excluded)
    report = dict(treino=[int(x) for x in train], validacao=[], aplicado=False)
    if not ns+nd or len(available)<2 or len(train)<2:
        return report
    check = [available[len(available)//3],available[2*len(available)//3]]
    report["validacao"] = check
    gradient = np.zeros((ns+nd,3))
    mass = np.zeros(ns+nd)
    def indices(t):
        return np.r_[np.arange(ns),ns+np.flatnonzero(dyn["state"][t]>0)] if nd else np.arange(ns)
    def pull(t):
        source, ids, got = frames[t].reshape(-1,3)/255., indices(t), []
        def accumulate(who, pix, weight, image, cover):
            residual = source-image
            trust = np.minimum(1., .20/np.maximum(np.abs(residual).max(1),1.e-6)) * (cover>.55)
            weights = weight*trust[pix]
            got.append((ids, np.bincount(who, weights, len(ids)),
                        np.column_stack([np.bincount(who,weights*residual[pix,c],len(ids)) for c in range(3)])))
        render(cam,t,*join(static,dyn,t),contribution=accumulate)
        return got
    for got in _spread(pull, train):
        for ids,m,g in got:
            mass[ids] += m
            gradient[ids] += g
    delta = np.clip(.85*gradient/(mass[:,None]+.5),-.12,.12)
    for offset,piece in ((0,static),(ns,dyn)):
        if piece is None:
            continue
        color = piece["color"]
        d = delta[offset:offset+len(color)]
        d[:] = np.clip(color+d,0,1)-color
    # Os mesmos pesos reproduzem exatamente a diferença de render ao mudar
    # apenas as cores. Rejeita o ajuste se piorar uma das duas regiões.
    rates = np.array([0.,1.,.5,.25,.125,.0625])
    errors = np.zeros((2,len(rates)))
    count = np.zeros(2,dtype=int)
    def test(t):
        source, ids = frames[t].reshape(-1,3)/255., indices(t)
        errors, count = np.zeros((2,len(rates))), np.zeros(2,dtype=int)
        render(cam,t,*join(static,dyn,t),contribution=lambda *a: evaluate(source,ids,errors,count,*a))
        return errors, count
    def evaluate(source,ids,errors,count,who,pix,weight,image,cover):
        diff = delta[ids]
        change = np.column_stack([np.bincount(pix,weight*diff[who,c],len(image)) for c in range(3)])
        moving = np.bincount(pix,weight*(who>=ns),len(image))>.2
        for j,sel in enumerate((~moving,moving)):
            valid = sel & (cover>.5)
            before = source[valid]-image[valid]
            step = change[valid]
            errors[j] += np.sum(before**2)-2*rates*np.sum(before*step)+rates**2*np.sum(step**2)
            count[j] += 3*valid.sum()
    for e,c in _spread(test, check):
        errors += e
        count += c
    eligible = np.flatnonzero((errors <= errors[:, :1]).all(axis=0))
    choice = eligible[np.argmin(errors[:,eligible].sum(axis=0))]
    report["passo"] = float(rates[choice])
    delta *= rates[choice]
    errors = errors[:,[0,choice]]
    report["erro_quadratico_antes_depois"] = [list(v/n) if n else None for v,n in zip(errors,count)]
    if (errors[:,1]<=errors[:,0]).all() and errors[:,1].sum()<errors[:,0].sum()-1.e-6:
        static["color"] += delta[:ns]
        if nd:
            dyn["color"] += delta[ns:]
        report["aplicado"] = True
    return report


def build(video, result, cache, log=print, step=4, recover_color=False):
    n, first = result["quadros"], result["primeiro_quadro"]
    if "Camera" not in result["areas"]:
        raise ValueError("Rastreie a câmera antes de gerar gaussians")
    if result["cortes"]:
        raise ValueError("Este protótipo aceita uma tomada por vez")
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    frames = []
    try:
        while len(frames) < n:
            ok, f = cap.read()
            if not ok:
                raise ValueError("O vídeo tem menos quadros que o resultado")
            # Limita também retratos e taxas altas pelo volume de pixels.
            h,w=f.shape[:2]
            ratio=min(WIDTH/max(h,w),np.sqrt((640*360*150)/(n*w*h)))
            frames.append(cv2.resize(f,(max(1,round(w*ratio)),max(1,round(h*ratio))),interpolation=cv2.INTER_AREA))
    finally:
        cap.release()
    cam = Camera(result, frames[0].shape[1], frames[0].shape[0])
    t = time.time()
    keys, depth, masks = look(result, video, frames, cache, log)
    tally=classified_masks(result,cam,keys,masks)
    depth, spread = fit_depth(result, cam, keys, depth, masks)
    tally["fixo"]=classified_masks(result,cam,keys,masks,depth)["fixo"]
    u = time.time()
    go, back = flows(frames)
    original, recovery = track_masks(frames, keys, masks)
    blocked, masks = spread_masks(original, keys, go, back)
    exclude_residue(frames,keys,original,blocked,masks if recover_color else None)
    del original
    static = static_set(cam, frames, keys, depth, blocked, step)
    dyn = _dynamic_groups(cam, frames, keys, depth, masks, max(2, step - 1), go, back, recovery)
    del go,back,blocked,depth
    fit = fit_colors(cam,frames,keys,static,dyn)
    v = time.time()
    log(f"Leitura {u-t:.1f} s, gaussians {v-u:.1f} s")
    return dict(ajuste_cor=fit, identidade=dyn["retornos"] if dyn is not None else [], classificacao=tally,cam=cam, frames=frames, keys=keys, masks=masks, static=static, dyn=dyn, spread=spread)


def measure(b, every=10):
    """Erro contra quadros que não deram cor, posição nem profundidade às peças do cenário."""
    cam, keys, rows = b["cam"], set(b["keys"].tolist()), []
    check = set(b.get("ajuste_cor",{}).get("validacao",[]))
    for t in range(3, len(b["frames"]), every):
        if t in keys:
            t += 1
        if t >= len(b["frames"]) or t in keys or t in check:
            continue
        real = b["frames"][t] / 255.
        only, cover, _ = render(cam, t, *join(b["static"], None, t))
        full, both, _ = render(cam, t, *join(b["static"], b["dyn"], t))
        i = int(np.abs(b["keys"] - t).argmin())
        person = np.zeros(cover.shape, bool)
        if b["dyn"] is not None:
            a = b["dyn"]["state"][t] > 0
            uv, _ = cam.project(b["dyn"]["xyz"][t, a].astype(float), t)
            p = np.zeros(cover.shape, np.uint8)
            x, y = np.clip(np.nan_to_num(uv), 0, [cam.w - 1, cam.h - 1]).astype(int).T
            p[y, x] = 1
            person = cv2.dilate(p, np.ones((5, 5))) > 0
        near = cv2.dilate((b["masks"][i] > 0).astype(np.uint8), np.ones((41, 41))) > 0
        rows.append(dict(quadro=t, cenario_db=psnr(only, real, (cover > .5) & ~near & ~person), pessoas_db=psnr(full, real, person),
                         pessoas_sem_o_dinamico_db=psnr(only, real, person),
                         quadro_db=psnr(full, real, np.ones(cover.shape, bool)), vazio=round(float((both < .5).mean()), 4)))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video"); p.add_argument("areas"); p.add_argument("saida")
    p.add_argument("--recuperar-cor",action="store_true",help="experimental, usa cor para preencher lacunas de identificação")
    p.add_argument("--passo", type=int, default=4, help="distância em pixels entre gaussians, no lado maior de até 640")
    p.add_argument("--cache", default=str(Path.home() / "Library/Caches/TrackAnythingStudio"))
    p.add_argument("--previa", action="store_true", help="grava também previa.mp4 com o vídeo e a reconstrução lado a lado")
    a = p.parse_args(argv)
    result = json.loads(Path(a.areas).read_text())
    b = build(a.video, result, a.cache, step=a.passo,recover_color=a.recuperar_cor)
    out = Path(a.saida)
    out.mkdir(parents=True, exist_ok=True)
    s, d = b["static"], b["dyn"]
    save_ply(out / "estatico.ply", s)
    if d is not None:
        tmp = out / "dinamico.tmp.npz"
        np.savez_compressed(tmp, id=np.arange(len(d["birth"])), pessoa=d["label"], posicao=d["xyz"], rotacao_wxyz=d["q"], estado=d["state"],
                            profundidade_medida=d["measured"], escala=d["scale"].astype(np.float32), cor_rgb=d["color"][:, ::-1].astype(np.float32),
                            opacidade=d["opacity"].astype(np.float32), quadro_de_origem=d["birth"])
        os.replace(tmp, out / "dinamico.npz")
    rows = measure(b)
    mid = lambda k: round(float(np.median([r[k] for r in rows if r[k] is not None])), 2) if any(r[k] is not None for r in rows) else None
    life = (d["state"] > 0).sum(0) if d is not None else np.zeros(1)
    info = dict(
        ajuste_cor=b["ajuste_cor"], retornos_grupo=b["identidade"], pixels_classificados=b["classificacao"],
        formato="track-anything-gaussians/0", prototipo=True, origem=dict(video=Path(a.video).name, areas=Path(a.areas).name,
        areas_sha256=hashlib.sha256(Path(a.areas).read_bytes()).hexdigest()), quadros=result["quadros"], primeiro_quadro=result["primeiro_quadro"], fps=result["fps"],
        coordenadas="mundo do contrato track-anything-areas/1, X direita, Y baixo, Z frente, escala estimada", quadros_chave=b["keys"].tolist(),
        estatico=dict(arquivo="estatico.ply", total=len(s["xyz"]), confirmados_em_2_ou_mais_vistas=int((s["views"] >= 2).sum()), vistos_uma_vez=int((s["views"] < 2).sum())),
        dinamico=None if d is None else dict(arquivo="dinamico.npz", total=len(d["birth"]), grupos_de_pessoa=int(len(np.unique(d["label"]))), aviso="ID de grupo por aparência e continuidade. Pontos perdidos não são recriados por identidade presumida",
            estados={"0": "ausente", "1": "observado", "2": "estimado"}, vivos_por_quadro_mediana=int(np.median((d["state"] > 0).sum(1))),
            vida_mediana_quadros=int(np.median(life)), vida_maxima_quadros=int(life.max()),
            presencas_observadas=round(float((d["state"] == SEEN).sum() / max(1, (d["state"] > 0).sum())), 4),
            presencas_com_profundidade_medida=round(float((d["measured"] & (d["state"] > 0)).sum() / max(1, (d["state"] > 0).sum())), 4)),
        observado=["cor", "posição na imagem das pessoas, seguida quadro a quadro com ida e volta"],
        estimado=["profundidade (modelo, nos quadros-chave, ligada entre eles)", "orientação inicial (relevo da profundidade)", "giro por quadro (movimento dos vizinhos)", "tamanho e opacidade (regra fixa, sem otimização)", "escala da cena"],
        vazio="O que nenhum quadro-chave mostrou não recebe gaussian",
        medidas=dict(cenario_db=mid("cenario_db"), pessoas_db=mid("pessoas_db"), pessoas_sem_o_dinamico_db=mid("pessoas_sem_o_dinamico_db"), vazio=mid("vazio"),
                     desvio_da_profundidade=round(float(np.median(b["spread"])), 4), quadros=rows))
    (out / "manifesto.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    if a.previa:
        cam = b["cam"]
        tmp = out / "previa.tmp.mp4"
        run = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{cam.w*2}x{cam.h}", "-r", str(result["fps"]), "-i", "-",
                                "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", str(tmp)], stdin=subprocess.PIPE)
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(4) as pool:
            images = pool.map(lambda t: render(cam, t, *join(s, d, t))[0], range(len(b["frames"])))
        for f, image in zip(b["frames"], images):
            run.stdin.write(np.hstack((f, (image.clip(0, 1) * 255).astype(np.uint8))).tobytes())
        run.stdin.close()
        if run.wait():
            raise RuntimeError("Não consegui gravar a prévia")
        os.replace(tmp, out / "previa.mp4")
    print(json.dumps({k: info[k] for k in ("estatico", "dinamico")} | {"medidas": {k: v for k, v in info["medidas"].items() if k != "quadros"}}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

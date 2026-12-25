"""Continua o cenário onde a câmera nunca olhou: atrás de quem se move e um pouco além da borda do quadro.

É invenção, não medida. A cor vem da vizinhança e a distância segue o plano do que está em volta.
Só entra ponto que nenhum quadro viu, por isso o que foi medido não muda de lugar nem de cor.
Os gaussians criados aqui saem marcados com o grupo INVENTED.
"""
import cv2
import numpy as np

INVENTED = -1
EDGE = .15           # quanto passar da borda, em fração do quadro
CLEAR = 3            # folga, em pixels, entre o inventado e o que algum quadro viu
STEP = 4             # um gaussian a cada tantos pixels de trabalho


def spread(value, known):
    """Preenche o desconhecido pela vizinhança, do borrão mais fino que alcança ao mais grosso."""
    value, w = value.astype(np.float32), known.astype(np.float32)
    small = [(value * w[..., None], w)]
    while min(small[-1][1].shape) > 2:
        v, k = small[-1]
        small.append((cv2.pyrDown(v).reshape(*((n + 1) // 2 for n in k.shape), -1), cv2.pyrDown(k)))
    out = small[-1][0] / np.maximum(small[-1][1], 1e-6)[..., None]
    for v, k in small[-2::-1]:
        up = cv2.resize(out, k.shape[::-1], interpolation=cv2.INTER_LINEAR).reshape(*k.shape, -1)
        part = np.minimum(1, k)[..., None]
        out = part * v / np.maximum(k, 1e-6)[..., None] + (1 - part) * up
    return out


def continued(depth, known, uv):
    """Distância continuada. Plano no mundo é plano no inverso da distância; o resto segue o vizinho."""
    q = np.where(known, 1 / np.maximum(depth, 1e-6), 0)
    A = np.stack([uv[..., 0], uv[..., 1], np.ones(q.shape)], -1)
    a, b = A[known][::7], q[known][::7]
    x = np.zeros(3)
    w = np.ones(len(b))
    for _ in range(15):
        x = np.linalg.lstsq(A[known][::7] * w[:, None], b * w, rcond=None)[0]
        e = np.abs(a @ x - b)
        w = 1 / np.sqrt(1 + (e / max(1.5 * np.median(e), 1e-9))**2)
    flat = A @ x
    low, high = np.quantile(q[known], [.01, .99])
    return 1 / np.clip(flat + spread((q - flat)[..., None], known)[..., 0], .8 * low, 1.2 * high)


def complete(cam, frames, keys, depth, mask):
    """Gaussians fixos do que nunca foi visto, ou None. keys/depth: quadros com distância; mask: o que se move em todos."""
    h, w = cam.h, cam.w
    px, py = round(EDGE * w), round(EDGE * h)
    v, u = np.mgrid[-py:h + py, -px:w + px]
    uv = np.stack([u, v], -1).astype(float)
    wide = [cv2.dilate((m > 0).astype(np.uint8), np.ones((7, 7))) > 0 for m in mask]
    seen = [cv2.dilate((~m).astype(np.uint8), np.ones((2 * CLEAR + 1,) * 2)) > 0 for m in wide]
    rows, canvases = [], []
    for i in dict.fromkeys((len(keys) // 2, 0, len(keys) - 1)):
        t = int(keys[i])
        known = np.zeros(u.shape, bool)
        known[py:py + h, px:px + w] = ~wide[t]
        if known.mean() < .1:
            continue
        full = lambda a: cv2.copyMakeBorder(a, py, py, px, px, cv2.BORDER_REPLICATE)
        color = spread(full(frames[t]).astype(np.float32) / 255, known)
        z = continued(full(depth[i].astype(np.float32)), known, uv)
        front = np.zeros(u.shape, np.float32)       # atrás de quem tapa, nunca na frente
        front[py:py + h, px:px + w] = np.where(wide[t], depth[i], 0)
        z = np.maximum(z, 1.03 * front)
        want = ~known & (u % STEP == 0) & (v % STEP == 0)
        spot, far, tint = uv[want], z[want], color[want]
        P = cam.lift(spot, far, t)
        fresh = np.ones(len(P), bool)
        for k in range(0, len(frames), 2):          # visto em algum quadro: já foi medido
            q, d = cam.project(P, k)
            ok = np.isfinite(d) & (q > -CLEAR).all(1) & (q < [w - 1 + CLEAR, h - 1 + CLEAR]).all(1)
            x, y = np.clip(np.nan_to_num(q[ok]), 0, [w - 1, h - 1]).astype(int).T
            fresh[np.flatnonzero(ok)[seen[k][y, x]]] = False
        for k in canvases:                          # outra vista já inventou aqui
            q, d = cam.project(P, k)
            fresh &= ~(np.isfinite(d) & (q > [-px, -py]).all(1) & (q < [w + px, h + py]).all(1))
        canvases.append(t)
        size = .6 * STEP * far / cam.f[t]
        rows.append((P[fresh], tint[fresh], size[fresh]))
    if not rows or not sum(len(r[0]) for r in rows):
        return None
    P, color, size = (np.concatenate(x) for x in zip(*rows))
    return dict(xyz=P, R=np.tile(np.eye(3), (len(P), 1, 1)), scale=np.repeat(size[:, None], 3, 1), color=np.clip(color, .02, .98), opacity=np.full(len(P), .9))

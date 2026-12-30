"""Peça plana de cantos arredondados (celular, tablet, monitor, quadro) pela borda do recorte.

A imagem mostrada na tela tem movimento próprio e engana quem segue pontos. O contorno não: a
moldura é um retângulo rígido. Uma forma única (proporção e raio do canto) vale para o trecho inteiro e
cada quadro ganha uma pose. O dedo na frente come o recorte para dentro, e isso é descontado; a borda do
quadro também não é borda da peça.
"""
import cv2
import numpy as np
from scipy.spatial import cKDTree

import areas_solve as S

# largura / altura mais comum e quanto ela pode variar
SHAPES = {"cell phone": (.485, .02), "phone": (.485, .02), "smartphone": (.485, .02), "tablet": (.72, .06),
          "tv": (.565, .08), "screen": (.565, .15), "monitor": (.565, .1), "picture frame": (.75, .2)}
SCREENS = {"cell phone", "phone", "smartphone", "tablet", "tv", "screen", "monitor", "laptop", "picture frame", "mirror"}
SIDE = 192          # lado do mapa de distância de cada quadro
RIM = 24            # amostras por lado da moldura


def rim(a, r):
    """Contorno da peça de altura 1: pontos (S,2)."""
    r = np.clip(r, .01, .45 * a)
    s = (np.arange(RIM) + .5) / RIM * 2 - 1
    q = (np.arange(6) + .5) / 6 * np.pi / 2
    x, y = a / 2, .5
    sides = [np.c_[s * (x - r), np.full(RIM, -y)], np.c_[np.full(RIM, x), s * (y - r)],
             np.c_[-s * (x - r), np.full(RIM, y)], np.c_[np.full(RIM, -x), -s * (y - r)]]
    at = [(x - r, -y + r, -np.pi / 2), (x - r, y - r, 0), (-x + r, y - r, np.pi / 2), (-x + r, -y + r, np.pi)]
    turn = [np.c_[cx + r * np.cos(b + q), cy + r * np.sin(b + q)] for cx, cy, b in at]
    return np.concatenate([v for p in zip(sides, turn) for v in p])


class Edges:
    """Por quadro: distância com sinal até a borda real do recorte (fora > 0) e pontos dessa borda."""

    def __init__(self, m, scale, zoom, lens, many=72):
        n, h, w = m.shape
        self.tem = m.any((1, 2))
        self.scale, self.zoom, self.lens, self.size = scale, np.ones(n) if zoom is None else np.asarray(zoom, float), lens, (w, h)
        self.D = np.zeros((n, SIDE, SIDE), np.float32)
        self.A = np.zeros((n, 3))                       # x0, y0, pixels por célula
        self.C = np.full((n, many, 2), np.nan)          # borda real, coordenadas de focal constante
        self.many, self.inside, self.edge = many, {}, {}
        self.whole = np.zeros(n)                        # fração do contorno que não é borda do quadro
        for f in np.flatnonzero(self.tem):
            k, lab, st, _ = cv2.connectedComponentsWithStats(m[f].astype(np.uint8))
            u = (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
            c = max(cv2.findContours(u, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(float)
            real = (c > 2).all(1) & (c < [w - 3, h - 3]).all(1)
            self.whole[f] = real.mean()
            x, y, a, b = cv2.boundingRect(u)
            span = 1.5 * max(a, b) + 24
            step = span / SIDE
            x0, y0 = x + a / 2 - span / 2, y + b / 2 - span / 2
            self.A[f] = x0, y0, step
            M = np.array([[step, 0, x0 + step / 2 - .5], [0, step, y0 + step / 2 - .5]])
            inside = cv2.warpAffine(u.astype(np.float32), M, (SIDE, SIDE), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) > .5
            if not real.any():
                self.tem[f] = False
                continue
            self.inside[f], self.edge[f] = inside, c[real]
            self.fill(f, np.ones(real.sum(), bool))

    def fill(self, f, keep):
        """Distância e amostras usando só os pontos do contorno que são mesmo borda da peça."""
        c, (x0, y0, step) = self.edge[f][keep], self.A[f]
        grid = np.ones((SIDE, SIDE), np.uint8)
        p = np.clip(((c + .5 - [x0, y0]) / step).astype(int), 0, SIDE - 1)
        grid[p[:, 1], p[:, 0]] = 0
        d = cv2.distanceTransform(grid, cv2.DIST_L2, 5) * step
        self.D[f] = np.where(self.inside[f], -d, d) - .5
        self.C[f] = self.flat(f, (c[np.linspace(0, len(c) - 1, self.many).round().astype(int)] + .5) / self.scale - .5)

    def drop_hands(self, hands, near=7, cuts=()):
        """Tira o contorno que encosta em mão. A mão é achada uma vez por segundo; entre as buscas a
        marca passa de um quadro ao outro pelo ponto de contorno mais próximo, já descontado o movimento."""
        n, (w, h) = len(self.tem), self.size
        looks = {}
        for f, m in hands.items():
            if f in self.edge:
                m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
                x, y = self.edge[f].astype(int).T
                looks[f] = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)[y, x] < near
        keys = np.array(sorted(looks))
        if not len(keys):
            return
        marks = dict(looks)
        shots = np.searchsorted(cuts, np.arange(n), side="right")
        distance = np.where(shots[:, None] == shots[keys], abs(np.arange(n)[:, None] - keys), n + 1)
        close = keys[distance.argmin(1)]
        for way in (1, -1):
            for f in range(n)[::way]:
                g = f - way
                if f in marks or f not in self.edge or g not in marks or shots[f] != shots[g] or close[f] != close[g]:
                    continue
                a, b, tree = self.edge[g], self.edge[f][::4], cKDTree(self.edge[g])
                move = np.zeros(2)
                for _ in range(4):
                    k = tree.query(b - move)[1]
                    move = move + np.median(b - a[k] - move, 0)
                k = tree.query(b - move)[1]
                marks[f] = np.repeat(marks[g][k], 4)[:len(self.edge[f])]
        for f, m in marks.items():
            if 30 <= (~m).sum() < len(m):
                self.fill(f, ~m)

    def flat(self, f, uv):
        return (uv - self.lens.c) / self.zoom[f] + self.lens.c

    def read(self, uv, frames):
        """(distância, gradiente, dentro da imagem) em pixels do original, na focal constante. uv (T,S,2)."""
        z = self.zoom[frames][:, None, None]
        p = ((uv - self.lens.c) * z + self.lens.c + .5) * self.scale - .5
        ok = (p > 3).all(-1) & (p < np.array(self.size) - 4).all(-1)
        A = self.A[frames][:, None].copy()
        valid = A[..., 2] > 0
        ok &= valid
        A[..., 2] = np.where(valid, A[..., 2], 1.)
        g = (p + .5 - A[..., :2]) / A[..., 2:] - .5
        ok &= (g > 0).all(-1) & (g < SIDE - 1.01).all(-1)
        g = np.clip(np.nan_to_num(g), 0, SIDE - 1.01)
        i = g.astype(int)
        x, y = (g - i)[..., 0], (g - i)[..., 1]
        D, t = self.D, np.asarray(frames)[:, None]
        a, b, c, d = D[t, i[..., 1], i[..., 0]], D[t, i[..., 1], i[..., 0] + 1], D[t, i[..., 1] + 1, i[..., 0]], D[t, i[..., 1] + 1, i[..., 0] + 1]
        v = (a * (1 - x) + b * x) * (1 - y) + (c * (1 - x) + d * x) * y
        k = 1 / A[..., 2]
        grad = np.stack([((b - a) * (1 - y) + (d - c) * y) * k, ((c - a) * (1 - x) + (d - b) * x) * k], -1)
        return v / self.scale / z[..., 0], grad, ok


def system(E, frames, R, t, B, cut, want=False):
    """Equações das duas direções: moldura até a borda do recorte e borda do recorte até a moldura."""
    f = E.lens.f
    X = B if B.ndim == 3 else np.repeat(np.c_[B, np.zeros(len(B))][None], len(R), 0)   # (T,S,3)
    RX = np.einsum("tij,tsj->tsi", R, X)
    P = RX + t[:, None]
    z = np.maximum(P[..., 2], 1e-3)
    uv = f * P[..., :2] / z[..., None] + E.lens.c
    J = np.zeros((*z.shape, 2, 3))
    J[..., 0, 0] = J[..., 1, 1] = f / z
    J[..., 0, 2], J[..., 1, 2] = -f * P[..., 0] / z**2, -f * P[..., 1] / z**2
    G = np.concatenate([J @ -S.cross(RX.reshape(-1, 3)).reshape(*z.shape, 3, 3), J], -1)
    e1, n1, ok = E.read(uv, frames)
    # Moldura fora do recorte = dedo na frente (perdoa cedo); recorte fora da moldura = erro da pose.
    w1 = ok / (1 + (e1 / np.where(e1 > 0, cut, 2 * cut))**2)**2
    J1 = np.einsum("tsk,tskj->tsj", n1, G)
    turn = np.roll(uv, -1, 1) - np.roll(uv, 1, 1)
    nor = np.stack([turn[..., 1], -turn[..., 0]], -1)
    nor /= np.maximum(np.linalg.norm(nor, axis=-1, keepdims=True), 1e-9)
    # frente ou verso: a normal sempre aponta para fora do contorno projetado
    side = np.sign(np.einsum("tsk,tsk->t", nor, uv - uv.mean(1, keepdims=True)))
    nor *= np.where(side == 0, 1, side)[:, None, None]
    C = E.C[frames]
    D = np.einsum("tck,tck->tc", C, C)[..., None] + np.einsum("tsk,tsk->ts", uv, uv)[:, None] - 2 * C @ uv.transpose(0, 2, 1)
    j = np.nan_to_num(D, nan=0.).argmin(-1)
    row = np.arange(len(frames))[:, None]
    nj = nor[row, j]
    e2 = np.einsum("tck,tck->tc", C - uv[row, j], nj)       # > 0: recorte para fora da moldura
    w2 = np.isfinite(e2) / (1 + (np.nan_to_num(e2) / np.where(e2 > 0, 3 * cut, cut))**2)**2 * (X.shape[1] / C.shape[1])
    e2 = np.nan_to_num(e2)
    J2 = -np.einsum("tck,tckj->tcj", nj, G[row, j])
    H = np.einsum("ts,tsi,tsj->tij", w1, J1, J1) + np.einsum("ts,tsi,tsj->tij", w2, J2, J2)
    g = np.einsum("ts,tsi,ts->ti", w1, J1, e1) + np.einsum("ts,tsi,ts->ti", w2, J2, e2)
    if not want:
        return H, g
    soft = lambda e, c: c**2 * (1 - 1 / (1 + (e / c)**2))
    cost = (ok * soft(e1, np.where(e1 > 0, cut, 2 * cut))).sum(1) / np.maximum(ok.sum(1), 1) + soft(e2, np.where(e2 > 0, 3 * cut, cut)).mean(1)
    return H, g, cost, e1, ok, e2, uv


def step(H, g, R, t, ease=1e-6):
    H = H + np.eye(6) * (np.trace(H, axis1=1, axis2=2)[:, None, None] * 1e-4 + ease)
    d = -np.linalg.solve(H, g[..., None])[..., 0]
    size = np.linalg.norm(d[:, :3], axis=1, keepdims=True)
    d *= np.minimum(1, .25 / np.maximum(size, 1e-9))
    return S.rodrigues(d[:, :3]) @ R, t + d[:, 3:]


TILTS = [(p, q) for p in (-.5, -.2, .2, .5) for q in (-.5, -.2, .2, .5)] + [(0., 0.)]


def guesses(E, f, a):
    """Retângulo mínimo do recorte com inclinações leves; a peça tem altura 1."""
    (x, y), (w, h), ang = cv2.minAreaRect(E.C[f].astype(np.float32))
    if (w > h) == (a < 1):
        w, h, ang = h, w, ang - 90
    ang = (ang + 90) % 180 - 90
    t = E.lens.ray(np.array([[x, y]]))[0] * E.lens.f / max(h, 1)
    base = S.rodrigues(np.radians([[0, 0, ang]]))[0]
    return [(base @ S.rodrigues(np.array([[p, q, 0.]]))[0], t) for p, q in TILTS]


def alone(E, frames, B, a):
    """Cada quadro em que a peça aparece inteira, sozinho: as melhores inclinações possíveis de cada um."""
    k = len(TILTS)
    pairs = [g for f in frames for g in guesses(E, f, a)]
    R, t = (np.stack(v) for v in zip(*pairs))
    fr = np.repeat(frames, k)
    for cut, times in ((16., 6), (8., 6), (4., 8)):
        for _ in range(times):
            H, g = system(E, fr, R, t, B, cut)
            R, t = step(H, g, R, t)
    cost = system(E, fr, R, t, B, 4., True)[2]
    cost = np.where((t[:, 2] > 0) & np.isfinite(cost) & (R[:, 2, 2] > .2), cost, 1e3)
    return R.reshape(-1, k, 3, 3), t.reshape(-1, k, 3), cost.reshape(-1, k)


def path(R, t, cost, frames, Rc, tc=None, cuts=()):
    """Uma pose por quadro: a que explica o contorno e quase não se mexe no mundo entre vizinhos."""
    n, k = cost.shape
    W = Rc[frames].transpose(0, 2, 1)[:, None] @ R
    if tc is not None:
        P = np.einsum("tij,tkj->tki", Rc[frames].transpose(0, 2, 1), t - tc[frames][:, None])
    best, back = cost[0].copy(), np.zeros((n, k), int)
    shot = np.searchsorted(cuts, frames, side="right")
    for i in range(1, n):
        if shot[i] != shot[i - 1]:
            back[i], best = best.argmin(), cost[i].copy()
            continue
        c = (np.einsum("aij,bij->ab", W[i-1], W[i]) - 1) / 2
        turn = np.degrees(np.arccos(np.clip(c, -1, 1)))
        gap = 1 + .25 * (frames[i] - frames[i-1] - 1)
        go = best[:, None] + 2. * (turn / (4 + gap))**2 / (1 + turn / 40)
        if tc is not None:
            far = np.linalg.norm(P[i-1][:, None] - P[i][None], axis=-1) / (.03 * gap)
            go = go + 2. * far**2 / (1 + far / 3)
        back[i], best = go.argmin(0), go.min(0) + cost[i]
    j = [int(best.argmin())]
    for i in range(n - 1, 0, -1):
        j.append(back[i][j[-1]])
    j = np.array(j[::-1])
    return R[np.arange(n), j], t[np.arange(n), j]


SHIFTS = [(x, y) for y in (0, -.2, .2, -.4, .4) for x in (0, -.12, .12)]


def partly(E, frames, R, t, B):
    """Quadros em que só um pedaço aparece: sai da pose vizinha, deslocada para vários lados."""
    k = len(SHIFTS)
    fr = np.repeat(frames, k)
    R, t = np.repeat(R, k, 0), np.repeat(t, k, 0) + np.tile(np.c_[np.array(SHIFTS), np.zeros(k)], (len(frames), 1))
    R0, t0 = R.copy(), t.copy()
    hold = np.r_[[1 / np.radians(6)**2] * 3, [1 / .15**2] * 2, 1 / .25**2]
    for cut, times in ((30., 6), (12., 6), (6., 6)):
        for _ in range(times):
            H, g = system(E, fr, R, t, B, cut)
            away = np.c_[np.stack([S.rvec(a @ b.T) for a, b in zip(R, R0)]), t - t0]
            R, t = step(H + np.diag(hold), g + away * hold, R, t)
    cost = system(E, fr, R, t, B, 6., True)[2]
    turn = np.degrees(np.arccos(np.clip((np.einsum("tij,tij->t", R, R0) - 1) / 2, -1, 1)))
    cost = cost + 4 * (turn / 6)**2          # mão que segura a peça quase não gira
    return R.reshape(-1, k, 3, 3), t.reshape(-1, k, 3), np.where(np.isfinite(cost), cost, 1e3).reshape(-1, k)


def world_scale(R, t, ok, Rc, tc, guess, cuts=()):
    """Altura real da peça nas unidades da câmera: a que deixa o percurso dela no mundo mais calmo."""
    idx = np.flatnonzero(ok)
    Rt = Rc.transpose(0, 2, 1)
    a, b = np.einsum("tij,tj->ti", Rt, t), np.einsum("tij,tj->ti", Rt, tc)
    gap = 12
    shot = np.searchsorted(cuts, np.arange(len(R)), side="right")
    i = idx[np.isin(idx + gap, idx)]
    i = i[shot[i] == shot[i + gap]]
    if len(i) < 10:
        return guess
    u, v = a[i + gap] - a[i], b[i + gap] - b[i]
    w = np.ones(len(i))
    for _ in range(20):
        s = np.sum(w[:, None] * u * v) / max(np.sum(w[:, None] * v * v), 1e-12)
        e = np.linalg.norm(u - s * v, axis=1)
        w = 1 / (1 + (e / max(np.median(e), 1e-6))**2)
    near = np.median(np.linalg.norm(s * v, axis=1)) > 2 * np.median(e)     # a câmera andou o bastante?
    size = 1 / s if s > 0 else np.inf
    return float(size) if near and .6 * guess < size < 1.6 * guess else guess


def solve_card(row, lens, z, camera=None):
    """Pose da peça plana em todos os quadros. None quando o recorte não é um retângulo rígido.

    Quem segura a peça quase não a move, quem filma sim: a continuidade vale no mundo, com a câmera já
    resolvida. É isso que segura os quadros em que só uma beirada aparece.
    """
    a, loose = SHAPES[row["nome"]]
    m = row["m"]
    E = Edges(m, row["escala"], row.get("zoom"), lens)
    E.drop_hands(row.get("maos") or {}, cuts=lens.cuts)
    n, tem = len(m), E.tem
    walk = camera is not None and "t" in camera
    Rc = np.asarray(camera["R"], float) if camera is not None else np.repeat(np.eye(3)[None], n, 0)
    tc = np.asarray(camera["t"], float) if walk else np.zeros((n, 3))
    whole = np.flatnonzero(tem & (E.whole > .985))
    if len(whole) < 5:
        return None
    r = .07
    R0, t0 = path(*alone(E, whole, rim(a, r), a), whole, Rc, cuts=lens.cuts)
    R, t = np.zeros((n, 3, 3)), np.zeros((n, 3))
    R[whole], t[whole] = R0, t0
    known = np.zeros(n, bool)
    known[whole] = True
    guess = float(np.median(z[whole] / t0[:, 2]))
    size = world_scale(R, t, known, Rc, tc, guess, cuts=lens.cuts) if walk else guess
    W, p = to_world(R, t, Rc, tc / size)
    from areas_target import between
    W, p = between(W, p, known, lens.cuts)
    some, calm = np.flatnonzero(tem & ~known), W
    if len(some):
        R, t = to_camera(W, p, Rc, tc / size)
        part = partly(E, some, R[some], t[some], rim(a, r))
        k = len(SHIFTS)
        Ra, ta, cost = np.repeat(R[:, None], k, 1), np.repeat(t[:, None], k, 1), np.full((n, k), 1e6)
        cost[:, 0] = 0
        Ra[some], ta[some], cost[some] = part
        use = np.flatnonzero(tem)
        R[use], t[use] = path(Ra[use], ta[use], cost[use], use, Rc, tc / size, cuts=lens.cuts)
        W, p = to_world(R, t, Rc, tc / size)
        W, p = between(W, p, tem, lens.cuts)
        calm = between(*to_world(R, t, Rc, tc / size), known, lens.cuts)[0]
    return refine(E, lens, W, p, Rc, tc / size, known, a, r, loose, size, guess, calm)


def to_world(R, t, Rc, tc):
    Rt = Rc.transpose(0, 2, 1)
    return Rt @ R, np.einsum("tij,tj->ti", Rt, t - tc)


def to_camera(W, p, Rc, tc):
    return Rc @ W, np.einsum("tij,tj->ti", Rc, p) + tc


def jumps(W, p, calm, part, cuts, reach=15, limit=6.):
    """Quadro parcial cuja inclinação salta sozinha, longe da dos vizinhos: volta para a deles."""
    n, W, p, calm = len(W), W.copy(), p.copy(), calm.copy()
    shot = np.searchsorted(np.asarray(cuts), np.arange(n), "right")
    W0, p0, odd = W.copy(), p.copy(), np.zeros(n, bool)
    for f in np.flatnonzero(part):
        i = np.arange(max(0, f - reach), min(n, f + reach + 1))
        i = i[shot[i] == shot[f]]
        v = np.stack([S.rvec(a @ W0[f].T) for a in W0[i]])
        mid = np.median(v, 0)
        if np.degrees(np.linalg.norm(mid)) > limit:
            W[f] = calm[f] = S.rodrigues(mid[None])[0] @ W0[f]
            p[f], odd[f] = np.median(p0[i], 0), True
    return W, p, calm, odd


def refine(E, lens, W, p, Rc, tc, known, a, r, loose, size, guess, calm, rounds=36):
    """Todos os quadros juntos no mundo: contorno, continuidade e uma forma só."""
    n = len(W)
    fr, a0, odd = np.arange(n), a, np.zeros(n, bool)
    ref = W[n // 2].copy()
    sig = np.r_[[np.radians(.35)] * 3, [.0015] * 3]
    M = np.zeros((n, 6, 6))
    M[:, :3, :3] = M[:, 3:, 3:] = Rc                    # passo no mundo visto da câmera
    for it in range(rounds):
        cut = (24., 12., 6., 4.)[min(it // 6, 3)]
        if it == 18:
            W, p, calm, odd = jumps(W, p, calm, E.tem & ~known, lens.cuts)
        B = rim(a, r)
        R, t = to_camera(W, p, Rc, tc)
        H, g = system(E, fr, R, t, B, cut)
        H, g = M.transpose(0, 2, 1) @ H @ M, np.einsum("tji,tj->ti", M, g)
        H[~E.tem], g[~E.tem] = 0, 0
        # Só uma beirada à vista não diz a inclinação: ela fica perto da que a peça tinha antes e depois.
        k = (1 + 60 * max(0, 1 - it / 12)) / np.radians(5)**2 * ~known
        k = np.where(odd, 1e3 / np.radians(5)**2, k)
        H[:, :3, :3] += np.eye(3) * k[:, None, None]
        g[:, :3] += np.stack([S.rvec(a_ @ b_.T) for a_, b_ in zip(W, calm)]) * k[:, None]
        rv = np.stack([S.rvec(q @ ref.T) for q in W])
        for i in range(1, n):
            k = np.linalg.norm(rv[i])
            if k > 1e-6:
                rv[i] = min((rv[i], rv[i] * (1 - 2 * np.pi / k)), key=lambda v: np.linalg.norm(v - rv[i-1]))
        d = S.solve_time(H, g, np.c_[rv, p], sig, lens.cuts, None)
        d *= np.minimum(1, np.r_[[.2] * 3, [.2] * 3] / np.maximum(np.abs(d), 1e-9)).min(1, keepdims=True)
        W, p = S.rodrigues(rv + d[:, :3]) @ ref, p + d[:, 3:]
        if it >= 20 and it % 3 == 2:             # forma: proporção e canto, com todos os quadros
            R, t = to_camera(W, p, Rc, tc)
            total = lambda a_, r_: system(E, fr, R, t, rim(a_, r_), cut, True)[2][known].mean() + .1 * ((a_ - a0) / loose)**2
            for d_ in (.01, .003):
                a = min((a - d_, a, a + d_), key=lambda v: total(v, r))
                r = min((max(r - d_, .02), r, min(r + d_, .2)), key=lambda v: total(a, v))
    R, t = to_camera(W, p, Rc, tc)
    B = rim(a, r)
    _, _, cost, e1, ok, e2, uv = system(E, fr, R, t, B, 3., True)
    # Erro só no que é moldura à vista: dedo na frente fica de fora.
    sight = ok & (e1 < 6)
    err = np.array([np.median(np.abs(e1[f, sight[f]])) if sight[f].sum() >= 8 else np.nan for f in range(n)])
    out = np.nanpercentile(np.where(np.isfinite(e2), e2, np.nan), 90, axis=1)    # recorte sobrando para fora
    good = E.tem & np.isfinite(err) & (err < 4) & (out < 8) & (sight.sum(1) >= 12)
    return dict(R=R, t=t * size, pontos=np.c_[B, np.zeros(len(B))] * size, erro_px=err, bons=good, proporcao=a, raio=r,
                altura=size, chute=guess, fora=out, visivel=sight.sum(1), inteiro=known, mundo=(W, p))


PHONES = {"cell phone", "phone", "smartphone", "tablet"}


def visible_lines(masks, scale, hands=(), present=None, cuts=()):
    """Extract straight, outward-facing edge evidence for frame-clipped screens in original pixels."""
    n, h, w = masks.shape
    if not np.isfinite(scale) or scale <= 0:
        return []
    touches = (masks[:, :3].any((1, 2)) | masks[:, -3:].any((1, 2))
               | masks[:, :, :3].any((1, 2)) | masks[:, :, -3:].any((1, 2)))
    frames = np.flatnonzero(touches if present is None else (touches & present))
    shot = np.searchsorted(cuts, np.arange(n), side="right")
    hand_frames = np.asarray(sorted(f for f in hands if 0 <= f < n), dtype=int)
    result = []
    for f in frames:
        contours = cv2.findContours(masks[f].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        points = contour[:, 0].astype(float)
        if not len(points):
            continue
        margin = np.minimum(points, [w - 1, h - 1] - points).min(axis=1)
        span = max(np.ptp(points, axis=0))
        if margin.min() > 2 or span < 30:
            continue
        poly = cv2.approxPolyDP(contour, max(1.2, min(3., .009 * span)), True)[:, 0].astype(float)
        center = points.mean(axis=0)
        recent = hand_frames[(shot[hand_frames] == shot[f]) & (abs(hand_frames - f) <= 2)]
        hand = None
        if len(recent):
            key = int(recent[np.argmin(abs(recent - f))])
            hand = cv2.resize(np.asarray(hands[key], np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            hand = cv2.dilate(hand, np.ones((11, 11), np.uint8))
        # A screen clipped along its long side can still show a reliable short edge.
        minimum = max(12., min(.19 * span, .45 * min(np.ptp(points, axis=0))))
        lines = []
        for start, end in zip(poly, np.roll(poly, -1, axis=0)):
            length = np.linalg.norm(end - start)
            if length < minimum:
                continue
            middle = start + np.linspace(.15, .85, 9)[:, None] * (end - start)
            if np.any(middle < 3) or np.any(middle >= [w - 3, h - 3]):
                continue
            if hand is not None and hand[tuple(middle.astype(int).T[::-1])].any():
                continue
            tangent = (end - start) / length
            normal = np.array([-tangent[1], tangent[0]])
            if normal @ (start - center) < 0:
                normal = -normal
            offset = normal @ start
            # Indentations from an occluder do not support the visible silhouette.
            if np.percentile(points @ normal - offset, 96) > 3.5:
                continue
            middle = (middle + .5) / scale - .5
            lines.append([*normal, float(normal @ middle[4]), (length / scale)])
        if lines:
            result.append([int(f), lines])
    return result


def fit_visible_lines(vertices, rotation, translation, focal, center, lines):
    """Update only plausible image-plane rotation and location; return a checked per-frame proposal."""
    from scipy.optimize import least_squares

    lines = np.asarray(lines, float)
    if lines.ndim != 2 or lines.shape[1] != 4 or not len(lines) or not np.isfinite(lines).all():
        return None
    normals, offsets = lines[:, :2], lines[:, 2]
    if not np.allclose(np.linalg.norm(normals, axis=1), 1, atol=.01):
        return None
    pivot = vertices.mean(axis=0)
    base = rotation @ pivot + translation
    if base[2] <= 0:
        return None
    local = vertices - pivot
    limit = max(8., min(140., float(lines[:, 3].max()) * .45))

    def pose(delta):
        co, si = np.cos(delta[0]), np.sin(delta[0])
        r = np.array([[co, -si, 0], [si, co, 0], [0, 0, 1]]) @ rotation
        p = base * np.exp(delta[3])
        p[:2] += delta[1:3] * p[2] / focal
        return r, p - r @ pivot

    def project(delta):
        r, t = pose(delta)
        points = local @ r.T + (r @ pivot + t)
        if not np.isfinite(points).all() or np.any(points[:, 2] <= 1e-6):
            return None
        return center + focal * points[:, :2] / points[:, 2:]

    def edges(delta):
        screen = project(delta)
        if screen is None:
            return np.full(len(lines), 1e4)
        return (screen @ normals.T).max(axis=0) - offsets

    zero = np.zeros(4)
    before = np.abs(edges(zero))
    if before.max() > max(28., 2 * limit) or before.mean() < .8 or np.any(lines[:, 3] <= 0):
        return None

    # A support value alone can match the wrong corner of a tilted screen.
    # Match the outward tangent of a straight rim section as well. Both the
    # front and back rings can define an apparent edge. Never use corner arcs.
    screen = project(zero)
    if screen is None or len(screen) != 8 * (RIM + 6):
        return None
    start = np.arange(0, len(screen), RIM + 6)
    ends = np.column_stack((start, start + RIM - 1))
    sides = screen[ends]
    direction = sides[:, 1] - sides[:, 0]
    length = np.linalg.norm(direction, axis=1)
    outward = direction[:, ::-1] * [1, -1] / np.maximum(length[:, None], 1)
    mid = sides.mean(axis=1)
    outward[np.sum(outward * (mid - screen.mean(axis=0)), axis=1) < 0] *= -1
    valid = (normals @ outward.T > np.cos(.26)) & (length > .75 * lines[:, 3, None])
    keep = valid.any(axis=1)
    if not keep.any():
        return None
    match = np.where(valid, normals @ mid.T, -np.inf).argmax(axis=1)[keep]
    segment = ends[match]
    weight = np.clip(lines[keep, 3] / length[match], .3, 1) * .5

    def residual(delta):
        uv = project(delta)
        if uv is None:
            return np.full(len(lines) + len(segment) + 4, 1e4)
        gap = (uv @ normals.T).max(axis=0) - offsets
        tangent = uv[segment[:, 1]] - uv[segment[:, 0]]
        tilt = (tangent * normals[keep]).sum(axis=1) * weight
        return np.r_[gap, tilt, delta * [35., .08, .08, 90.]]

    bounds = np.array([.22, limit, limit, .14])
    fit = least_squares(residual, zero, bounds=(-bounds, bounds), loss="soft_l1", f_scale=4., max_nfev=30)
    delta = fit.x
    # Without opposing edges scale is ambiguous. Remove any depth correction
    # and project the displacement back onto the observable direction(s).
    if np.min(normals @ normals.T) > -.75:
        delta[3] = 0
        if len(lines) == 1:
            delta[1:3] = normals[0] * (delta[1:3] @ normals[0])
        delta[1:3] -= np.linalg.lstsq(normals, edges(delta), rcond=.15)[0]
        if np.linalg.norm(delta[1:3]) > limit:
            return None
    after = np.abs(edges(delta))
    if after.mean() + .4 >= before.mean() or np.any(after > before + 1.5):
        return None
    return (*pose(delta), float(before.mean()), float(after.mean()))


def screen_path(proposals, duration, fps, long_side):
    """Robust screen-space correction inside one contiguous, visible shot.

    Only the residual pose is smoothed. Handheld motion of the original camera
    and the raw phone solve stay intact. Missing edges have zero data weight.
    """
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve

    n = duration
    valid = np.isfinite(proposals).all(1)
    if n < 3:
        return np.nan_to_num(proposals)
    if valid.sum() < 3:
        return np.zeros((n, 4))
    scale = max(1., long_side / 960.)
    fps = float(np.clip(fps, 8, 120))
    radius = max(2, int(round(fps * .35)))
    times = np.arange(n)
    where = times[valid]
    nearest = np.minimum(times - np.maximum.accumulate(np.where(valid, times, -2 * radius)),
                         np.minimum.accumulate(np.where(valid, times, n + 2 * radius)[::-1])[::-1] - times)
    # Independent controls test the path in frames excluded from its fit.
    trusted = valid.copy()
    if len(where) >= 12:
        trusted[where[2::5]] = False
    y = np.nan_to_num(proposals)
    speed = diags([-1., 1.], [0, 1], shape=(n - 1, n), format="csc")
    accel = diags([1., -2., 1.], [0, 1, 2], shape=(n - 2, n), format="csc")
    regular = (fps * .08)**2 * (speed.T @ speed) + (fps * .18)**4 * (accel.T @ accel)
    prior = .018 + np.clip(nearest / radius - .6, 0, 1)**2
    weight = trusted.astype(float)
    for _ in range(5):
        smooth = spsolve((regular + diags(weight + prior)).tocsc(), weight[:, None] * y)
        dist = np.linalg.norm((smooth - y) / [6 * scale, 6 * scale, .055, .04], axis=1)
        weight = trusted / np.sqrt(1 + dist**2)
    # A short gap may borrow adjacent evidence. Long gaps gently decay to the
    # original pose and cannot continue a last known correction indefinitely.
    fade = np.clip((nearest / radius - .7) / 1.3, 0, 1)
    smooth *= (.5 + .5 * np.cos(np.pi * fade))[:, None]
    return smooth

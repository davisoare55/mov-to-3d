"""Peça redonda (lata): pose completa, com o giro em torno do próprio eixo.

O contorno de um cilindro diz onde ele está e para onde o eixo aponta, mas é igual em qualquer giro.
Quem diz o giro é a estampa. Cada quadro resolvido vira referência: os detalhes dele pousam na
superfície da peça e servem para achar os outros quadros, perto ou longe no tempo. Assim a peça que sai
de cena, passa por um reflexo forte ou dá a volta na mão reencontra a mesma posição. O giro acumulado
entre duas referências que se reconhecem é repartido pelo caminho.

Unidades internas: a altura da lata vale 1 e o eixo dela é o Y.
"""
import cv2
from areas_masks import bounds
import numpy as np

import areas_solve as S
from areas_clip import seek
from areas_card import Edges, step, system, to_camera, to_world, world_scale

_crew = None


def together(f, items):
    """f em cada item, na ordem, vários ao mesmo tempo: o OpenCV e o NumPy trabalham fora da fila do Python."""
    global _crew
    items = list(items)
    if len(items) < 2:
        return [f(v) for v in items]
    if _crew is None:
        from concurrent.futures import ThreadPoolExecutor
        _crew = ThreadPoolExecutor(6)
    return list(_crew.map(f, items))


# diâmetro / altura mais comum e quanto pode variar
SHAPES = {"can": (.54, .05), "soda can": (.54, .05), "beer can": (.54, .05), "tin can": (.68, .15)}
NECK, LID = .085, .81       # altura do estreitamento e largura da tampa em relação ao corpo
AROUND, TALL, DISC = 240, 80, 48
WIDE = .22                  # vizinhança que define o que é claro ou escuro, em relação à peça
GRID = 96                   # amostras do contorno


def surface(a):
    """Pontos, normais e lugar no rótulo: lateral, tampa e fundo. (K,3), (K,3)."""
    th = (np.arange(AROUND) + .5) / AROUND * 2 * np.pi
    y = ((np.arange(TALL) + .5) / TALL - .5) * (1 - 2 * NECK)
    Y, H = np.meshgrid(y, th, indexing="ij")
    N = np.stack([np.cos(H), np.zeros_like(H), np.sin(H)], -1).reshape(-1, 3)
    X = N * a / 2
    X[:, 1] = Y.ravel()
    g = ((np.arange(DISC) + .5) / DISC * 2 - 1)
    u, v = (q.ravel() for q in np.meshgrid(g, g))
    inside = np.hypot(u, v) < .97
    r = LID * a / 2
    caps = [np.c_[u[inside] * r, np.full(inside.sum(), s * .5), v[inside] * r] for s in (-1, 1)]
    return np.r_[X, caps[0], caps[1]], np.r_[N, np.tile([0, -1., 0], (len(caps[0]), 1)), np.tile([0, 1., 0], (len(caps[1]), 1))]


def silhouette(lens, R, t, a, many=GRID):
    """Pontos da peça que formam o contorno visto em cada pose: (T,S,3) nas coordenadas da peça."""
    q = np.arange(48) / 48 * 2 * np.pi
    ring = lambda y, r: np.c_[r * np.cos(q), np.full(48, y), r * np.sin(q)]
    X = np.r_[ring(-.5, LID * a / 2), ring(-.5 + NECK, a / 2), ring(.5 - NECK, a / 2), ring(.5, LID * a / 2)]
    uv = lens.project(np.einsum("tij,sj->tsi", R, X) + t[:, None])
    out = np.empty((len(R), many, 3))
    for i, p in enumerate(uv):
        j = cv2.convexHull(p.astype(np.float32), returnPoints=False).ravel()
        j = np.r_[j, j[0]]
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[j], axis=0), axis=1))]
        s = (np.arange(many) + .5) / many * d[-1]
        out[i] = np.stack([np.interp(s, d, X[j, k]) for k in range(3)], 1)
    return out


class Look:
    """Imagem de cada quadro em volta da peça, sem a luz geral, e onde ela é mesmo peça."""

    def __init__(self, crops, m, lens, scale, zoom):
        self.lens, self.scale, self.zoom = lens, scale, zoom
        self.at, self.gray, self.im, self.ok = {}, {}, {}, {}

        def treat(item):
            f, (x0, y0, g) = item
            h, w = g.shape
            on = m[f][y0:y0 + h, x0:x0 + w].astype(np.uint8)
            if on.sum() < 60:
                return None
            side = np.sqrt(on.sum())
            deep = cv2.erode(np.pad(on, 1), np.ones((3, 3), np.uint8), iterations=max(1, int(side * .015)))[1:-1, 1:-1]
            v, k = g.astype(np.float32), on.astype(np.float32)
            blur = lambda q: cv2.GaussianBlur(q, (0, 0), max(3., WIDE * side))
            base = blur(v * k) / np.maximum(blur(k), 1e-3)
            power = np.sqrt(blur((v - base)**2 * k) / np.maximum(blur(k), 1e-3))
            z = np.where(on > 0, (v - base) / (power + 6), 0)
            return f, (x0, y0), g, deep.astype(np.float32), [self.slopes(cv2.GaussianBlur(z, (0, 0), s)) for s in (2.2, .8)]
        for got in together(treat, crops.items()):
            if got:
                f, self.at[f], self.gray[f], self.ok[f], self.im[f] = got

    @staticmethod
    def slopes(z):
        return z, cv2.Sobel(z, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(z, cv2.CV_32F, 0, 1, scale=1 / 8)

    def pixel(self, f, uv):
        """Coordenada da solução para pixel do recorte guardado."""
        p = ((uv - self.lens.c) * self.zoom[f] + self.lens.c + .5) * self.scale - .5
        return p - self.at[f]

    def back(self, f, p):
        return ((np.asarray(p, float) + self.at[f] + .5) / self.scale - .5 - self.lens.c) / self.zoom[f] + self.lens.c

    def read(self, f, uv, fine):
        p = self.pixel(f, uv).astype(np.float32)
        get = lambda q, how=cv2.INTER_LINEAR: cv2.remap(q, p[:, 0][None], p[:, 1][None], how, borderValue=0)[0]
        z, gx, gy = (get(q) for q in self.im[f][fine])
        k = self.scale * self.zoom[f]
        return z, np.c_[gx, gy] * k, get(self.ok[f]) > .99


class Label:
    """O rótulo: valor e confiança de cada ponto da superfície."""

    def __init__(self, a):
        self.X, self.N = surface(a)
        self.v, self.w = np.zeros((2, len(self.X)))

    def view(self, lens, R, t):
        P = self.X @ R.T + t
        n = self.N @ R.T
        face = -np.einsum("kj,kj->k", n, P) / np.linalg.norm(P, axis=1)
        return P, lens.project(P), face

    def add(self, look, f, R, t, cap=12.):
        _, uv, face = self.view(look.lens, R, t)
        j = np.flatnonzero(face > .25)
        if not len(j) or f not in look.im:
            return
        z, _, ok = look.read(f, uv[j], 1)
        j, z = j[ok], z[ok]
        w = face[j]**2
        self.v[j] = (self.v[j] * self.w[j] + z * w) / (self.w[j] + w)
        self.w[j] = np.minimum(self.w[j] + w, cap)

    def pull(self, look, f, R, t, fine, thin=1):
        """Equações 6x6 que encaixam o rótulo na imagem, concordância e quantos pontos contaram."""
        P, uv, face = self.view(look.lens, R, t)
        j = np.flatnonzero((face > .2) & (self.w > .3))[::thin]
        if not len(j) or f not in look.im:
            return np.zeros((6, 6)), np.zeros(6), 0., 0
        z, g, ok = look.read(f, uv[j], fine)
        j, z, g = j[ok], z[ok], g[ok]
        if len(j) < 120 / thin:
            return np.zeros((6, 6)), np.zeros(6), 0., 0
        v = self.v[j]
        k = face[j] * np.minimum(self.w[j], 3)
        # ganho e nível da imagem deste quadro
        zc, vc = z - np.average(z, weights=k), v - np.average(v, weights=k)
        gain = np.clip(np.sum(k * zc * vc) / max(np.sum(k * zc * zc), 1e-9), .4, 2.5)
        e = gain * zc - vc
        same = np.sum(k * zc * vc) / max(np.sqrt(np.sum(k * zc**2) * np.sum(k * vc**2)), 1e-9)
        k = k / (1 + (e / .6)**2)**2
        p = P[j]
        q = p - t
        f_ = look.lens.f / p[:, 2]
        gx, gy = gain * g[:, 0] * f_, gain * g[:, 1] * f_
        d = np.c_[gx, gy, -(gx * p[:, 0] + gy * p[:, 1]) / p[:, 2]]
        J = np.c_[np.cross(q, d), d]
        return (J * k[:, None]).T @ J, (J * k[:, None]).T @ e, float(same), len(j)


def lift(lens, uv, R, t, a):
    """Pontos da imagem levados à superfície: (N,3) na peça; NaN quando o raio não acerta."""
    d = lens.ray(uv) @ R
    o = -t @ R
    A, B, C = d[:, 0]**2 + d[:, 2]**2, d[:, 0] * o[0] + d[:, 2] * o[2], o[0]**2 + o[2]**2 - a * a / 4
    disc = B * B - A * C
    with np.errstate(all="ignore"):
        s = (-B - np.sqrt(np.where(disc > 0, disc, np.nan))) / A
        X = o + s[:, None] * d
        X[~(np.abs(X[:, 1]) < .5 - NECK)] = np.nan
        end = -np.sign(d[:, 1]) * .5
        Y = o + ((end - o[1]) / d[:, 1])[:, None] * d
    on = np.isnan(X[:, 0]) & (np.hypot(Y[:, 0], Y[:, 2]) < LID * a / 2)
    X[on] = Y[on]
    return X


def slide(look, f, g, R, t, R1, t1, a):
    """Pontos seguidos do quadro f ao g: (X na peça, uv em g). O palpite de partida é a pose prevista."""
    ok = (look.ok[f] * 255).astype(np.uint8)
    p = cv2.goodFeaturesToTrack(look.gray[f], 160, .004, 3, mask=ok, blockSize=5)
    none = np.zeros((0, 3)), np.zeros((0, 2))
    if p is None or len(p) < 8:
        return none
    X = lift(look.lens, look.back(f, p[:, 0]), R, t, a)
    q = np.isfinite(X[:, 0])
    if q.sum() < 8:
        return none
    p, X = p[q], X[q]
    guess = look.pixel(g, look.lens.project(X @ R1.T + t1))[:, None].astype(np.float32)
    tall, wide = np.maximum(look.gray[f].shape, look.gray[g].shape)
    A, B = (cv2.copyMakeBorder(v, 0, tall - v.shape[0], 0, wide - v.shape[1], cv2.BORDER_REPLICATE) for v in (look.gray[f], look.gray[g]))
    how = dict(winSize=(17, 17), maxLevel=3, criteria=(3, 30, .01))
    u, st, _ = cv2.calcOpticalFlowPyrLK(A, B, p, guess.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **how)
    b, sb, _ = cv2.calcOpticalFlowPyrLK(B, A, u, p.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **how)
    q = (st.ravel() > 0) & (sb.ravel() > 0) & (np.linalg.norm(b - p, axis=-1).ravel() < 1.)
    return X[q], look.back(g, u[q][:, 0])


def dots(lens, X, uv, R, t, cut):
    q = X @ R.T
    P = q + t
    e = lens.project(P) - uv
    k = 1 / (1 + (np.linalg.norm(e, axis=1) / cut)**2)**2
    f = lens.f / P[:, 2]
    d = np.zeros((len(P), 2, 3))
    d[:, 0, 0] = d[:, 1, 1] = f
    d[:, :, 2] = -f[:, None] * P[:, :2] / P[:, 2:]
    J = np.concatenate([d @ -S.cross(q), d], -1)
    return np.einsum("n,nki,nkj->ij", k, J, J), np.einsum("n,nki,nk->i", k, J, e)


def outer(E, f, R, t, a, cut):
    H, g = system(E, np.array([f]), R[None], t[None], silhouette(E.lens, R[None], t[None], a), cut)
    return H[0], g[0]


# Peso de cada prova. Amostras vizinhas repetem informação, por isso valem menos que uma medida solta.
RIMS, INK, FLOW = .15, .18, .6


def fit(E, look, label, f, R, t, a, pts=None, still=None, plan=((8., 0, 6), (3., 1, 8)), thin=2):
    """Uma pose num quadro: contorno + rótulo + pontos do quadro anterior."""
    same = many = 0
    for cut, fine, times in plan:
        for _ in range(times):
            H, g = outer(E, f, R, t, a, cut)
            H, g = H * RIMS, g * RIMS
            if label is not None and f in look.im:
                h, b, same, many = label.pull(look, f, R, t, fine, thin)
                H, g = H + INK * thin * h, g + INK * thin * b
            if pts is not None and len(pts[0]) >= 6:
                h, b = dots(E.lens, *pts, R, t, max(2., cut / 2))
                H, g = H + FLOW * h, g + FLOW * b
            if still is not None:               # quase nada à vista: fica onde estava no mundo
                R0, t0, k = still
                H = H + np.diag(k)
                g = g + np.r_[S.rvec(R @ R0.T), t - t0] * k
            R1, t1 = step(H[None], g[None], R[None], t[None])
            small = np.abs(np.r_[S.rvec(R1[0] @ R.T), (t1[0] - t) / t[2]]).max() < 2e-5
            R, t = R1[0], t1[0]
            if small:
                break
    return R, t, same, many


def begin(E, f, a):
    """Duas leituras do contorno num quadro só: eixo tombado para perto ou para longe da câmera."""
    (x, y), (w, h), ang = cv2.minAreaRect(E.C[f][np.isfinite(E.C[f][:, 0])].astype(np.float32))
    if w > h:
        w, h, ang = h, w, ang - 90
    # As oito inclinações descem juntas: são contas independentes do mesmo quadro.
    tilts = np.radians([-65, -45, -25, -10, 10, 25, 45, 65])
    R = S.rodrigues(np.radians([[0, 0, ang]])) @ S.rodrigues(np.c_[tilts, np.zeros((8, 2))])
    t = np.repeat(E.lens.ray(np.array([[x, y]])) * E.lens.f / max(w / a, 1), len(R), 0)
    at = np.full(len(R), f)
    for cut, times in ((16., 8), (6., 10), (3., 10)):
        for _ in range(times):
            R, t = step(*system(E, at, R, t, silhouette(E.lens, R, t, a), cut), R, t)
    cost = system(E, at, R, t, silhouette(E.lens, R, t, a), 3., True)[2]
    out = [(float(c), r, p) for c, r, p in zip(cost, R, t) if p[2] > 0 and np.isfinite(c)]
    return sorted(out, key=lambda v: v[0])


def ride(E, f, R, t, a, pts):
    """Leva a pose pelos pontos seguidos, sem o rótulo: aguenta movimento grande de um quadro ao outro."""
    for cut in (40., 40., 40., 15., 15., 15., 6., 6., 6., 3., 3., 3.):
        H, g = dots(E.lens, *pts, R, t, cut)
        h, b = outer(E, f, R, t, a, max(cut, 6.))
        R, t = (v[0] for v in step((H + RIMS * h)[None], (g + RIMS * b)[None], R[None], t[None]))
    return R, t


def cover(E, f, B, R, t):
    """(recorte fora da peça desenhada, peça desenhada fora do recorte), frações da área do recorte."""
    P = B @ R.T + t
    if P[:, 2].min() <= 0:
        return 1., 9.
    x0, y0, k = E.A[f]
    p = ((E.lens.project(P) - E.lens.c) * E.zoom[f] + E.lens.c + .5) * E.scale
    if not np.isfinite(p).all() or np.abs(p).max() > 1e5:
        return 1., 9.
    draw = np.zeros(E.inside[f].shape, np.uint8)
    cv2.fillPoly(draw, [np.round((p - [x0, y0]) / k - .5).astype(np.int32)], 1)
    x, y = x0 + (np.arange(len(draw)) + .5) * k, y0 + (np.arange(len(draw)) + .5) * k
    draw = (draw > 0) & (x > 0) & (x < E.size[0]) & ((y > 0) & (y < E.size[1]))[:, None]
    m = E.inside[f]
    return float((m & ~draw).sum() / max(m.sum(), 1)), float((draw & ~m).sum() / max(m.sum(), 1))

def crop(gray, m):
    """(x, y, imagem) em volta da peça, com folga."""
    x, y, w, h = bounds(m)
    e = int(.25 * max(w, h)) + 8
    x0, y0 = max(0, x - e), max(0, y - e)
    return x0, y0, gray[y0:y + h + e, x0:x + w + e].copy()


class Broad:
    """O recorte de cada quadro na resolução do vídeo, aberto só quando é pedido."""

    def __init__(self, m, size):
        self.m, self.size = m, size

    def __getitem__(self, f):
        return cv2.GaussianBlur(cv2.resize(self.m[f].astype(np.float32), self.size, interpolation=cv2.INTER_LINEAR), (0, 0), 1) > .5


def sharp(video, first, masks, scale, side=1920):
    """Pedaços em volta de cada alvo com o detalhe que a leitura reduzida perde. None quando ela já é a do vídeo.

    O vídeo é aberto de novo e só o que cerca os alvos fica na memória.
    """
    cap = cv2.VideoCapture(str(video))
    try:
        size = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        full = min(1., side / max(*size, 1))
        if full < 1.2 * scale:
            return None
        seek(cap, first, video)
        out, broad = [{} for _ in masks], None
        for f in range(len(masks[0])):
            ok, img = cap.read()
            if not ok:
                return None
            here = [i for i, m in enumerate(masks) if m[f].any()]
            if not here:
                continue
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if full < 1:
                g = cv2.resize(g, None, fx=full, fy=full, interpolation=cv2.INTER_AREA)
            broad = broad or [Broad(m, g.shape[::-1]) for m in masks]
            for i in here:
                on = broad[i][f]
                if on.any():
                    out[i][f] = crop(g, on)
    finally:
        cap.release()
    return [dict(recortes=c, m=b, escala=full) for c, b in zip(out, broad)] if broad else None


def yaw(h):
    c, s, o, i = np.cos(h), np.sin(h), np.zeros_like(h), np.ones_like(h)
    return np.stack([np.stack([c, o, s], -1), np.stack([o, i, o], -1), np.stack([-s, o, c], -1)], -2)


class Marks:
    """Detalhes da estampa em cada quadro e as parecenças entre dois quadros."""

    def __init__(self, look, fine=None):
        """fine: a mesma peça na resolução do vídeo. Seus detalhes se somam aos da leitura reduzida."""
        self.uv, self.d, self.pair = {}, {}, {}

        def read(f):
            g = look.gray[f]
            z = 2 if max(g.shape) < 500 else 1
            big = cv2.resize(cv2.createCLAHE(3, (4, 4)).apply(g), None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
            k, d = cv2.SIFT_create(700, contrastThreshold=.01, edgeThreshold=15).detectAndCompute(big, cv2.resize((look.ok[f] > .5).astype(np.uint8) * 255, big.shape[::-1]))
            if d is None or len(k) < 8:
                return None
            return f, look.back(f, (np.array([q.pt for q in k]) + .5) / z - .5), np.sqrt(d / (d.sum(1, keepdims=True) + 1e-9)).astype(np.float32)
        for got in together(read, look.im):
            if got:
                f, self.uv[f], self.d[f] = got
        self.low, self.fine = {f: len(u) for f, u in self.uv.items()}, Marks(fine) if fine is not None else None
        if fine is not None:
            for f, u in self.fine.uv.items():
                self.uv[f] = np.r_[self.uv[f], u] if f in self.uv else u

    def match(self, k, g):
        """(detalhes de k, detalhes de g) que se escolhem mutuamente e sem rival parecido."""
        if (k, g) not in self.pair:
            self.pair[k, g] = self.alone(k, g) if self.fine is None else self.both(k, g)
        return self.pair[k, g]

    def alone(self, k, g):
        if k not in self.d or g not in self.d:
            return np.zeros((2, 0), int)
        C = self.d[g] @ self.d[k].T
        j, i = C.argmax(1), np.arange(len(C))
        back = np.ascontiguousarray(C.T).argmax(1)[j] == i
        top = C[i, j].copy()
        C[i, j] = -1
        far = lambda c: np.sqrt(np.maximum(2 - 2 * c, 1e-9))
        q = back & (far(top) < .82 * far(C.max(1)))
        return np.array([j[q], i[q]])

    def both(self, k, g):
        """Pares das duas resoluções, cada uma comparada só com ela mesma. O detalhe visto nas duas conta uma vez."""
        fine = self.fine
        a, b = self.alone(k, g), fine.match(k, g)
        if a.shape[1] and b.shape[1]:
            far = lambda f, i, j: np.linalg.norm(fine.uv[f][j][:, None] - self.uv[f][i][None], axis=-1)
            b = b[:, ~((far(k, a[0], b[0]) < 2) & (far(g, a[1], b[1]) < 2)).any(1)]
        return np.c_[a, b + np.array([[self.low.get(k, 0)], [self.low.get(g, 0)]])]


SOURCES = 14                # quantas referências participam de cada quadro


class Map:
    """Quadros já resolvidos e o que falta para achar os outros."""

    def __init__(self, E, look, marks, a, Rc, tc, cuts=(), talk=None):
        n = len(E.tem)
        self.E, self.look, self.M, self.a, self.Rc, self.tc, self.talk = E, look, marks, a, Rc, tc, talk
        self.R, self.t = np.repeat(np.eye(3)[None], n, 0), np.zeros((n, 3))
        self.ok, self.hits = np.zeros(n, bool), np.zeros(n, int)
        self.shot = np.searchsorted(np.asarray(cuts), np.arange(n), "right")
        self.K = np.array([[E.lens.f, 0, E.lens.c[0]], [0, E.lens.f, E.lens.c[1]], [0, 0, 1.]])
        self.keys, self.edges = [], {}

    def start(self, f, R, t):
        self.R[f], self.t[f], self.ok[f], self.keys = R, t, True, [f]

    def lifted(self, k, g):
        j, i = self.M.match(k, g)
        if len(j) < 6:
            return None
        X = lift(self.E.lens, self.M.uv[k][j], self.R[k], self.t[k], self.a)
        q = np.isfinite(X[:, 0])
        return (X[q], self.M.uv[g][i[q]]) if q.sum() >= 6 else None

    def carry(self, k, g):
        """Pose de k levada a g como se a peça estivesse parada no mundo."""
        return self.Rc[g] @ self.Rc[k].T @ self.R[k], self.Rc[g] @ self.Rc[k].T @ (self.t[k] - self.tc[k]) + self.tc[g]

    def pnp(self, X, u):
        try:
            ok, rv, tv, on = cv2.solvePnPRansac(X, u, self.K, None, iterationsCount=200, reprojectionError=3., flags=cv2.SOLVEPNP_AP3P)
        except cv2.error:
            return None
        if not ok or on is None or len(on) < 6 or not tv[2, 0] > 0:
            return None
        return len(on), S.rodrigues(rv.T)[0], tv[:, 0]

    def miss(self, p, R, t):
        return np.linalg.norm(self.E.lens.project(p[0] @ R.T + t) - p[1], axis=1)

    def near(self, g, reach):
        # A janela de fluxo é local. Preserve a ordem nos empates do argsort.
        g = int(g)
        lo,hi = max(0,g-reach),min(len(self.ok),g+reach+1)
        valid = self.ok[lo:hi] & (self.shot[lo:hi] == self.shot[g])
        valid[g-lo] = False
        k = np.flatnonzero(valid) + lo
        return list(k[np.argsort(np.abs(k - g))])

    def sources(self, g):
        near = self.near(g, 12)[:4]
        rest = [k for k in self.keys if k != g and k not in near]
        together(lambda k: self.M.match(k, g), near + rest)
        rest = sorted(rest, key=lambda k: -self.M.match(k, g).shape[1])[:SOURCES - len(near)]
        return {k: v for k, v in ((k, self.lifted(k, g)) for k in near + rest) if v is not None}

    def place(self, g):
        """Melhor pose do quadro g a partir de tudo o que já está resolvido."""
        E, look = self.E, self.look
        src = self.sources(g)
        found = sorted(((q[0], k, q[1], q[2]) for k, q in zip(src, together(lambda v: self.pnp(*v), src.values())) if q), key=lambda v: -v[0])
        starts, flow = [v[2:] for v in found[:5]], []
        for k in self.near(g, 2)[:2]:
            R, t = self.carry(k, g)
            starts.append((R, t))
            for _ in range(2):
                p = slide(look, k, g, self.R[k], self.t[k], R, t, self.a)
                if len(p[0]) < 12:
                    break
                R, t = ride(E, g, R, t, self.a, p)
            else:
                flow.append(p)
                starts.append((R, t))
        best, kept, sets = None, [], list(src.values()) + flow
        for R, t in starts:
            if np.isfinite(t).all() and not any(np.linalg.norm(S.rvec(R @ q.T)) < .07 for q, _ in kept):
                kept.append((R, t))
        close = [(*self.carry(k, g), abs(g - k)) for k in self.near(g, 3)[:2]]
        for R, t in self.settle(g, kept, sets):
            if not (np.isfinite(t).all() and t[2] > 0):
                continue
            B = silhouette(E.lens, R[None], t[None], self.a)
            rim = float(system(E, np.array([g]), R[None], t[None], B, 3., True)[2][0])
            out, over = cover(E, g, B[0], R, t)
            hits = [int((self.miss(v, R, t) < 2.5).sum()) for v in src.values()] or [0]
            runs = [self.miss(v, R, t) < 2. for v in flow] or [np.zeros(1)]
            run = max(runs, key=np.sum)
            rush = max([np.linalg.norm(S.rvec(R @ Q.T)) / far for Q, _, far in close] or [0.])
            leap = max([abs(np.log(t[2] / q[2])) / far for _, q, far in close if q[2] > 0] or [0.])
            note = -100 * float(np.clip(rush / .45 - 1, 0, 1)) - 100 * float(np.clip(leap / .08 - 1, 0, 1)) + min(sum(hits), 120) + min(run.sum(), 60) - 100 * out - 20 * min(over, 1) - 2 * rim
            if np.isfinite(note) and (best is None or note > best["nota"]):
                best = dict(nota=note, R=R, t=t, soma=sum(hits), maior=max(hits), fluxo=int(run.sum()), parte=float(run.mean()),
                            contorno=rim, fora=out, sobra=over)
        return best, found, src

    def settle(self, g, starts, sets):
        """Encaixa todas as partidas do quadro g ao mesmo tempo; cada uma escolhe os pontos em que acredita."""
        if not starts:
            return []
        R, t = (np.stack(v) for v in zip(*starts))
        live = list(range(len(R)))
        for cut in (8., 4.):
            packs = {i: [v for v in sets if (self.miss(v, R[i], t[i]) < cut).sum() >= 5] for i in live}
            live = [i for i in live if packs[i]]
            if not live:
                break
            packs = [tuple(np.concatenate(v) for v in zip(*packs[i])) for i in live]
            at = np.full(len(live), g)
            for _ in range(5):
                H, b = system(self.E, at, R[live], t[live], silhouette(self.E.lens, R[live], t[live], self.a), 6.)
                H, b = H * RIMS, b * RIMS
                for j, (i, p) in enumerate(zip(live, packs)):
                    h, c = dots(self.E.lens, *p, R[i], t[i], cut / 2)
                    H[j], b[j] = H[j] + h, b[j] + c
                R[live], t[live] = step(H, b, R[live], t[live])
        return list(zip(R, t))

    def add(self, g, b, found, src):
        self.R[g], self.t[g], self.ok[g], self.hits[g] = b["R"], b["t"], True, b["soma"]
        # grow insere g uma única vez. Só as novas ligações podem pedir ajuste.
        incoming = set()
        for many, k, R, t in found:
            Q = b["R"].T @ R                    # quanto o giro medido difere do guardado
            if many >= 10 and Q[1, 1] > .9:
                incoming.add(k)
                self.edges[k, g] = float(np.arctan2(Q[0, 2] - Q[2, 0], Q[0, 0] + Q[2, 2])), min(many, 60.)
        for k in self.near(g, 1):
            self.edges.setdefault((k, g), (0., 15.))
        known = any((self.miss(src[k], b["R"], b["t"]) < 2.5).sum() > 60 for k in self.keys if k in src)
        if not known and all(abs(k - g) > 2 for k in self.keys):
            self.keys.append(g)
        if any(abs(h) > .1 and w >= 15 for h, w in (self.edges[k,g] for k in incoming)):
            self.even()

    def even(self):
        """Fecha as voltas: reparte entre os quadros o erro de giro acumulado."""
        if not self.edges:
            return
        n = len(self.ok)
        pair = np.array(list(self.edges))
        h, w = np.array(list(self.edges.values())).T
        k, g = pair.T
        y = np.zeros(n)
        for c in np.radians([60, 40, 25, 15, 10, 6, 4, 4, 4]):
            u = w / (1 + ((y[g] - y[k] - h) / c)**2)**2
            A, b = np.eye(n) * 1e-6, np.zeros(n)
            for i, j, v in ((g, g, u), (k, k, u), (g, k, -u), (k, g, -u)):
                np.add.at(A, (i, j), v)
            np.add.at(b, g, u * h)
            np.add.at(b, k, -u * h)
            A[self.keys[0], self.keys[0]] += 1e3
            y = np.linalg.solve(A, b)
        self.R[self.ok] = self.R[self.ok] @ yaw(y[self.ok])
        self.edges = {(i, j): (v - (y[j] - y[i]), w) for (i, j), (v, w) in self.edges.items()}

    def twist(self, k, g):
        """Giro que falta em g para seguir k pelo movimento direto entre os dois. None sem prova."""
        near = self.carry(k, g)
        small = lambda R: np.linalg.norm(S.rvec(R @ near[0].T)) < .3 * abs(g - k) + .15
        p, got = self.lifted(k, g), None
        hit = self.pnp(*p) if p else None
        if hit and hit[0] >= 12 and small(hit[1]):
            got = hit[1]
        if got is None:
            R, t = near
            for _ in range(3):
                p = slide(self.look, k, g, self.R[k], self.t[k], R, t, self.a)
                if len(p[0]) < 25:
                    return None
                R, t = ride(self.E, g, R, t, self.a, p)
            run = self.miss(p, R, t) < 2
            if run.sum() < 25 or run.mean() < .5 or not small(R):
                return None
            got = R
        Q = self.R[g].T @ got
        return float(np.arctan2(Q[0, 2] - Q[2, 0], Q[0, 0] + Q[2, 2])) if Q[1, 1] > .9 else None

    def mend(self):
        """Desfaz a troca entre lados parecidos (dois logotipos iguais, por exemplo).

        De um quadro para o seguinte a peça gira pouco: esse giro não se confunde. Ele forma os trechos;
        as parecenças distantes, que podem errar de lado, só votam no encaixe entre trechos inteiros.
        """
        y, part, count = np.zeros(len(self.ok)), np.full(len(self.ok), -1), 0
        last = None
        for g in np.flatnonzero(self.ok):
            h = None
            if last is not None and g - last <= 4 and self.shot[g] == self.shot[last]:
                h = self.twist(last, g)
            if h is None:
                part[g], count = count, count + 1
            else:
                part[g], y[g] = part[last], y[last] + (h if abs(h) > .35 else 0.)
            last = g
        size = np.bincount(part[self.ok])
        done, wait = part == size.argmax(), set(range(count)) - {int(size.argmax())}
        wrap = lambda v: (v + np.pi) % (2 * np.pi) - np.pi
        while wait:
            votes = {b: [] for b in wait}
            for (k, g), (h, w) in self.edges.items():
                if abs(k - g) > 1 and done[k] != done[g] and min(part[k], part[g]) >= 0:
                    b = part[g] if done[k] else part[k]
                    votes[b].append((wrap((h - y[g] + y[k]) * (1 if done[k] else -1)), w))
            b = max(wait, key=lambda b: sum(w for _, w in votes[b]))
            wait.discard(b)
            if sum(w for _, w in votes[b]) >= 30:
                v, w = np.array(votes[b]).T
                vote = [(w * (np.abs(wrap(v - q)) < .2)).sum() for q in v]
                best = v[int(np.argmax(vote))]
                y[part == b] += best if abs(best) > .35 else 0.
            done |= part == b
        moved = np.abs(wrap(y)) > .35
        self.R[self.ok] = self.R[self.ok] @ yaw(y[self.ok])
        self.edges = {(i, j): (float(wrap(h - (y[j] - y[i]))), w) for (i, j), (h, w) in self.edges.items()}
        self.edges = {e: v for e, v in self.edges.items() if abs(v[0]) < .35}     # o resto é o lado parecido
        self.even()
        return int((moved & self.ok).sum())

    def grow(self, f0, tell=None):
        """Do quadro inicial para os lados; o que não se resolve fica para depois, quando houver mais referências."""
        able = np.array([self.E.tem[f] and f in self.look.im for f in range(len(self.ok))])
        tried = {}
        total = max(1,int(able.sum()))
        solved = int(self.ok.sum())
        for turn, need in enumerate((30, 20, 14, 10)):
            fresh = True
            while fresh:
                fresh = False
                for g in sorted(np.flatnonzero(able & ~self.ok), key=lambda f: abs(f - f0)):
                    close = self.near(g, 3)
                    if not close and (turn == 0 or g % 3):
                        continue
                    state = tuple(sorted(close)), len(self.keys) // 6
                    if g not in tried or tried[g][0] != state:
                        tried[g] = state, self.place(g)
                    b, found, src = tried[g][1]
                    # Contorno ruim e muito modelo sobrando para fora do recorte: peça grande e perto demais.
                    big = b and b["sobra"] > .6
                    if not b or b["fora"] > .12 or b["contorno"] > (12 if big else 32 if b["maior"] >= 20 else 20) or b["sobra"] > (1.5 if b["maior"] >= 15 else .6):
                        continue
                    if b["maior"] >= need or (close and b["fluxo"] >= need and b["parte"] > .35):
                        self.add(g, b, found, src)
                        solved += 1
                        tried.pop(g)
                        fresh = True
                        if tell:
                            tell(solved / total)
                if self.talk:
                    self.talk(f"passada {turn}: {self.ok.sum()} de {able.sum()}, {len(self.keys)} referências")
        self.even()


ENOUGH = 15     # nota mínima do quadro inicial


def first(E, look, marks, hands):
    """Quadros bons para começar: peça inteira, longe das mãos e cheia de detalhes."""
    free = [f for f in marks.uv if E.whole[f] > .985 and not (f in hands and hands[f].any())]
    free = free or [f for f in marks.uv if E.whole[f] > .985]
    return sorted(free, key=lambda f: -len(marks.uv[f]))


def shared_axis(candidates, Rc, tc, cuts):
    """Break a silhouette tie only when three views agree in world space.

    The cylinder can lean towards or away from the lens. A locally sharp print
    may score well in both poses. Compare the unsigned axis, leaving the twist
    of the label entirely to image correspondences.
    """
    from itertools import product
    top = max(candidates, key=lambda item: item[0], default=None)
    if top is None or top[0] < ENOUGH:
        return top
    shots = np.searchsorted(cuts, np.arange(len(Rc)), side="right")
    choices = {}
    for item in candidates:
        score, f, R, t = item
        if score >= .82 * top[0] and shots[f] == shots[top[1]]:
            choices.setdefault(f, []).append(item)
    if len(choices) != 3:
        return top
    frames = np.array(list(choices))
    inv = Rc[frames].transpose(0, 2, 1)
    origin = -(inv @ tc[frames, :, None])[..., 0]
    offset = origin - origin.mean(0)
    alternatives = []
    for group in product(*choices.values()):
        axis = (inv @ np.array([item[2][:, 1] for item in group])[..., None])[..., 0]
        if np.min(abs(axis @ axis.T)) < np.cos(np.deg2rad(12)):
            continue
        ray = (inv @ np.array([item[3] for item in group])[..., None])[..., 0]
        # Translation in can heights. A static object fits one positive scale.
        change = ray - ray.mean(0)
        norm = float((change * change).sum())
        if norm < .04:
            continue
        size = -float((change * offset).sum()) / norm
        if size <= 1e-8 or np.max(np.linalg.norm(offset / size + change, axis=1)) > .15:
            continue
        alternatives.append((sum(item[0] for item in group), group))
    if not alternatives:
        return top
    group = max(alternatives, key=lambda pair: pair[0])[1]
    return max(group, key=lambda item: item[0])


def outset(E, look, marks, a, hands, Rc, tc, z, cuts):
    """Escolhe o quadro inicial e a leitura do contorno (para perto ou para longe) que os outros confirmam."""
    ranked = first(E, look, marks, hands)
    candidates = begin_from(ranked, E, look, marks, a, Rc, tc, z, cuts)
    if max((c[0] for c in candidates), default=0) < ENOUGH:
        # Clipe curto com a mão sempre por perto: os poucos quadros livres não bastam. A mão já está fora do
        # contorno e da estampa, então os quadros com ela também servem; a mesma nota decide se valem.
        rest = [f for f in marks.uv if E.whole[f] > .985 and f not in ranked]
        candidates += begin_from(sorted(rest, key=lambda f: -len(marks.uv[f])), E, look, marks, a, Rc, tc, z, cuts)
    return shared_axis(candidates, Rc, tc, cuts)


def begin_from(ranked, E, look, marks, a, Rc, tc, z, cuts):
    """Até três quadros iniciais, afastados entre si, cada um com a nota que os outros quadros lhe dão."""
    candidates, seeds = [], []
    for f in ranked:
        if all(abs(f-g) >= 12 for g in seeds):
            seeds.append(f)
        if len(seeds) == 3:
            break
    for f in (seeds + [g for g in ranked if g not in seeds])[:3]:
        seen = []
        for _, R, t in begin(E, f, a):
            if any(abs(R[:, 1] @ q[:, 1]) > .985 for q in seen):
                continue
            seen.append(R)
            m = Map(E, look, marks, a, Rc, tc / max(z[f] / t[2], 1e-6), cuts)
            m.start(f, R, t)
            others = sorted((g for g in marks.uv if 4 <= abs(g - f) <= 90 and m.shot[f] == m.shot[g]), key=lambda g: -marks.match(f, g).shape[1])[:10]
            got = [m.place(g)[0] for g in others]
            note = sum(b["nota"] for b in got if b) / max(len(others), 1)
            candidates.append((note, f, R, t))
            if len(seen) == 3:
                break
    return candidates


def finish(m, a, tc, cuts, rounds=9):
    """Todos os quadros juntos no mundo: detalhes, contorno, estampa e continuidade."""
    from areas_target import between
    E, look, lens, n = m.E, m.look, m.E.lens, len(m.ok)
    label = Label(a)
    for f in np.flatnonzero(m.ok & (m.hits > 60)):
        label.add(look, f, m.R[f], m.t[f], cap=20.)
    same, many = np.zeros(n), np.zeros(n, int)
    W, p = between(*to_world(m.R, m.t, m.Rc, tc), m.ok, cuts)
    R, t = to_camera(W, p, m.Rc, tc)
    loose = np.r_[[1 / np.radians(10)**2] * 3, [1 / .1**2] * 3]
    for f in np.flatnonzero(E.tem & ~m.ok):         # borrados: a estampa inteira ainda diz o giro
        if f in look.im:
            R1, t1, c, k = fit(E, look, label, f, R[f], t[f], a, still=(R[f], t[f], loose))
            if c > .5 and k > 800 and np.linalg.norm(S.rvec(R1 @ R[f].T)) < .6:
                R[f], t[f], m.ok[f] = R1, t1, True
    m.R, m.t = R.copy(), t.copy()
    W, p = between(*to_world(R, t, m.Rc, tc), m.ok, cuts)
    use = np.flatnonzero(E.tem & [f in look.im for f in range(n)])
    ease = S.agility(W, t, m.ok, lens.f)
    sig = np.r_[[np.radians(.5)] * 3, [.003] * 3]
    M = np.zeros((n, 6, 6))
    M[:, :3, :3] = M[:, 3:, 3:] = m.Rc
    err, count = np.full(n, np.nan), np.zeros(n, int)
    for it in range(rounds):
        R, t = to_camera(W, p, m.Rc, tc)
        m.R, m.t = R, t
        if it % 3 == 0:
            packs = {}
            for f in use:
                v = [q for q in m.sources(f).values() if (m.miss(q, R[f], t[f]) < 6).sum() >= 5]
                if v:
                    packs[f] = tuple(np.concatenate(q) for q in zip(*v))
        cut = 6. if it < 3 else 3.
        H, g = system(E, np.arange(n), R, t, silhouette(lens, R, t, a), cut)
        H, g = H * RIMS, g * RIMS
        H[~E.tem], g[~E.tem] = 0, 0
        for f in use:
            if f in packs:
                h, b = dots(lens, *packs[f], R[f], t[f], cut / 2)
                H[f], g[f] = H[f] + FLOW * h, g[f] + FLOW * b
            h, b, same[f], many[f] = label.pull(look, f, R[f], t[f], 1, 3)
            H[f], g[f] = H[f] + 3 * INK * h, g[f] + 3 * INK * b
        H, g = M.transpose(0, 2, 1) @ H @ M, np.einsum("tji,tj->ti", M, g)
        turn = np.r_[np.zeros((1, 3)), np.cumsum(np.stack([S.rvec(b @ a_.T) for a_, b in zip(W, W[1:])]), 0)]
        d = S.solve_time(H, g, np.c_[turn, p], sig, cuts, ease)
        d *= np.minimum(1, .2 / np.maximum(np.abs(d), 1e-9)).min(1, keepdims=True)
        W, p = S.rodrigues(d[:, :3]) @ W, p + d[:, 3:]
    R, t = to_camera(W, p, m.Rc, tc)
    for f in use:
        if f in packs:
            e = m.miss(packs[f], R[f], t[f])
            e = e[e < 8]
            count[f], err[f] = (e < 3).sum(), np.median(e) if len(e) else np.nan
    B = silhouette(lens, R, t, a)
    _, _, _, e1, ok, _, _ = system(E, np.arange(n), R, t, B, 3., True)
    sight = ok & (np.abs(e1) < 6)
    rim = np.array([np.median(np.abs(e1[f, sight[f]])) if sight[f].sum() >= 8 else np.nan for f in range(n)])
    err = np.where(np.isfinite(err) & (count >= 8), err, rim)
    turned = (count >= 12) | ((same > .5) & (many * 3 > 800))
    return R, t, W, p, err, rim, turned, count, same


def height(z, units, ok, guess):
    """Altura da peça pela distância lida em todos os quadros resolvidos: um quadro só pode estar errado."""
    use = ok & np.isfinite(z) & (z > 0) & (units > 0)
    return float(np.median(z[use] / units[use])) if use.any() else guess


def solve_round(row, lens, z, camera=None, cuts=(), log=None, tell=None):
    """Pose da peça redonda em todos os quadros. None quando a estampa não deixa reconhecer a peça."""
    a, _ = SHAPES[row["nome"]]
    m, zoom, hands = row["m"], row.get("zoom"), row.get("maos") or {}
    n = len(m)
    zoom = np.ones(n) if zoom is None else np.asarray(zoom, float)
    E = Edges(m, row["escala"], zoom, lens)
    E.drop_hands(hands, cuts=cuts)
    look = Look(row.get("recortes") or {}, m, lens, row["escala"], zoom)
    fine = row.get("fino")
    marks = Marks(look, fine and Look(fine["recortes"], fine["m"], lens, fine["escala"], zoom))
    if len(marks.uv) < 5:
        return None
    walk = camera is not None and "t" in camera
    Rc = np.asarray(camera["R"], float) if camera is not None else np.repeat(np.eye(3)[None], n, 0)
    tc = np.asarray(camera["t"], float) if walk else np.zeros((n, 3))
    base = first(E, look, marks, hands)
    if not base:
        return None
    best = outset(E, look, marks, a, hands, Rc, tc, z, cuts)
    if best is None or best[0] < ENOUGH:
        return None
    _, f0, R, t = best
    guess = float(z[f0] / t[2])
    s = Map(E, look, marks, a, Rc, tc / guess, cuts, log)
    s.start(f0, R, t)
    s.grow(f0, tell)
    for _ in range(3):
        moved = s.mend()
        if log:
            log(f"giro corrigido em {moved} quadros")
        if not moved:
            break
        s.grow(f0, tell)
    if s.ok.sum() < .3 * E.tem.sum():
        return None
    guess = height(z, s.t[:, 2], s.ok & E.tem, guess)
    size = world_scale(s.R, s.t, s.ok, Rc, tc, guess, cuts=cuts) if walk else guess
    R, t, W, p, err, rim, turned, count, same = finish(s, a, tc / size, cuts)
    good = E.tem & np.isfinite(rim) & (rim < 4) & turned
    R = bridge_spin(R, good, cuts)
    W, p = to_world(R, t, Rc, tc / size)
    q = np.arange(24) / 24 * 2 * np.pi
    ring = lambda y, r: np.c_[r * np.cos(q), np.full(24, y), r * np.sin(q)]
    shape = np.r_[ring(-.5, LID * a / 2), ring(-.5 + NECK, a / 2), ring(.5 - NECK, a / 2), ring(.5, LID * a / 2)]
    return dict(R=R, t=t * size, pontos=shape * size, erro_px=err, contorno_px=rim, bons=good, achados=count, estampa=same,
                altura=size, chute=guess, mundo=(W, p), mapa=s)


def bridge_spin(R, good, cuts=()):
    """Religa a fase da estampa quando a referência muda após uma perda curta."""
    fixed = R.copy()
    for lo, hi in zip([0, *cuts], [*cuts, len(R)]):
        for i in range(lo + 4, hi):
            if not good[i] or good[i-1] or not any(good[i-4:i-1]):
                continue
            delta = fixed[i-1].T @ fixed[i]
            if delta[1,1] < .94 or np.trace(delta) > 0:
                continue
            def yaw(d):
                return np.arctan2(d[0,2]-d[2,0], d[0,0]+d[2,2])
            speed = np.median([yaw(fixed[k-1].T @ fixed[k]) for k in range(i-3,i)])
            if abs(speed) > .45:
                continue
            angle = speed - yaw(delta)
            c, s = np.cos(angle), np.sin(angle)
            fixed[i:hi] = fixed[i:hi] @ np.array([[c,0,s],[0,1,0],[-s,0,c]])
            good[i] = False
    return fixed

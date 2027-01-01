"""Lata apoiada, levada pela mão e devolvida: uma só trajetória para o plano inteiro.

Parada, ela fica de pé sobre o apoio e não se mexe no mundo. Na mão, a estampa, as trilhas curtas
e o contorno decidem a pose quadro a quadro, com as duas pontas presas ao repouso. O tamanho é um só.
O trecho só é trocado quando o volume novo acompanha melhor os recortes.
"""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from areas_rest import SIDES, _area, _draw, _match, _previous, _sample, _Views

HANDS = ("hand", "left hand", "right hand")
LONGEST = 900
STEP = np.r_[np.full(3, 1e-4), np.full(3, 2e-3)]
_matcher = cv2.BFMatcher(cv2.NORM_L2)


def _turn(angle):
    return Rotation.from_euler("y", angle).as_matrix()


def _roll(a, b):
    """Giro em torno do próprio eixo que leva a pose a para a pose b."""
    d = a.T @ b
    return float(np.arctan2(d[0, 2] - d[2, 0], d[0, 0] + d[2, 2]))


def _angle(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))


class Can:
    """Recortes, câmera e forma de uma lata. O eixo y do corpo aponta para o apoio."""

    def __init__(self, views, key, world, down):
        self.C, self.R, self.f, self.c = (np.asarray(world[k], float) for k in
                                          ("origem_camera", "rotacao_camera", "focal_px", "centro_px"))
        self.down = down
        self.size = tuple(views.size)
        bits = views.bits[key][0]
        masks = {int(i): views.mask(key, i) for i in np.flatnonzero(bits.any(1)) if i < len(self.C)}
        self.masks = {i: m for i, m in masks.items() if _area(m) > 150}
        if not self.masks:
            raise ValueError("sem recortes")
        self.shape = next(iter(self.masks.values())).shape
        self.scale = self.shape[1] / self.size[0]
        self.covers = {i: views.front(key, i, self.shape) for i in self.masks}
        side = np.cross(down, np.eye(3)[np.argmin(abs(down))])
        side /= np.linalg.norm(side)
        self.frame = np.stack([side, down, np.cross(side, down)], 1)

    def shaped(self, radius, height):
        self.radius, self.height, self.half = radius, height, height / 2
        a = np.arange(32) * np.pi / 16
        self.rings = np.concatenate([np.c_[radius * np.cos(a), np.full(32, y), radius * np.sin(a)]
                                     for y in (-self.half, self.half)])

    def standing(self, base, roll=0.):
        return self.frame @ _turn(roll), base - self.down * self.half

    def project(self, i, points):
        q = (points - self.C[i]) @ self.R[i]
        return q[..., :2] / q[..., 2:] * self.f[i] + self.c

    def fit(self, i, pose):
        return self.overlap(self.rings @ pose[0].T + pose[1], i)

    def overlap(self, points, i):
        if i not in self.masks:
            return np.nan
        return _match(_draw(points, [slice(None)], (self.C[i], self.R[i], self.f[i], self.c), self.scale, self.shape),
                      self.masks[i], self.covers[i])

    def rest(self, ids, start, size=None):
        """Base, raio e altura de uma lata de pé que explica todos os recortes pedidos."""
        from scipy.optimize import minimize

        a = np.arange(SIDES) * 2 * np.pi / SIDES
        circle = np.cos(a)[:, None] * self.frame[:, 0] + np.sin(a)[:, None] * self.frame[:, 2]
        full = (lambda q: np.r_[q, size]) if size is not None else (lambda q: q)

        def loss(q):
            q = full(q)
            ring, top = q[:3] + np.exp(q[3]) * circle, np.exp(q[4]) * self.down
            return 1 - np.mean([self.overlap(np.r_[ring, ring - top], i) for i in ids])

        n = 5 if size is None else 3
        x = np.asarray(start, float)[:n]
        for _ in range(2):
            x = minimize(loss, x, method="Powell", options=dict(maxfev=600, xtol=.002, ftol=1e-4),
                         bounds=[(v - r, v + r) for v, r in zip(x, [.08, .08, .08, .5, .5])]).x
        return full(x)

    def cast(self, i, uv, pose):
        """Raio de cada pixel até a superfície: ponto no corpo, parte tocada (lado, tampa, fundo) e se tocou."""
        turn, move = pose
        o = (self.C[i] - move) @ turn
        d = np.c_[(uv - self.c) / self.f[i], np.ones(len(uv))] @ self.R[i].T @ turn
        a, b = d[:, 0]**2 + d[:, 2]**2, o[0] * d[:, 0] + o[2] * d[:, 2]
        disc = b * b - a * (o[0]**2 + o[2]**2 - self.radius**2)
        with np.errstate(divide="ignore", invalid="ignore"):
            p = o + ((-b - np.sqrt(np.maximum(disc, 0))) / a)[:, None] * d
            kind = np.zeros(len(uv), int)
            miss = ~(disc > 0) | ~(abs(p[:, 1]) <= self.half)
            for k, y in ((1, -self.half), (2, self.half)):
                if abs(o[1]) <= self.half or np.sign(o[1]) != np.sign(y):
                    continue
                q = o + ((y - o[1]) / d[:, 1])[:, None] * d
                hit = miss & (q[:, 0]**2 + q[:, 2]**2 <= self.radius**2)
                p[hit], kind[hit] = q[hit], k
                miss = miss & ~hit
        return p, kind, ~miss

    def rim(self, i):
        """Contorno visível, sem borda da imagem nem trechos cobertos, e distância ao que é da lata."""
        mask = self.masks.get(i)
        if mask is None:
            return None
        cover = self.covers[i]
        wide = cv2.dilate(cover, np.ones((5, 5), np.uint8))
        p = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0]
        h, w = self.shape
        p = p[(p[:, 0] > 2) & (p[:, 1] > 2) & (p[:, 0] < w - 3) & (p[:, 1] < h - 3) & (wide[p[:, 1], p[:, 0]] == 0)]
        away = cv2.distanceTransform(((mask | cover) == 0).astype(np.uint8), cv2.DIST_L2, 5) / self.scale
        return (p[::max(1, len(p) // 60)] + .5) / self.scale - .5, away.astype(np.float32)

    def outline(self, i, pose, rim):
        """Contorno medido contra o desenhado, nos dois sentidos, em pixels."""
        pts, away = rim
        hull = cv2.convexHull(self.project(i, self.rings @ pose[0].T + pose[1]).astype(np.float32))[:, 0]
        edge = np.roll(hull, -1, 0) - hull
        length = np.linalg.norm(edge, axis=1)
        n = np.c_[edge[:, 1], -edge[:, 0]] / np.maximum(length, 1e-6)[:, None]
        n *= np.sign(((hull - hull.mean(0)) * n).sum(1))[:, None]
        out = ((pts[:, None] - hull[None]) * n[None]).sum(2).max(1) if len(pts) else np.zeros(0)
        walked = length.cumsum()
        s = np.linspace(0, walked[-1], 41)[:-1]
        j = np.minimum(np.searchsorted(walked, s, side="right"), len(hull) - 1)
        q = hull[j] + edge[j] * ((s - np.r_[0, walked][j]) / np.maximum(length[j], 1e-6))[:, None]
        q = ((q + .5) * self.scale - .5).astype(np.float32)
        over = cv2.remap(away, q[:, 0][None], q[:, 1][None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
        return np.r_[out / np.sqrt(max(1, len(out))), over / np.sqrt(len(over))]

    def refine(self, i, pose, rim, pts=None, uv=None, prior=None, weight=6., rounds=12):
        """Pose de um quadro por pontos conhecidos da superfície e pelo contorno."""
        def loss(p):
            rows = []
            if pts is not None and len(pts):
                q = (self.project(i, pts @ p[0].T + p[1]) - uv).ravel()
                rows.append(q * np.where(abs(q) <= 2, 1., np.sqrt(2 / np.maximum(abs(q), 1e-9))) / np.sqrt(len(pts)) * 2)
            if rim is not None:
                rows.append(self.outline(i, p, rim) * weight / 3)
            if prior is not None:
                rows += [(p[1] - prior[1]) / .02, Rotation.from_matrix(p[0] @ prior[0].T).as_rotvec() / .5]
            return np.concatenate(rows)

        lam, r = 1e-3, loss(pose)
        for _ in range(rounds):
            J = np.stack([(loss(_moved(pose, np.eye(6)[k] * STEP[k])) - r) / STEP[k] for k in range(6)], 1)
            H, g = J.T @ J, J.T @ r
            for _ in range(5):
                new = _moved(pose, -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-6), g))
                rn = loss(new)
                if rn @ rn < r @ r:
                    break
                lam *= 5
            else:
                break
            gain, pose, r, lam = (r @ r - rn @ rn) / (r @ r), new, rn, max(lam / 5, 1e-6)
            if gain < 1e-4:
                break
        return pose


def _moved(pose, x):
    return Rotation.from_rotvec(x[3:]).as_matrix() @ pose[0], pose[1] + x[:3]


def _read(video, first, wanted, size):
    cap, out, last = cv2.VideoCapture(str(video)), {}, max(wanted)
    try:
        for i in range(first + last + 1):
            if not cap.grab():
                break
            if i - first in wanted:
                ok, img = cap.retrieve()
                if not ok:
                    break
                out[i - first] = cv2.cvtColor(cv2.resize(img, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    finally:
        cap.release()
    return out


def _tracks(can, grays, ids):
    """Trilhas curtas dentro do recorte, conferidas de ida e volta."""
    w, h = can.size
    inner = {i: cv2.erode(cv2.resize(can.masks[i], can.size, interpolation=cv2.INTER_NEAREST), np.ones((7, 7), np.uint8))
             for i in ids if i in can.masks and i in grays}
    clahe = cv2.createCLAHE(3, (8, 8))
    clear = {i: clahe.apply(grays[i]) for i in inner}
    done, live, before = [], [], None
    for i in ids:
        if i not in inner:
            done += live
            live, before = [], None
            continue
        if live:
            p = np.float32([t[1][-1] for t in live])
            boxes = [np.array(cv2.boundingRect(inner[k]), float) for k in (before, i)]
            guess = np.float32(boxes[1][:2] + boxes[1][2:] / 2 - boxes[0][:2] - boxes[0][2:] / 2)
            opts = dict(winSize=(25, 25), maxLevel=4, criteria=(3, 30, .01), flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
            q, a, _ = cv2.calcOpticalFlowPyrLK(clear[before], clear[i], p[:, None], (p + guess)[:, None].copy(), **opts)
            r, b, _ = cv2.calcOpticalFlowPyrLK(clear[i], clear[before], q, p[:, None].copy(), **opts)
            q = q[:, 0]
            good = (a.ravel() > 0) & (b.ravel() > 0) & (np.linalg.norm(r[:, 0] - p, axis=1) < .8)
            z = np.clip(np.rint(np.nan_to_num(q)), 0, [w - 1, h - 1]).astype(int)
            good &= inner[i][z[:, 1], z[:, 0]] > 0
            kept = []
            for t, x, ok in zip(live, q, good):
                if ok and len(t[1]) < 30:
                    t[1].append(x)
                    kept.append(t)
                else:
                    done.append(t)
            live = kept
        free = inner[i].copy()
        for t in live:
            cv2.circle(free, tuple(int(v) for v in t[1][-1]), 6, 0, -1)
        new = cv2.goodFeaturesToTrack(clear[i], 120, .01, 6, mask=free, blockSize=5)
        if new is not None:
            live += [(i, [p]) for p in new[:, 0]]
        before = i
    return [(s, np.array(p)) for s, p in done + live if len(p) >= 3]


def _labels(can, grays):
    """Marcas da estampa, para reencontrar o giro da lata depois de um trecho difícil."""
    def read(ids):
        sift, out = cv2.SIFT_create(700, contrastThreshold=.015), {}
        for i in ids:
            if i not in can.masks:
                continue
            m = cv2.erode(cv2.resize(can.masks[i], can.size, interpolation=cv2.INTER_NEAREST), np.ones((5, 5), np.uint8))
            x, y, w, h = cv2.boundingRect(m)
            if min(w, h) < 20:
                continue
            z = float(np.clip(420 / max(w, h), 1, 3))
            crop = cv2.resize(grays[i][y:y + h, x:x + w], None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
            inside = cv2.resize(m[y:y + h, x:x + w], (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST)
            k, d = sift.detectAndCompute(crop, inside)
            if d is None or len(k) < 6:
                continue
            d = np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-6)).astype(np.float32)
            out[i] = (np.array([q.pt for q in k]) + .5) / z - .5 + [x, y], d
        return out

    ids = list(grays)
    with ThreadPoolExecutor(4) as pool:
        return {i: v for part in pool.map(lambda j: read(ids[j::4]), range(4)) for i, v in part.items()}


class _Map:
    """Onde cada marca da estampa fica na superfície da lata."""

    def __init__(self, can, labels):
        self.can, self.labels, self.views = can, labels, []

    def add(self, i, pose):
        if i in self.labels:
            uv, d = self.labels[i]
            x, _, ok = self.can.cast(i, uv, pose)
            if ok.sum() >= 4:
                self.views.append((x[ok], d[ok]))

    def match(self, i):
        if i not in self.labels or not self.views:
            return None
        older = self.views[:-3]
        uv, xyz = [], []
        for x, d in self.views[-3:] + older[::max(1, len(older) // 9)]:
            for m in _matcher.knnMatch(self.labels[i][1], d, k=2):
                if len(m) == 2 and m[0].distance < .8 * m[1].distance:
                    uv.append(self.labels[i][0][m[0].queryIdx])
                    xyz.append(x[m[0].trainIdx])
        return (np.array(uv), np.array(xyz)) if len(uv) >= 8 else None

    def locate(self, i, uv, xyz):
        can = self.can
        K = np.array([[can.f[i], 0, can.c[0]], [0, can.f[i], can.c[1]], [0, 0, 1]])
        try:
            ok, r, t, hit = cv2.solvePnPRansac(xyz, uv, K, None, iterationsCount=400, reprojectionError=4.,
                                               flags=cv2.SOLVEPNP_EPNP)
        except cv2.error:
            return None
        if not ok or hit is None or len(hit) < 8:
            return None
        return (can.R[i] @ cv2.Rodrigues(r)[0], can.R[i] @ t[:, 0] + can.C[i]), hit[:, 0]


def _walk(can, table, rims, labels, start, seq):
    """Segue a pose de uma ponta à outra. A estampa corrige o que o fluxo perdeu."""
    known, poses = {}, {seq[0]: start}
    for n, i in enumerate(seq):
        if n:
            last = poses[seq[n - 1]]
            pts = uv = None
            if i in table:
                ks, at = table[i]
                have = np.array([k in known for k in ks], bool)
                if have.any():
                    pts, uv = np.array([known[k] for k in ks[have]]), at[have]
            options = [can.refine(i, last, rims.get(i), pts, uv, prior=last)]
            found = labels.match(i)
            if found:
                placed = labels.locate(i, *found)
                if placed:
                    pose, hit = placed
                    options.append(can.refine(i, pose, rims.get(i), found[1][hit], found[0][hit], weight=3.))

            def value(p):
                v = can.fit(i, p) if i in can.masks else .5
                if found:
                    near = np.linalg.norm(can.project(i, found[1] @ p[0].T + p[1]) - found[0], axis=1) < 5
                    v += .4 * min(1, near.sum() / max(12, .35 * len(near)))
                return v - .02 * min(5, np.degrees(Rotation.from_matrix(p[0] @ last[0].T).magnitude()) / 15)

            poses[i] = max(options, key=value)
            if can.fit(i, poses[i]) > .88:
                labels.add(i, poses[i])
        if i in table:
            ks, at = table[i]
            x, _, ok = can.cast(i, at, poses[i])
            for k, p, good in zip(ks, x, ok):
                if good:
                    known.setdefault(k, p)
    return poses


def _skew(v):
    z = np.zeros(v.shape[:-1] + (3, 3))
    z[..., 0, 1], z[..., 0, 2], z[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    return z - np.swapaxes(z, -1, -2)


def _bundle(can, tracks, rims, poses, seq, fixed, rounds=30, pull=.004, twist=np.radians(2.5)):
    """Todas as poses do trecho juntas: trilhas presas à superfície, contornos e movimento contínuo."""
    n, at = len(seq), {i: k for k, i in enumerate(seq)}
    turn, move = np.array([poses[i][0] for i in seq]), np.array([poses[i][1] for i in seq])
    X, kind, rows = [], [], []
    for frames, path in tracks:
        frames = [i for i in frames]
        seen = []
        for i, q in zip(frames, path):
            if i in at:
                x, k, ok = can.cast(i, np.asarray(q, float)[None], (turn[at[i]], move[at[i]]))
                if ok[0]:
                    seen.append((x[0], k[0], at[i], q))
        if len(seen) < 2:
            continue
        parts = np.array([s[1] for s in seen])
        part = np.bincount(parts, minlength=3).argmax()
        m = np.median(np.array([s[0] for s in seen])[parts == part], 0)
        if part == 0:
            r = np.hypot(m[0], m[2])
            if r < 1e-4:
                continue
            m[[0, 2]] *= can.radius / r
        rows += [(len(X), s[2], s[3]) for s in seen]
        X.append(m)
        kind.append(part)
    if len(X) < 20:
        return None
    X, side = np.array(X), np.array(kind) == 0
    il, ip, uv = (np.array(v) for v in zip(*rows))
    fr = np.array(seq)[ip]
    nl, cam, eye, ff = len(X), can.R[fr], can.C[fr], can.f[fr]
    free = np.ones((n, 6), bool)
    free[[at[i] for i in fixed]] = False

    def flow(turn, move, X, jac=False):
        rx = np.einsum("nij,nj->ni", turn[ip], X[il])
        q = np.einsum("nji,nj->ni", cam, rx + move[ip] - eye)
        z = np.maximum(q[:, 2], 1e-6)
        r = q[:, :2] / z[:, None] * ff[:, None] + can.c - uv
        if not jac:
            return r
        Jq = np.zeros((len(q), 2, 3))
        Jq[:, 0, 0] = Jq[:, 1, 1] = ff / z
        Jq[:, :, 2] = -q[:, :2] * (ff / z**2)[:, None]
        JP = Jq @ cam.transpose(0, 2, 1)
        D = np.zeros((nl, 3, 2))
        D[side, 0, 0], D[side, 2, 0], D[side, 1, 1] = -X[side, 2] / can.radius, X[side, 0] / can.radius, 1
        D[~side, 0, 0] = D[~side, 2, 1] = 1
        return r, np.concatenate([JP, -JP @ _skew(rx)], 2), JP @ turn[ip] @ D[il]

    def smooth(turn, move):
        w = Rotation.from_matrix(turn[1:] @ turn[:-1].transpose(0, 2, 1)).as_rotvec()
        return (move[2:] - 2 * move[1:-1] + move[:-2]) / pull, (w[1:] - w[:-1]) / twist

    def cost(turn, move, X):
        r = np.linalg.norm(flow(turn, move, X), axis=1)
        total = np.where(r < 1.5, r * r, 3 * r - 2.25).sum() * .05
        total += sum(((can.outline(i, (turn[k], move[k]), rims[i]) * 4)**2).sum() for k, i in enumerate(seq) if rims.get(i))
        return total + sum((q**2).sum() for q in smooth(turn, move)), r

    lam, (now, _) = 1e-3, cost(turn, move, X)
    fr6, three = np.flatnonzero(free.ravel()), np.arange(3)
    for _ in range(rounds):
        r, Jp, Jl = flow(turn, move, X, True)
        w = np.minimum(1, 1.5 / np.maximum(np.linalg.norm(r, axis=1), 1e-9)) * .05
        H, g = np.zeros((n, n, 6, 6)), np.zeros((n, 6))
        np.add.at(H, (ip, ip), np.einsum("n,nki,nkj->nij", w, Jp, Jp))
        np.add.at(g, ip, np.einsum("n,nki,nk->ni", w, Jp, r))
        Hl, gl = np.zeros((nl, 2, 2)), np.zeros((nl, 2))
        np.add.at(Hl, il, np.einsum("n,nki,nkj->nij", w, Jl, Jl))
        np.add.at(gl, il, np.einsum("n,nki,nk->ni", w, Jl, r))
        cross = np.einsum("n,nki,nkj->nij", w, Jp, Jl)
        for k, i in enumerate(seq):
            if not rims.get(i) or not free[k].any():
                continue
            pose = turn[k], move[k]
            r0 = can.outline(i, pose, rims[i]) * 4
            J = np.stack([(can.outline(i, _moved(pose, np.eye(6)[m] * STEP[m]), rims[i]) * 4 - r0) / STEP[m]
                          for m in range(6)], 1)
            H[k, k] += J.T @ J
            g[k] += J.T @ r0
        a, b = smooth(turn, move)
        for k in range(n - 2):
            for off, rs, s in ((0, a[k], pull), (3, b[k], twist)):
                co = 1 / s, -2 / s, 1 / s
                for u in range(3):
                    g[k + u, off:off + 3] += co[u] * rs
                    for v in range(3):
                        H[k + u, k + v][three + off, three + off] += co[u] * co[v]
        Hd = sp.csr_matrix(H.transpose(0, 2, 1, 3).reshape(6 * n, 6 * n))
        ri = (ip[:, None, None] * 6 + np.arange(6)[None, :, None]).repeat(2, 2)
        ci = (il[:, None, None] * 2 + np.arange(2)[None, None]).repeat(6, 1)
        W = sp.coo_matrix((cross.ravel(), (ri.ravel(), ci.ravel())), shape=(6 * n, 2 * nl)).tocsr()
        for _ in range(6):
            inv = sp.bsr_matrix((np.linalg.inv(Hl + np.eye(2) * 1e-9 + lam * Hl * np.eye(2)), np.arange(nl), np.arange(nl + 1)),
                                shape=(2 * nl, 2 * nl)).tocsr()
            S = (Hd + sp.diags(Hd.diagonal() * lam + 1e-6) - W @ inv @ W.T).tocsr()
            x = np.zeros(6 * n)
            x[fr6] = spsolve(S[fr6][:, fr6].tocsc(), -(g.ravel() - W @ (inv @ gl.ravel()))[fr6])
            y = -(inv @ (gl.ravel() + W.T @ x)).reshape(-1, 2)
            x = x.reshape(n, 6)
            tn, mn, Xn = Rotation.from_rotvec(x[:, 3:]).as_matrix() @ turn, move + x[:, :3], X.copy()
            th = np.arctan2(X[side, 2], X[side, 0]) + y[side, 0] / can.radius
            Xn[side] = np.c_[can.radius * np.cos(th), np.clip(X[side, 1] + y[side, 1], -can.half, can.half), can.radius * np.sin(th)]
            Xn[~side, 0] += y[~side, 0]
            Xn[~side, 2] += y[~side, 1]
            new, rr = cost(tn, mn, Xn)
            if new < now:
                break
            lam *= 6
        else:
            break
        gain, turn, move, X, now, lam = (now - new) / now, tn, mn, Xn, new, max(lam / 6, 1e-7)
        if gain < 1e-4:
            break
    r = np.linalg.norm(flow(turn, move, X), axis=1)
    return {i: (turn[k], move[k]) for k, i in enumerate(seq)}, r


def _leaves(can, tracks, pose, ids):
    """Último quadro, na ordem dada, em que a estampa ainda está onde a lata parada a mostraria."""
    where = {}
    for s, path in tracks:
        for k, q in enumerate(path):
            where.setdefault(s + k, {})[id(path)] = q
    gap, moved = 3 if ids[-1] > ids[0] else -3, []
    for i in ids:
        both = set(where.get(i, ())) & set(where.get(i + gap, ()))
        off = np.nan
        if len(both) >= 8:
            both = list(both)
            x, _, ok = can.cast(i, np.array([where[i][k] for k in both], float), pose)
            if ok.sum() >= 8:
                q = np.array([where[i + gap][k] for k in both], float)[ok]
                off = np.median(np.linalg.norm(can.project(i + gap, x[ok] @ pose[0].T + pose[1]) - q, axis=1))
        moved.append(off)
    # Um tremor da câmera passa e a lata volta ao lugar; quem saiu não volta.
    still = np.nan_to_num(np.array(moved), nan=99) <= 1.6
    last = None
    for k in range(3, len(ids)):
        if last is not None and k - last > 20:
            break
        if still[k - 3:k + 1].all() and np.nanmedian([can.fit(i, pose) for i in ids[k - 3:k + 1]]) > .65:
            last = k
    if last is None or not (np.nan_to_num(np.array(moved[last + 1:])) > 4).any():
        return None
    return ids[last] + gap


def _solve(can, key, data, video, first, contact):
    """Poses no mundo para todos os quadros, com os trechos parados realmente parados."""
    ids = np.array(sorted(can.masks))
    before, after = ids[ids < contact[0] - 2], ids[ids > contact[1] + 2]
    n = len(can.C)
    a = data["areas"][key]
    v = np.asarray(a["geometria"]["vertices"], float)
    height, radius = np.ptp(v[:, 1]), np.ptp(v[:, 0]) / 2
    rests = []
    for group in (before, after):
        if len(group) < 16:
            rests.append(None)
            continue
        ends = [_previous(a, int(i), (can.C, can.R, can.f, can.c), data["focal_px"]).mean(0) for i in _sample(group, 9)]
        start = np.r_[np.median(ends, 0) + can.down * height / 2, np.log([radius, height])]
        rests.append((group, start))
    main = max((r for r in rests if r), key=lambda r: len(r[0]), default=None)
    if main is None:
        return None
    # O tamanho vem do repouso mais visto; o outro repouso só escolhe a posição.
    x = can.rest(_sample(main[0][::2], 20), main[1])
    size = x[3:]
    can.shaped(*np.exp(size))
    base = [None if r is None else x[:3] if r is main else can.rest(_sample(r[0][::2], 16), np.r_[r[1][:3], size], size)[:3]
            for r in rests]
    for r, b in zip(rests, base):
        if r is not None:
            ok = [can.fit(int(i), can.standing(b)) for i in _sample(r[0][1::2], 24)]
            if np.median(ok) < .78:
                return None  # Deitada ou inclinada no apoio: outra leitura decide.
    lo = max(0, (int(before[-1]) if len(before) else contact[0]) - 12)
    hi = min(n - 1, (int(after[0]) if len(after) else contact[1]) + 12)
    if hi - lo > LONGEST:
        return None
    views = {int(i) for g in (before, after) for i in _sample(g, 16)} if len(before) + len(after) else set()
    grays = _read(video, first, set(range(lo, hi + 1)) | views, can.size)
    if len(grays) < (hi - lo + 1):
        return None
    tracks = _tracks(can, grays, range(lo, hi + 1))
    s = _leaves(can, tracks, can.standing(base[0]), list(range(lo, hi - 3))) if base[0] is not None else None
    e = _leaves(can, tracks, can.standing(base[1]), list(range(hi, lo + 3, -1))) if base[1] is not None else None
    if base[0] is not None and s is None:
        return None  # A mão passou perto, a lata não saiu do lugar.
    s, e = lo if s is None else s, hi if e is None else e
    if e - s < 6:
        return None
    seq = list(range(s, e + 1))
    rims = {i: can.rim(i) for i in seq if i in can.masks}
    table = {}
    for k, (at, path) in enumerate(tracks):
        for j, q in enumerate(path):
            table.setdefault(at + j, []).append((k, q))
    table = {i: (np.array([x[0] for x in v]), np.array([x[1] for x in v], float)) for i, v in table.items()}
    labels = _labels(can, grays)

    def side(k):
        known, pose = _Map(can, labels), can.standing(base[k])
        for i in _sample(rests[k][0], 16):
            known.add(int(i), pose)
        return _walk(can, table, rims, known, pose, seq[::-1] if k else seq)

    ways = [side(k) if base[k] is not None else None for k in (0, 1)]
    poses = dict(ways[1] or ways[0])
    if all(ways):
        fits = {i: (can.fit(i, ways[0][i]), can.fit(i, ways[1][i])) for i in seq if i in can.masks}
        bad = {i for i, (p, q) in fits.items() if q < p - .05}
        for i in bad:
            near = [j for j in seq if j not in bad and abs(j - i) < 25]
            if near:
                spin = [_roll(ways[0][j][0], ways[1][j][0]) for j in near]
                spin = float(np.angle(np.exp(1j * np.array(spin)).mean()))
                poses[i] = ways[0][i][0] @ _turn(spin), ways[0][i][1]
        at_rest = can.standing(base[0])
        near = [i for i in seq[1:9]]
        spin = float(np.angle(np.exp(1j * np.array([_roll(ways[0][j][0], poses[j][0]) for j in near])).mean()))
        poses[seq[0]] = at_rest[0] @ _turn(spin), at_rest[1]
    pairs = [(range(at, at + len(p)), p) for at, p in tracks]
    for i in seq:
        for j in (i + 4, i + 9, i + 16, i + 30):
            if j > e or i not in labels or j not in labels:
                continue
            for m in _matcher.knnMatch(labels[i][1], labels[j][1], k=2):
                if len(m) == 2 and m[0].distance < .75 * m[1].distance:
                    u, w = labels[i][0][m[0].queryIdx], labels[j][0][m[0].trainIdx]
                    x, _, ok = can.cast(i, u[None], poses[i])
                    if ok[0] and np.linalg.norm(can.project(j, x @ poses[j][0].T + poses[j][1])[0] - w) < 25:
                        pairs.append(((i, j), (u, w)))
    fixed = [i for i, b in ((s, base[0]), (e, base[1])) if b is not None]
    out = _bundle(can, pairs, rims, poses, seq, fixed)
    if out is None:
        return None
    poses, flow = out
    full = [poses[min(max(i, s), e)] for i in range(n)]
    return full, (s if base[0] is not None else 0), (e if base[1] is not None else n - 1), base, flow


def _hold(data):
    """Primeiro e último quadro com mão em cena."""
    seen = [int(b[0]) for a in data["areas"].values() if a.get("nome") in HANDS for b in a.get("caixas", [])]
    for a in data["areas"].values():
        if a.get("tipo") == "mao":
            seen += [k + (a.get("inicio") or 0) for k, s in enumerate(a.get("estado", [])) if s not in ("ausente", "perdida", "incerta")]
    return seen


def _touch(can, hands, views):
    """Quadros em que o recorte da mão encosta no da lata."""
    out = []
    for i, m in can.masks.items():
        wide = cv2.dilate(m, np.ones((9, 9), np.uint8))
        for key in hands:
            bits = views.bits[key][0]
            if i < len(bits) and bits[i].any() and _area(views.mask(key, i) & wide) > 25:
                out.append(i)
                break
    return out


def refine_carried_cans(data, cache, video):
    from areas_place import _rings_faces

    world = data.get("mundo") or {}
    if (not cache or not video or data.get("cortes") or len(world.get("alinhamento") or []) != 1
            or len(set(world.get("tomada") or [])) != 1 or not _hold(data)):
        return
    ground = world["alinhamento"][0]
    if ground.get("estado") != "automatico" or ground.get("rotacao") is None:
        return
    down = np.asarray(ground["rotacao"], float)[1]
    down = down / np.linalg.norm(down)
    chosen = [k for k, a in data["areas"].items()
              if (a.get("geometria") or {}).get("metodo") == "cilindro" and a.get("tipo") == "objeto" and a.get("recorte")
              and not a.get("inicio") and not any(r.get("forcado") for r in a.get("fixo") or [])
              and np.shape(a["geometria"].get("vertices")) == (4 * SIDES, 3)]
    if not chosen:
        return
    try:
        views = _Views(data, cache)
    except (OSError, ValueError, KeyError):
        return
    hands = [k for k, a in data["areas"].items() if a.get("nome") in HANDS and k in views.bits]
    poses = tuple(np.asarray(world[k], float) for k in ("origem_camera", "rotacao_camera", "focal_px", "centro_px"))
    C, R, f, _ = poses
    n, native = len(C), data["focal_px"]
    for key in chosen:
        a = data["areas"][key]
        try:
            can = Can(views, key, world, down)
            touch = _touch(can, hands, views)
            if len(touch) < 6:
                continue
            solved = _solve(can, key, data, video, int(data.get("primeiro_quadro") or 0), (min(touch), max(touch)))
            if solved is None:
                continue
            full, start, end, base, flow = solved
            ids = sorted(can.masks)
            new = np.array([can.fit(i, full[i]) for i in ids])
            old = np.array([can.overlap(_previous(a, i, poses, native) if i < start else _live(a, i, poses, native), i) for i in ids])
        except (ValueError, KeyError, IndexError, TypeError, cv2.error, np.linalg.LinAlgError):
            continue
        held = (np.array(ids) >= start) & (np.array(ids) <= end)
        if held.sum() < 6 or np.median(new[held]) < .75 or np.mean(new) < np.mean(old) - .01 or np.median(flow) > 4:
            continue
        angle = np.arange(SIDES) * 2 * np.pi / SIDES
        local = np.concatenate([np.c_[can.radius * np.cos(angle), np.full(SIDES, y), can.radius * np.sin(angle)]
                                for y in np.linspace(-can.half, can.half, 4)])
        turn = np.array([p[0] for p in full])
        move = np.array([p[1] for p in full])
        stretch = np.stack([np.ones(n), np.ones(n), native / f], 1)
        t = np.einsum("nji,nj->ni", R, move - C) * stretch
        Rc = np.einsum("nji,njk->nik", R, turn) * stretch[:, :, None]
        seen = set(ids)
        moving = lambda i: start < i < end
        states = [s if s != "ausente" else "estimada" if moving(i) else "ausente" for i, s in enumerate(a["estado"])]
        states = ["ausente" if s == "ausente" else "estimada" if i not in seen or not moving(i) else s for i, s in enumerate(states)]
        far = a.get("distancia_camera")
        if far:
            reach = np.linalg.norm(move - C, axis=1)
            far.update(valor=[None if s == "ausente" else float(d) for s, d in zip(states, reach)],
                       relativa=[None if s == "ausente" else float(d / reach[0]) for s, d in zip(states, reach)])
        if "mundo" in a:
            a["mundo"] = dict(base=turn.tolist(), origem=move.tolist(), centro=move.tolist())
        for name in ("ajuste_cenario", "teste_rigido_px", "ancoras_locais", "fator_apoio"):
            a.pop(name, None)
        geometry = dict(vertices=local.tolist(), faces=[list(map(int, x)) for x in _rings_faces(local, SIDES)], metodo="cilindro",
                        estimada=True, R=Rc.tolist(), t=t.tolist(),
                        transporte=dict(sai=start, volta=end, antes=round(float(np.median(old)), 3), depois=round(float(np.median(new)), 3),
                                        fluxo_px=round(float(np.median(flow)), 2), apoio=[None if b is None else b.tolist() for b in base]))
        a["fixo"] = []
        if base[0] is not None:
            rest = local @ turn[0].T + move[0]
            shot = int(world["tomada"][0])
            a["fixo"] = [dict(tomada=shot, estado="fixo", vertices=rest.tolist(), movel_desde=start, ancorado=True,
                              motivo="de pé no apoio, conferida nos recortes")]
            geometry["fixos"] = [dict(tomada=shot, vertices=rest.tolist(),
                                      quadros_fora=[i for i in range(start) if states[i] == "ausente"])]
        a.update(pontos=local.tolist(), estado=states, centro=t.tolist(), R=Rc.tolist(), t=t.tolist(), geometria=geometry)


def _live(a, i, poses, native):
    C, R, f, _ = poses
    g = a["geometria"]
    r, t = np.asarray(g.get("R", a["R"])[i], float), np.asarray(g.get("t", a["t"])[i], float)
    return (np.asarray(g["vertices"], float) @ r.T + t) * [1, 1, f[i] / native] @ R[i].T + C[i]

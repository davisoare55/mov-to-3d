"""Ajuste conjunto do corpo: a malha acompanha o movimento real dos pixels, sem tremer.

O SAM 3D Body lê cada quadro sozinho. Aqui o passo entre quadros vem da imagem (fluxo óptico nos pontos
visíveis), a forma continua presa à leitura original e a aceleração precisa ser plausível. Nunca atravessa
cortes, e só entra se pontos que ficaram fora da conta também melhorarem.
"""
import cv2
import numpy as np
from scipy.linalg import solveh_banded
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from areas_clip import seek
from areas_mesh import relief

FLIP = np.array([1., -1., -1.])
# Tronco, pescoço, cabeça e membros do MHR; dedos só acompanham o punho.
JOINTS = [1, 2, 3, 4, 18, 19, 20, 21, 34, 35, 36, 37, 38, 39, 40, 41, 42, 74, 75, 76, 77, 78, 110, 113]
SIDE = 960          # maior lado da imagem usada no fluxo
LIMIT = 1.          # ida e volta do fluxo, em pixels da imagem reduzida


def exp(v):
    return Rotation.from_rotvec(v.reshape(-1, 3)).as_matrix().reshape(v.shape + (3,))


def turn(a, b):
    m = a.swapaxes(-1, -2) @ b
    return Rotation.from_matrix(m.reshape(-1, 3, 3)).as_rotvec().reshape(m.shape[:-1])


def split(z):
    """Pose global do MHR para rotação e posição em relação ao osso pai."""
    P, par = z["pose"].astype(float), z["joint_parents"].astype(int)
    G = Rotation.from_quat(P[..., 3:7].reshape(-1, 4)).as_matrix().reshape(P.shape[:2] + (3, 3))
    L, t, q = G.copy(), P[..., :3].copy(), par[1:]
    up = G[:, q].swapaxes(-1, -2)
    L[:, 1:] = up @ G[:, 1:]
    t[:, 1:] = (up @ (P[:, 1:, :3] - P[:, q, :3])[..., None])[..., 0] / P[:, q, 7:]
    return L, t


def chain(z, L, t):
    par, s = z["joint_parents"].astype(int), z["pose"][..., 7].astype(float)
    G, p = L.copy(), t.copy()
    for j in range(1, len(par)):
        q = par[j]
        G[:, j] = G[:, q] @ L[:, j]
        p[:, j] = p[:, q] + s[:, q, None] * (G[:, q] @ t[:, j, :, None])[..., 0]
    return G, p


def skin(z):
    return csr_matrix((z["skin_weights"].astype(float), (z["vert_indices"].astype(int), z["skin_indices"].astype(int))),
                      (z["malha"].shape[1], len(z["joint_parents"])))


def rebuild(z, L, t, origin):
    """Aplica a pose nova em esqueleto, malha, juntas e origem ao mesmo tempo."""
    P = z["pose"].astype(float)
    T, n = P.shape[:2]
    G, p = chain(z, L, t)
    G0 = Rotation.from_quat(P[..., 3:7].reshape(-1, 4)).as_matrix().reshape(G.shape)
    D = G @ G0.swapaxes(-1, -2)
    A = np.concatenate([D, (p - (D @ P[..., :3, None])[..., 0])[..., None]], -1).reshape(T, n, 12)
    W, out = skin(z), dict(z)
    for k in ("malha", "juntas", "pose"):
        out[k] = z[k].copy()
    for i in range(T):
        o = z["origin"][i]
        v, k = ((z[a][i] - o) * FLIP * 100 for a in ("malha", "juntas"))
        M = (W @ A[i]).reshape(-1, 3, 4)
        for name, x, m in (("malha", v, M), ("juntas", k, M[cKDTree(v).query(k)[1]])):
            out[name][i] = ((m[:, :, :3] @ x[..., None])[..., 0] + m[:, :, 3]) * FLIP * .01 + origin[i]
    q = Rotation.from_matrix(G.reshape(-1, 3, 3)).as_quat().reshape(T, n, 4)
    q *= np.where((q * P[..., 3:7]).sum(-1, keepdims=True) < 0, -1, 1)
    out["pose"][..., :3], out["pose"][..., 3:7] = p, q
    out["origin"] = origin.astype(z["origin"].dtype)[:, None]
    return out


class Motion:
    """Passo da imagem entre quadros seguidos, só no recorte do corpo."""
    def __init__(self, video, first, z):
        self.frames = z["linhas"][:, 0].astype(int)
        self.f = z["linhas"][:, 5].astype(float)
        cap = cv2.VideoCapture(str(video))
        seek(cap, first + int(self.frames[0]), video)
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        V, last, at, self.steps = z["malha"], None, int(self.frames[0]), {}
        for i, frame in enumerate(self.frames):
            while at <= frame:
                ok, image = cap.read()
                at += 1
                if not ok:
                    raise ValueError("O vídeo tem menos quadros que o corpo")
            if not i:
                h, w = image.shape[:2]
                self.s = min(1., SIDE / max(h, w))
                self.size = np.array([w, h])
            g = cv2.cvtColor(cv2.resize(image, None, fx=self.s, fy=self.s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            u = self.project(V[i], self.f[i])
            box = np.r_[u.min(0), u.max(0)]
            if last is not None and frame == self.frames[i - 1] + 1:
                old, b = last
                lo = np.clip(np.minimum(b[:2], box[:2]) - 32, 0, None).astype(int)
                hi = np.maximum(b[2:], box[2:]).astype(int) + 32
                a, c = (x[lo[1]:hi[1], lo[0]:hi[0]] for x in (old, g))
                if min(a.shape) >= 32:
                    a, c = np.ascontiguousarray(a), np.ascontiguousarray(c)
                    self.steps[i - 1] = lo, dis.calc(a, c, None).astype(np.float16), dis.calc(c, a, None).astype(np.float16)
            last = g, box
        cap.release()

    def project(self, X, f):
        return (X[..., :2] / np.maximum(X[..., 2:], 1e-4) * f + self.size / 2) * self.s

    def step(self, i, u, back=False):
        """Para onde u anda de i para i+1 (ou o contrário) e se a ida e a volta concordam."""
        if i not in self.steps:
            return np.zeros_like(u), np.zeros(len(u), bool)
        lo, *flow = self.steps[i]
        if back:
            flow = flow[::-1]
        def read(m, x):
            x = (x - lo).astype(np.float32)
            return cv2.remap(m.astype(np.float32), x[None, :, 0], x[None, :, 1], cv2.INTER_LINEAR, borderValue=(1e4, 1e4))[0]
        d = read(flow[0], u)
        return d, np.linalg.norm(d + read(flow[1], u + d), axis=1) < LIMIT


def sample(z, per):
    """Pontos bem presos a cada osso, sempre os mesmos."""
    W = skin(z).tocsc()
    strong, r = np.asarray(W.max(1).todense()).ravel(), np.random.default_rng(0)
    owner = np.asarray(W.argmax(1)).ravel()
    ids = [r.choice(a, min(per, len(a)), False) for j in np.unique(owner) if len(a := np.flatnonzero((owner == j) & (strong > .6)))]
    ids = np.concatenate(ids)
    par = z["joint_parents"].astype(int)
    below = np.eye(len(par), dtype=bool)
    for j in range(1, len(par)):
        below[:, j] |= below[:, par[j]]
    W = W.tocsr()[ids].toarray()
    return ids, W, W @ below.T.astype(float)        # quanto cada ponto obedece a cada osso e aos que saem dele


def visible(z, ids, m, old=None, change=None):
    """Pontos que a câmera vê. Com old, só os quadros de change são refeitos."""
    s, (w, h), faces = m.s / 2, m.size * m.s / 2, z["faces"].astype(int)
    out = np.zeros((len(z["malha"]), len(ids)), bool) if old is None else old.copy()
    for i in range(len(out)) if old is None else change:
        V = z["malha"][i].astype(float)
        out[i] = False
        u = V[:, :2] / np.maximum(V[:, 2:], 1e-4) * m.f[i] * s + np.array([w, h]) / 2
        a, b, c = u[faces.T]
        lo, hi = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
        # Só o lado virado para a câmera e dentro do quadro pode estar na frente: metade do trabalho, mesmo resultado.
        front = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]) < 0
        d = relief(V, faces[front & (hi > -1).all(1) & (lo < [w + 1, h + 1]).all(1)], m.f[i] * s, np.array([w, h]) / 2, int(w), int(h))
        u = np.round(m.project(V[ids], m.f[i]) / 2).astype(int)
        k = np.flatnonzero((u >= 2).all(1) & (u[:, 0] < int(w) - 2) & (u[:, 1] < int(h) - 2))
        out[i, k] = V[ids[k], 2] < d[u[k, 1], u[k, 0]] + .015
    return out


def error(X, vis, m):
    """Diferença entre o passo da malha e o da imagem, em pixels do vídeo."""
    u, e = np.stack([m.project(x, f) for x, f in zip(X, m.f)]), np.full((len(X) - 1, X.shape[1]), np.nan)
    for i in m.steps:
        d, ok = m.step(i, u[i])
        ok &= vis[i] & vis[i + 1]
        e[i, ok] = np.linalg.norm(u[i + 1] - u[i] - d, axis=1)[ok] / m.s
    return e


def jumps(z, ids, reach, vis, m, link, most=4, least=7.):
    """Troca pulos de 1 a 4 quadros de um osso pela ponte entre os quadros bons, só se a imagem confirmar."""
    par = z["joint_parents"].astype(int)
    L, t = split(z)
    G, p = chain(z, L, t)
    X, o = z["malha"][:, ids].astype(float), z["origin"][:, 0].astype(float)
    angle = lambda a, b: np.linalg.norm(turn(a, b), axis=-1)
    speed = angle(L[:-1], L[1:])
    pad = np.pad(speed, ((6, 6), (0, 0)), constant_values=np.nan)
    usual = np.nanmedian(np.stack([pad[k:k + len(speed)] for k in range(13)]), 0)
    found = []
    for n in range(1, min(most, len(L) - 2) + 1):
        bridge = angle(L[:-n - 1], L[n + 1:])
        q = np.minimum(speed[:len(bridge)], speed[n:n + len(bridge)])
        whole = np.array([link[i:i + n + 1].all() for i in range(len(bridge))])
        ok = (q > np.radians(least)) & (q > 1.5 * usual[:len(bridge)]) & (bridge < q) & whole[:, None]
        found += [(q[i, j] / (bridge[i, j] + usual[i, j] + .01), i + 1, n, j) for i, j in zip(*np.nonzero(ok))]
    used, log = np.zeros(L.shape[:2], bool), []
    for _, l, n, j in sorted(found, reverse=True):
        r, k = l + n, np.flatnonzero(reach[:, j] > .7)
        if par[j] < 0 or not len(k) or used[l - 1:r + 1, j].any():
            continue
        new = L[l - 1, j] @ exp(np.arange(1, n + 1)[:, None] / (n + 1) * turn(L[l - 1, j], L[r, j]))
        D = G[l:r, par[j]] @ new @ G[l:r, j].swapaxes(-1, -2)
        c = p[l:r, j] * FLIP * .01 + o[l:r]
        Y = np.stack([((X[l + i, k] - c[i]) * FLIP @ D[i].T) * FLIP + c[i] for i in range(n)])
        before, after = [], []
        for a, step in ((l - 1, 1), (r, -1)):
            x, good = m.project(X[a, k], m.f[a]), vis[a, k].copy()
            for i in range(a + step, a + step * (n + 1), step):
                d, ok = m.step(min(i, i - step), x, step < 0)
                x, good = x + d, good & ok
                before.append(np.linalg.norm(m.project(X[i, k], m.f[i]) - x, axis=1)[good])
                after.append(np.linalg.norm(m.project(Y[i - l], m.f[i]) - x, axis=1)[good])
        before, after = np.concatenate(before) / m.s, np.concatenate(after) / m.s
        if len(before) < max(8, 3 * n) or np.median(after) + .5 > .8 * np.median(before):
            continue
        used[l - 1:r + 1, j], L[l:r, j] = True, new
        log.append((l, n, j))
        X[l:r, k] = Y
        G, p = chain(z, L, t)
    return L, t, log


def flicker(U, link, reach=4):
    """Quantos pixels a leitura de cada ponto pisca, em todo o trecho em volta. Pulo isolado e gesto contínuo dão quase zero."""
    d = np.full((len(U) + 2 * reach,) + U.shape[1:2], np.nan)
    whole = np.flatnonzero(link[:-1] & link[1:])
    d[whole + reach + 1] = np.linalg.norm(U[whole + 1] - (U[whole] + U[whole + 2]) / 2, axis=-1)
    near = np.stack([d[k:k + len(U)] for k in range(2 * reach + 1)])
    some = np.isfinite(near).any(0)
    return np.where(some, np.nanmedian(np.where(some, near, 0), 0), 0)


def banded(H, E, E2, g):
    """Resolve o sistema em que cada quadro só conversa com os dois vizinhos de cada lado."""
    T, d = g.shape
    band = np.zeros((3 * d, T * d))
    r, c = np.indices((d, d))
    for M, off in ((H, 0), (E, 1), (E2, 2)):
        k = r + off * d >= c
        at = np.arange(T - off)[:, None] * d
        band[(r + off * d - c)[k][None], at + c[k][None]] = M[:T - off][:, k]
    return solveh_banded(band, -g.ravel(), lower=True, check_finite=False).reshape(T, d)


def recount(m, frames, f):
    """A mesma leitura de movimento para outra lista de quadros: linhas criadas depois ficam sem leitura."""
    import copy
    out = copy.copy(m)
    row = {int(t): i for i, t in enumerate(frames)}
    out.frames, out.f = np.asarray(frames), np.asarray(f, float)
    out.steps = {row[int(m.frames[i])]: s for i, s in m.steps.items()
                 if int(m.frames[i]) in row and row.get(int(m.frames[i]) + 1) == row[int(m.frames[i])] + 1}
    return out


def solve(z, ids, W, reach, vis, m, link, cuts=(60., 20., 6., 3.), near=15.):
    """Todos os quadros juntos: três valores de posição e o giro de cada osso principal.

    cuts: erro de passo tolerado em cada volta, em pixels. Começa largo para a leitura que pula ser puxada
    para o lugar e termina apertado. A folga só vale onde a leitura pisca: na firme, um fluxo muito diferente é
    de algo passando na frente.
    """
    par, P = z["joint_parents"].astype(int), z["pose"].astype(float)
    js, T, f = np.array(JOINTS), len(P), m.f
    K, up = len(js), par[js]
    d, each = 3 + 3 * K, np.arange(3 + 3 * K)
    L0, t = split(z)
    G, p = chain(z, L0, t)
    L, o0 = L0.copy(), z["origin"][:, 0].astype(float)
    o, X0 = o0.copy(), z["malha"][:, ids].astype(float)
    U0 = X0[..., :2] / X0[..., 2:] * f[:, None, None]
    body = (X0 - o0[:, None]) * FLIP * 100
    # Cada ponto no referencial dos ossos que o carregam.
    vi, ji = np.nonzero(W)
    share, ends = W[vi, ji], np.flatnonzero(np.r_[True, np.diff(vi) > 0])
    held = np.einsum("tkba,tkb->tka", G[:, ji], body[:, vi] - p[:, ji])
    triple = link[:-1] & link[1:]
    keep = np.r_[[(f.mean() / 6)**2] * 2, 1 / .05**2, [1 / np.radians(6)**2] * (3 * K)]
    calm = np.r_[[2 / f.mean()] * 2, .0015, [np.radians(2)] * (3 * K)]
    shaky = flicker(U0, link)
    for cut in cuts:
        G, p = chain(z, L, t)
        X = np.add.reduceat(share[:, None] * ((G[:, ji] @ held[..., None])[..., 0] + p[:, ji]), ends, 1) * FLIP * .01 + o[:, None]
        U = X[..., :2] / X[..., 2:] * f[:, None, None]
        H, E, E2, g = np.zeros((T, d, d)), np.zeros((T, d, d)), np.zeros((T, d, d)), np.zeros((T, d))
        old = None
        for i in range(T):
            x = X[i]
            S = np.zeros((len(ids), 2, 3))
            S[:, 0, 0] = S[:, 1, 1] = f[i] / x[:, 2]
            S[:, :, 2] = -U[i] / x[:, 2:]
            J = np.empty((len(ids), 2, d))
            J[:, :, :2] = S[:, :, :2] * o[i, 2]
            J[:, :, 2] = S @ o[i]
            arm = x[None] - (p[i, js] * FLIP * .01 + o[i])[:, None]
            spin = np.cross(arm[:, :, None], S[None]) * reach[:, js].T[:, :, None, None]
            axes = FLIP[:, None] * np.where((up >= 0)[:, None, None], G[i, up], np.eye(3))
            J[:, :, 3:] = (spin.reshape(K, -1, 3) @ axes).reshape(K, len(ids), 2, 3).transpose(1, 2, 0, 3).reshape(len(ids), 2, -1)
            e = U[i] - U0[i]
            w = np.where(vis[i], 1., .3) / near**2 / (1 + (e**2).sum(1) / (3 * near)**2)
            A = (J * w[:, None, None]).reshape(-1, d)
            H[i] += A.T @ J.reshape(-1, d)
            g[i] += A.T @ e.ravel()
            if i and link[i - 1]:
                u = (U[i - 1] + m.size / 2) * m.s
                step, ok = m.step(i - 1, u)
                ok &= vis[i - 1] & vis[i]
                if ok.sum() >= 8:
                    e = (U[i] - U[i - 1] - step / m.s)[ok]
                    own = np.clip(np.minimum(shaky[i - 1], shaky[i])[ok], 3., cut)
                    w = .25 / (1 + (e**2).sum(1) / own**2)
                    a, b = old[ok].reshape(-1, d), J[ok].reshape(-1, d)
                    w, e = np.repeat(w, 2)[:, None], e.ravel()
                    H[i - 1] += (a * w).T @ a
                    H[i] += (b * w).T @ b
                    E[i - 1] -= (b * w).T @ a
                    g[i - 1] -= (a * w).T @ e
                    g[i] += (b * w).T @ e
            old = J
        now = np.c_[o[:, :2] / o[:, 2:] - o0[:, :2] / o0[:, 2:], np.log(o[:, 2] / o0[:, 2]),
                    turn(L[:, js].swapaxes(-1, -2), L0[:, js].swapaxes(-1, -2)).reshape(T, -1)]
        H[:, each, each] += keep
        g += keep * now
        # Aceleração plausível, sem punir gesto brusco.
        v = np.c_[np.diff(o[:, :2] / o[:, 2:], axis=0), np.diff(np.log(o[:, 2])),
                  turn(L[1:][:, js].swapaxes(-1, -2), L[:-1][:, js].swapaxes(-1, -2)).reshape(T - 1, -1)]
        a = np.diff(v, axis=0)
        big = np.c_[np.repeat(np.linalg.norm(a[:, :2] / calm[:2], axis=1)[:, None], 2, 1), np.zeros(T - 2),
                    np.repeat(np.linalg.norm((a[:, 3:] / calm[3:]).reshape(T - 2, K, 3), axis=-1), 3, 1)]
        w = triple[:, None] / (1 + big**2 / (2 * cut / 3)**2) / calm**2
        for k, c in enumerate((1, -2, 1)):
            g[k:T - 2 + k] += c * w * a
            H[k:T - 2 + k, each, each] += c * c * w
        E[:T - 2, each, each] -= 2 * w
        E[1:T - 1, each, each] -= 2 * w
        E2[:T - 2, each, each] += w
        x = banded(H, E, E2, g)
        L[:, js] = exp(x[:, 3:].reshape(T, K, 3)) @ L[:, js]
        depth = o[:, 2:] * np.exp(x[:, 2:3])
        o = np.c_[(o[:, :2] / o[:, 2:] + x[:, :2]) * depth, depth]
    return L, t, o


def polish(z, video, first, shots, log=print, per=6, kit=None):
    """Devolve (malha, relatório). Sem melhora fora da conta, a malha volta como entrou."""
    frames = z["linhas"][:, 0].astype(int)
    if len(frames) < 12 or "skin_weights" not in z:
        return z, None
    link = (np.diff(frames) == 1) & (np.diff(np.asarray(shots)[frames]) == 0)
    m = Motion(video, first, z)
    m.steps = {i: s for i, s in m.steps.items() if link[i]}
    if kit is not None:
        kit["passos"] = m           # o ajuste no mundo usa a mesma leitura
    ids, W, reach = sample(z, 2 * per)
    vis = visible(z, ids, m)
    L, t, fixed = jumps(z, ids, reach, vis, m, link)
    new = z
    if fixed:
        new = rebuild(z, L, t, z["origin"][:, 0].astype(float))
        vis = visible(new, ids, m, vis, sorted({l + i for l, n, _ in fixed for i in range(n)}))
    fit = np.random.default_rng(1).random(len(ids)) < .5
    L, t, o = solve(new, ids[fit], W[fit], reach[fit], vis[:, fit], m, link)
    done = rebuild(new, L, t, o)
    for k in ("malha", "juntas", "pose", "origin"):
        if not np.isfinite(done[k]).all():
            return z, None
    a, b = (error(q["malha"][:, ids[~fit]].astype(float), vis[:, ~fit], m) for q in (z, done))
    both = np.isfinite(a + b)
    if both.sum() < 100:
        return z, None
    a, b = (np.percentile(e[both], [50, 90]) for e in (a, b))
    report = dict(passo_px=[round(float(a[0]), 2), round(float(b[0]), 2)], passo_p90_px=[round(float(a[1]), 2), round(float(b[1]), 2)],
                  pulos=[[int(frames[l]), int(n), int(j)] for l, n, j in fixed], aceito=bool(b[0] < .95 * a[0] and b[1] < 1.02 * a[1]))
    log(f"Corpo: passo da malha contra a imagem de {a[0]:.2f} para {b[0]:.2f} px, {len(fixed)} pulos" + ("" if report["aceito"] else "; sem ganho, mantida a leitura original"))
    return (done if report["aceito"] else z), report

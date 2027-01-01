"""Soluções 3D por área, todas a partir da mesma leitura. Espaço da câmera OpenCV.

Unidade: metros nominais. A escala de uma só câmera é estimada, nunca medida.
"""
from copy import copy
from itertools import permutations
import warnings

import cv2
import numpy as np
from scipy.linalg import solveh_banded
from scipy.ndimage import median_filter

from areas_sensor import FUNDO, ROSTO, MAO

# Regiões que mexem com expressão ficam fora do ajuste rígido.
STABLE = [10, 67, 109, 297, 338, 103, 332, 54, 284, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 21, 251,
          162, 389, 127, 356, 234, 454, 104, 69, 108, 337, 299, 333, 68, 298, 71, 301, 50, 280, 101, 330]
FACE_HEIGHT = .18   # altura nominal, testa ao queixo
PALM = .09          # punho à base do dedo médio
MOUTH_EYES = dict(eyes=[33, 133, 159, 145, 362, 263, 386, 374], mouth=[61, 291, 0, 17])


def frame_neighbors(n, idx, shots=None, strict=False):
    """Leituras anterior e seguinte em duas passagens. -1 indica ausência."""
    f = np.arange(n)
    found = np.zeros(n, bool)
    found[idx] = True
    left = np.maximum.accumulate(np.where(found, f, -1))
    right = np.minimum.accumulate(np.where(found, f, n)[::-1])[::-1]
    if strict and n:
        left = np.r_[-1, left[:-1]]
        right = np.r_[right[1:], n]
    right[right == n] = -1
    if shots is not None:
        left[shots[left] != shots] = -1
        right[shots[right] != shots] = -1
    return left, right


def nearest_frame(n, idx, shots=None, missing=None):
    """Empates vão ao quadro anterior, como argmin nas leituras ordenadas."""
    if not len(idx):
        raise ValueError("Nenhuma leitura disponível")
    a, b = frame_neighbors(n, idx, shots)
    f = np.arange(n)
    near = np.where((b < 0) | ((a >= 0) & (f - a <= b - f)), a, b)
    distance = np.abs(f - near)
    absent = near < 0
    distance[absent] = n + 1 if missing is None else missing
    near[absent] = idx[0]
    return distance, near


def rodrigues(r):
    """Vetores de rotação (N,3) para matrizes (N,3,3)."""
    r = np.asarray(r, float).reshape(-1, 3)
    a = np.linalg.norm(r, axis=1)[:, None, None]
    k = r / np.maximum(a[:, :, 0], 1e-12)
    K = cross(k)
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def cross(v):
    z = np.zeros(len(v))
    return np.stack([z, -v[:, 2], v[:, 1], v[:, 2], z, -v[:, 0], -v[:, 1], v[:, 0], z], 1).reshape(-1, 3, 3)


def rvec(R):
    return cv2.Rodrigues(np.asarray(R, float))[0].ravel()


class Lens:
    def __init__(self, size, focal=None):
        w, h = map(float, size)
        self.provisional = not focal
        self.f = float(focal or .9 * max(w, h))
        self.c = np.array([w / 2, h / 2])
        self.cuts = ()   # quadros em que começa outro enquadramento

    def shots(self, n):
        """Número do plano de cada quadro."""
        return np.searchsorted(np.asarray(self.cuts, int), np.arange(n), side="right")

    def absent(self, state, found):
        """Num plano em que a coisa nunca foi vista não existe estimativa: ela está ausente."""
        g = self.shots(len(state))
        here = set(g[np.asarray(found, bool)])
        return [s if v in here else "ausente" for s, v in zip(state, g)]

    @property
    def K(self):
        return np.array([[self.f, 0, self.c[0]], [0, self.f, self.c[1]], [0, 0, 1]])

    def project(self, P):
        return P[..., :2] / P[..., 2:] * self.f + self.c

    def ray(self, uv):
        q = (np.asarray(uv, float) - self.c) / self.f
        return np.concatenate([q, np.ones((*q.shape[:-1], 1))], -1)


def _accel(n, cuts=(), w=None):
    """Penalidade de aceleração. Nunca liga quadros de lados opostos de um corte."""
    D = np.zeros((max(n - 2, 0), n))
    i = np.arange(max(n - 2, 0))
    D[i, i], D[i, i + 1], D[i, i + 2] = 1, -2, 1
    for c in cuts:
        D[max(c - 2, 0):max(c, 0)] = 0
    return D if w is None else D.T @ (w[:, None] * D)


def solve_time(H, g, x, sigma, cuts=(), ease=None):
    """Resolve todos os quadros juntos: medições mais continuidade nos dois sentidos.

    Matriz em faixa, então o custo cresce em linha reta com a duração.
    """
    n, k = x.shape
    u = 2 * k
    A = np.zeros((u + 1, n * k))
    b = -g.reshape(-1).copy()
    i = np.arange(n)
    for a in range(k):
        for c in range(a, k):
            A[u - (c - a), i * k + c] += H[:, a, c]
    q = np.ones(max(n - 2, 0)) if ease is None else np.asarray(ease, float)[1:-1].copy()
    for c in cuts:
        q[max(c - 2, 0):max(c, 0)] = 0
    dd = np.zeros((n, k))
    acc = q[:, None] * (x[:-2] - 2 * x[1:-1] + x[2:])
    for o, v in ((0, 1), (1, -2), (2, 1)):
        dd[o:n - 2 + o] += v * acc
    for a in range(k):
        s2 = sigma[a]**2
        for o, v in ((0, 1), (1, 4), (2, 1)):
            A[u, (np.arange(n - 2) + o) * k + a] += v * q / s2
        A[u - k, np.arange(1, n - 1) * k + a] -= 2 * q / s2
        A[u - k, np.arange(2, n) * k + a] -= 2 * q / s2
        A[0, np.arange(2, n) * k + a] += q / s2
        b[i * k + a] -= dd[:, a] / s2
    A[u] += 1e-6 * np.maximum(1, A[u])
    return solveh_banded(A, b, check_finite=False).reshape(n, k)


def find_cuts(D):
    """Trocas de plano e de zoom na montagem, pelos pontos de todas as regiões."""
    if "cortes" in D:           # já conferidos na imagem, quadro contra quadro
        return [int(c) for c in D["cortes"]]
    O, cls = D["tracks"], D["cls"]
    n = O.shape[1]
    side = float(max(D["size"]))
    step = np.full((n, 3), np.nan)
    life = np.zeros(n)
    for i in range(1, n):
        a = np.isfinite(O[:, i - 1, 0])
        k = a & np.isfinite(O[:, i, 0])
        life[i] = k.sum() / max(a.sum(), 1)
        q = k & (cls == FUNDO)
        q = q if q.sum() >= 8 else k
        if q.sum() >= 6:
            A, _ = cv2.estimateAffinePartial2D(O[q, i - 1], O[q, i], ransacReprojThreshold=2)
            if A is not None:
                c = np.array([D["size"][0] / 2, D["size"][1] / 2])
                step[i] = [np.log(np.hypot(A[0, 0], A[1, 0])), *((A[:, :2] @ c + A[:, 2] - c) / side)]
    # Uma troca de plano muda a imagem de uma vez. Correr com a câmera também apaga
    # pontos e dá trancos, mas a imagem já vinha mudando nos quadros vizinhos.
    change = D.get("change")

    def sudden(i):
        if change is None or not len(change):
            return True
        side = np.r_[change[max(1, i - 4):i], change[i + 1:i + 5]]
        return not len(side) or change[i] > max(3., 1.8 * np.median(side))
    out = []
    for i in range(1, n):
        if not sudden(i):
            continue
        near = [j for j in range(max(1, i - 3), min(n, i + 4)) if j != i and np.isfinite(step[j, 0])]
        if life[i] < .08:
            out.append(i)
        elif np.isfinite(step[i, 0]) and len(near) >= 3:
            d = abs(step[i] - np.median(step[near], 0))
            spread = np.median(abs(step[near] - np.median(step[near], 0)), 0)
            if (d > np.maximum([.025, .03, .03], 8 * spread)).any():
                out.append(i)
    return out


def digital_zooms(D, cuts):
    """Separa o zoom digital dos cortes de verdade: (cortes, fator por quadro ou None).

    Aproximar na montagem troca o tamanho da imagem inteira de um quadro para o outro, em volta do centro,
    enquanto a câmera e as pessoas continuam o que já faziam. O plano é o mesmo: vira zoom, não corte.
    """
    O = np.asarray(D["tracks"], float)
    n, side, c0 = O.shape[1], float(max(D["size"])), np.asarray(D["size"], float) / 2
    back = np.asarray(D["cls"]) == FUNDO

    def step(i):
        if not 0 < i < n:
            return None
        a, b = O[:, i - 1] - c0, O[:, i] - c0
        k = np.isfinite(a[:, 0]) & np.isfinite(b[:, 0])
        if k.sum() < 40:
            return None
        cv2.setRNGSeed(0)
        A, _ = cv2.estimateAffinePartial2D(a[k], b[k], ransacReprojThreshold=.0016 * side)
        if A is None:
            return None
        miss = np.linalg.norm(a[k] @ A[:, :2].T + A[:, 2] - b[k], axis=1) / side
        folks = miss[~back[k]]
        # quanto da imagem anda junto, e quanto das pessoas continua por perto
        return (np.array([np.log(np.hypot(A[0, 0], A[1, 0])), np.arctan2(A[1, 0], A[0, 0]), *A[:, 2] / side]),
                np.mean(miss < .004), np.mean(folks < .012) if len(folks) >= 20 else np.nan, k.sum() / np.isfinite(a[:, 0]).sum())
    real, zoom = [], np.ones(n)
    for c in cuts:
        got, sides = step(c), [s for s in map(step, [*range(c - 4, c), *range(c + 1, c + 5)]) if s]
        jump = None
        if got and len(sides) >= 3:
            v, rigid, near, alive = got
            usual = np.median([w[0] for w in sides], 0)
            extra = v - usual
            extra[2:] = v[2:] - np.exp(v[0]) * usual[2:]
            calm = np.median([w[1] for w in sides])
            if (alive > .3 and .015 < abs(extra[0]) < 1.4 and abs(extra[1]) < .01 and (abs(extra[2:]) < .01).all()
                    and rigid > max(.45, .8 * calm) and not near < .5):
                jump = float(np.exp(extra[0]))
        if jump:
            zoom[c:] *= jump
        else:
            real.append(int(c))
    return real, zoom if np.ptp(zoom) else None


def undigital(D, depth=None):
    """As trilhas como seriam sem o zoom digital, e a profundidade que ainda sabe achá-las na imagem."""
    g = D.get("zoom_digital")
    if g is None:
        return D, depth, None
    c = np.asarray(D["size"], float) / 2
    flat = {k: v for k, v in D.items() if k != "zoom_digital"}
    flat["tracks"] = ((D["tracks"] - c) / g[None, :, None] + c).astype(D["tracks"].dtype)
    if depth is not None:
        depth = copy(depth)
        depth.zoom = g[depth.f] * (1 if depth.zoom is None else depth.zoom)
    return flat, depth, g


def digital(camera, g):
    """Devolve o zoom digital à câmera resolvida sem ele."""
    if camera is None or g is None:
        return camera
    return dict(camera, zoom=np.asarray(camera["zoom"], float) * g, d=camera["d"] * g,
                erro_px=[None if e is None else float(e * k) for e, k in zip(camera["erro_px"], g)])


def agility(R, t, known, focal, accel=(.10, .35)):
    """Quanto afrouxar a continuidade em cada quadro (1 = calmo): giros e arrancos reais não podem ser alisados.

    Compara a aceleração do percurso lido, já sem o tremor de quadro a quadro, com a tolerância.
    """
    n, idx = len(R), np.flatnonzero(known)
    if n < 5 or len(idx) < 5:
        return np.ones(n)
    ref = R[idx[len(idx) // 2]]
    r = np.stack([rvec(R[i] @ ref.T) for i in idx])
    for i in range(1, len(r)):          # mesma volta que o quadro anterior
        a = np.linalg.norm(r[i])
        if a > 1e-6:
            r[i] = min((r[i], r[i] * (1 - 2 * np.pi / a)), key=lambda v: np.linalg.norm(v - r[i-1]))
    x = np.c_[r / np.radians(accel[0]), t[idx, :2] / t[idx, 2:] * focal / accel[1]]
    x = np.stack([np.interp(np.arange(n), idx, c) for c in x.T], 1)
    x = cv2.GaussianBlur(median_filter(x, (3, 1)), (1, 9), 1.5, borderType=cv2.BORDER_REPLICATE)
    a = np.zeros(n)
    a[1:-1] = np.linalg.norm(x[:-2] - 2 * x[1:-1] + x[2:], axis=1)
    a = cv2.dilate(a[:, None], np.ones((5, 1))).ravel()
    return 1 / (1 + (a / 2)**2)


def winding(R):
    """Percurso do giro somado quadro a quadro: não dá salto quando a peça passa de meia volta."""
    return np.cumsum(np.r_[np.zeros((1, 3)), [rvec(b @ a.T) for a, b in zip(R[:-1], R[1:])]], 0)


def rigid_bundle(lens, R, t, X, obs, w, rounds=14, free=True, prior=.006, cut=1.5, accel=(.10, .35), ease=None, far=None, slack=.08, anchor=None):
    """Ajusta juntos a pose por quadro e o volume 3D dos pontos.

    obs (P,T,2) com nan onde não foi visto. prior: metros que cada ponto pode sair da malha.
    accel: tolerância de aceleração em graus e em pixels.
    far: distância já conhecida por outro caminho em alguns quadros (nan no resto), com folga slack.
    anchor: quanto a pose pode se afastar da que entrou, em graus, pixels e fração da distância, e a folga de cada quadro; leitura isolada muito errada solta.
    """
    T = obs.shape[1]
    w = np.asarray(w, float).reshape(len(X), -1)     # peso por ponto ou por ponto e quadro
    X, X0 = X.copy(), X.copy()
    R, t = R.copy(), t.copy()
    R0, t0 = R.copy(), t.copy()
    seen = np.isfinite(obs[..., 0])
    z = np.median(t[:, 2])
    sig = np.r_[[np.radians(accel[0])] * 3, [accel[1] * z / lens.f] * 2, .0015 * z]
    # Só os pares ponto e quadro que existem entram na conta: a maioria das trilhas vive poucos quadros.
    from scipy.sparse import csr_matrix
    pi, ti = np.nonzero(seen)
    o, K = obs[pi, ti], len(pi)
    wk = w[pi, ti if w.shape[1] > 1 else 0]
    cut = np.asarray(cut, float)
    ck = cut if cut.ndim == 0 else np.broadcast_to(cut, seen.shape)[pi, ti]
    by_t = csr_matrix((np.ones(K), (ti, np.arange(K))), (T, K))
    by_p = csr_matrix((np.ones(K), (pi, np.arange(K))), (len(X), K))
    turn = lambda M, v: (M @ v[..., None])[..., 0]
    for it in range(rounds):
        RX = turn(R[ti], X[pi])
        P = RX + t[ti]
        zc = np.maximum(P[:, 2], 1e-4)
        e = lens.project(np.c_[P[:, :2], zc]) - o
        d = np.linalg.norm(e, axis=-1)
        W = wk / (1 + (d / (ck * (3 if it < 4 else 1)))**2)
        J = np.zeros((K, 2, 3))
        J[:, 0, 0] = J[:, 1, 1] = lens.f / zc
        J[:, 0, 2] = -lens.f * P[:, 0] / zc**2
        J[:, 1, 2] = -lens.f * P[:, 1] / zc**2
        G = np.concatenate([J @ -cross(RX), J], -1)
        GW = (G * W[:, None, None]).transpose(0, 2, 1)
        H = np.asarray(by_t @ (GW @ G).reshape(K, 36)).reshape(T, 6, 6)
        g = np.asarray(by_t @ turn(GW, e))
        if far is not None:
            k = np.flatnonzero(np.isfinite(far))
            soft = (10 / (slack * far[k]))**2
            H[k, 5, 5] += soft
            g[k, 5] += soft * (t[k, 2] - far[k])
        if anchor is not None:
            off = np.c_[winding(R @ R0.transpose(0, 2, 1)), t - t0]
            hold = np.c_[np.full((T, 3), np.radians(anchor[0])), np.repeat(anchor[1] * t0[:, 2:] / lens.f, 2, 1), anchor[2] * t0[:, 2:]]
            loose = np.maximum(4 * hold, np.r_[[0.] * 3, [1.] * 2, 0.] * 8 * t0[:, 2:] / lens.f)
            pull = 1 / hold**2 / (1 + (off / loose)**2) / np.reshape(anchor[3], (-1, 1))
            H[:, range(6), range(6)] += pull
            g += pull * off
        dx = solve_time(H, g, np.c_[winding(R), t], sig, lens.cuts, ease)
        R, t = rodrigues(dx[:, :3]) @ R, t + dx[:, 3:]
        if free and it >= 3:
            e = lens.project(turn(R[ti], X[pi]) + t[ti]) - o
            JX = J @ R[ti]
            JW = (JX * W[:, None, None]).transpose(0, 2, 1)
            A = np.asarray(by_p @ (JW @ JX).reshape(K, 9)).reshape(-1, 3, 3) + np.eye(3) / prior**2
            b = np.asarray(by_p @ turn(JW, e)) + (X - X0) / prior**2
            X = X - np.linalg.solve(A, b[..., None])[..., 0]
    d = np.full(seen.shape, np.nan)
    d[pi, ti] = np.linalg.norm(lens.project(turn(R[ti], X[pi]) + t[ti]) - o, axis=-1)
    return R, t, X, d


def quality(d, limit=2.5):
    """Erro mediano por quadro e se ele foi medido ou só estimado."""
    good = (d < limit).sum(0)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            e = np.nanmedian(np.where(d < 4 * limit, d, np.nan), 0)
    return np.where(good >= 10, "medida", "estimada").tolist(), \
        [None if not np.isfinite(v) else round(float(v), 3) for v in e], good.tolist()


SIDES = (234, 454), (33, 263), (133, 362), (61, 291), (127, 356)        # pontos iguais dos dois lados do rosto


def face_shape(L):
    """Volume da pessoa: média robusta da malha de todos os quadros alinhados."""
    ok = np.isfinite(L[:, 0, 0])
    Q = L[ok].astype(float)
    Q = Q - Q[:, STABLE].mean(1, keepdims=True)
    Q /= np.linalg.norm(Q[:, 10] - Q[:, 152], axis=1)[:, None, None]
    M = Q[len(Q) // 2]
    for _ in range(4):
        out = []
        for q in Q:
            U, S, Vt = np.linalg.svd(q[STABLE].T @ M[STABLE])
            D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
            out.append(q @ (Vt.T @ D @ U.T).T * (S @ D.diagonal() / (q[STABLE]**2).sum()))
        M = np.median(out, 0)
        M -= M[STABLE].mean(0)
    # Eixos do próprio rosto, não os do quadro de partida: direita da imagem, queixo para baixo, nuca para a frente da câmera.
    x = sum(M[b] - M[a] for a, b in SIDES)
    y = M[152] - M[10]
    x /= np.linalg.norm(x)
    y -= x * (x @ y)
    y /= np.linalg.norm(y)
    M = M @ np.stack([x, y, np.cross(x, y)], 1)
    return M * FACE_HEIGHT / np.linalg.norm(M[10] - M[152])


def triangles():
    """Triângulos da malha do rosto. Usa a topologia oficial e fecha a testa pela vizinhança."""
    from mediapipe.tasks.python.vision import FaceLandmarksConnections as C
    edges = {tuple(sorted((c.start, c.end))) for c in C.FACE_LANDMARKS_TESSELATION if max(c.start, c.end) < 468}
    nb = {}
    for a, b in edges:
        nb.setdefault(a, set()).add(b); nb.setdefault(b, set()).add(a)
    return np.array(sorted({tuple(sorted((a, b, c))) for a, b in edges for c in nb[a] & nb[b]}))


def oriented(tri, X):
    """Todos os triângulos com a normal para fora (rosto olha para -Z)."""
    tri = tri.copy()
    N = np.cross(X[tri[:, 1]] - X[tri[:, 0]], X[tri[:, 2]] - X[tri[:, 0]])
    out = X[tri].mean(1) - (X.mean(0) + [0, 0, .08])
    f = (N * out).sum(1) < 0
    tri[f] = tri[f][:, [0, 2, 1]]
    return tri


def hit(origin, rays, V, tri):
    """Encontro de raios com a malha: ponto, normal e índice (nan fora da malha)."""
    a, b, c = V[tri[:, 0]], V[tri[:, 1]], V[tri[:, 2]]
    e1, e2 = b - a, c - a
    out = np.full((len(rays), 3), np.nan)
    nor = np.full((len(rays), 3), np.nan)
    for i, d in enumerate(rays):
        p = np.cross(d, e2)
        det = (e1 * p).sum(1)
        s = origin - a
        with np.errstate(all="ignore"):
            u = (s * p).sum(1) / det
            q = np.cross(s, e1)
            v = (q @ d) / det
            t = (e2 * q).sum(1) / det
        live = (abs(det) > 1e-14) & np.isfinite(u) & np.isfinite(v) & np.isfinite(t)
        ok = np.zeros(len(det), bool)
        ok[live] = (u[live] >= -1e-6) & (v[live] >= -1e-6) & (u[live] + v[live] <= 1 + 1e-6) & (t[live] > 1e-6)
        if ok.any():
            k = np.where(ok)[0][np.argmin(t[ok])]
            out[i] = origin + d * t[k]
            m = np.cross(e1[k], e2[k])
            nor[i] = m / np.linalg.norm(m)
    return out, nor


def first_pose(world, pixels, K, wide=10.):
    """Pose inicial. Pontos quase no mesmo lugar (alvo de poucos px) viram "não lido", não uma queda.

    Lente muito longa quase não dá perspectiva e a conta não fecha. Aí a câmera é virada para o alvo e
    trazida para perto, a pose sai dessa vista e volta à distância verdadeira.
    """
    def solve(p, K):
        try:
            good, rv, tv = cv2.solvePnP(world, p, K, None, flags=cv2.SOLVEPNP_SQPNP)
        except cv2.error:
            return False, None, None
        return bool(good and np.isfinite(rv).all() and np.isfinite(tv).all()), rv, tv
    good, rv, tv = solve(pixels, K)
    size = np.ptp(pixels, axis=0).max()
    near = wide * size / K[0, 0]
    if good and tv.ravel()[2] > 0 or size < 1 or near > 1:
        return good, rv, tv
    a = np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(K).T
    z = a.mean(0) / np.linalg.norm(a.mean(0))
    x = np.cross([0, 1., 0], z)
    x /= np.linalg.norm(x)
    turn = np.stack([x, np.cross(z, x), z])
    a = a @ turn.T
    good, rv, tv = solve(a[:, :2] / a[:, 2:] / near, np.eye(3))
    if not good or tv.ravel()[2] <= 0:
        return False, None, None
    tv = tv.ravel() / [1, 1, near]
    return True, cv2.Rodrigues(turn.T @ cv2.Rodrigues(rv)[0])[0], (turn.T @ tv)[:, None]


def anatomy_gaps(points, known, cuts, *, limit=3):
    """A short prediction needs two locally consistent reads of the same lane on each side."""
    known = np.asarray(known, bool)
    points = np.asarray(points, float)
    n = len(known)
    stops = set(cuts)
    shot = np.searchsorted(sorted(stops), np.arange(n), side="right")
    supported, events = known.copy(), []
    finite = np.isfinite(points).all((1, 2))
    bounds = np.flatnonzero(np.diff(np.r_[False, ~known, False]))
    for a, b in zip(bounds[::2], bounds[1::2]):
        if a == 0 or b == n:
            continue
        if shot[a - 1] != shot[b]:
            state = "corte"
        elif b - a > limit:
            state = "sem_evidencia"
        else:
            around = np.array([a - 2, a - 1, b, b + 1])
            if (around[0] < 0 or around[-1] >= n or not known[around].all()
                    or not finite[around].all() or shot[around[0]] != shot[around[-1]]):
                state = "sem_evidencia"
            else:
                landmarks = points[around]
                centers = landmarks.mean(1)
                width = np.ptp(landmarks, axis=1).max(1)
                travel = centers[2] - centers[1]
                advance = (b - a + 1) * np.array([centers[1] - centers[0], centers[3] - centers[2]])
                difference = np.linalg.norm(travel - advance, axis=1).max()
                normalized = (landmarks - centers[:, None]) / np.maximum(width[:, None, None], 1e-6)
                shape_change = np.median(np.linalg.norm(normalized[2] - normalized[1], axis=1))
                stable = (width.min() > 0 and width.max() <= 1.4 * width.min()
                          and difference <= .35 * width.min() and shape_change <= .18)
                state = "estimada" if stable else "ambigua"
        events.append(dict(perda=int(a), retorno=int(b), estado=state))
        if state == "estimada":
            supported[a:b] = True
        else:
            stops.update((int(a), int(b)))
    return supported, sorted(stops), events


def anatomy_state(states, known, supported):
    """An interpolated analytical pose is never a landmark observation."""
    return [value if seen else "estimada" if allowed else "ausente"
            for value, seen, allowed in zip(states, known, supported)]


def hand_evidence_state(states, detected, supported, valid_pose, support):
    """A generic hand detection alone does not verify the textured 3D result."""
    state = ["detectada" if value == "medida" and (not pose or count < 3) else value
             for value, pose, count in zip(states, valid_pose, support)]
    return anatomy_state(state, detected, supported)


def solve_face(D, lens, *, recovery="off"):
    L = D["face"]
    ok = np.isfinite(L[:, 0, 0])
    n = len(L)
    # Rosto lido num quadro avulso costuma ser a nuca ou uma sombra: só vale com outras leituras em volta.
    near = np.convolve(ok, np.ones(13), "same")[:n] if n >= 13 else np.full(n, 99.)
    ok &= near >= 4
    if ok.sum() < 3:
        return None
    # Troca de pessoa ou volta depois de sumir: não liga o movimento de um lado ao outro.
    real, lens = lens, copy(lens)
    idx = np.where(ok)[0]
    mid, tall = L[idx, :, :2].mean(1), np.ptp(L[idx, :, 1], axis=1)
    jump = (np.linalg.norm(np.diff(mid, axis=0), axis=1) > .8 * tall[1:]) | (abs(np.diff(np.log(tall))) > .5) | (np.diff(idx) > 12)
    lens.cuts = sorted({*lens.cuts, *map(int, idx[1:][jump])})
    away = nearest_frame(n, idx)[0]
    S = face_shape(L)
    tri = oriented(triangles(), S)
    R, t = np.zeros((n, 3, 3)), np.zeros((n, 3))
    for i in np.where(ok)[0]:
        good, rv, tv = first_pose(S[STABLE], L[i, STABLE, :2].astype(float), lens.K)
        if not good or tv[2] <= 0:
            ok[i] = False
            continue
        R[i], t[i] = cv2.Rodrigues(rv)[0], tv.ravel()
    if ok.sum() < 3:
        return None
    idx = np.where(ok)[0]
    if recovery != "off":
        supported, stops, reentry = anatomy_gaps(L[:, STABLE, :2], ok, real.cuts)
        lens.cuts = sorted(set(lens.cuts).union(stops))
    for i in np.where(~ok)[0]:
        j = idx[np.argmin(abs(idx - i))]
        R[i], t[i] = R[j], t[j]
    # Pose inicial só com a malha, depois a textura da pele entra como medição fina.
    lm = np.where(ok[None, :, None], L[:, STABLE, :2].transpose(1, 0, 2), np.nan).astype(float)
    ease = agility(R, t, ok, lens.f)
    R, t, _, _ = rigid_bundle(lens, R, t, S[STABLE], lm, np.full(len(STABLE), .3), free=False, cut=4, ease=ease)
    k = D["cls"] == ROSTO
    obs, seed = D["tracks"][k].astype(float), D["seed"][k]
    obs[:, away > 6] = np.nan   # longe de qualquer detecção, a textura pode ser de outra coisa
    if recovery != "off":
        obs[:, ~supported] = np.nan
    X = np.full((len(obs), 3), np.nan)
    for s in np.unique(seed):
        j = np.where(seed == s)[0]
        p, _ = hit(np.zeros(3), lens.ray(obs[j, s]), S @ R[s].T + t[s], tri)
        X[j] = (p - t[s]) @ R[s]
    move = np.concatenate([S[MOUTH_EYES["eyes"][:4]].mean(0)[None], S[MOUTH_EYES["eyes"][4:]].mean(0)[None],
                           S[MOUTH_EYES["mouth"]].mean(0)[None]])
    far = (np.linalg.norm(X[:, None] - move, axis=-1) > [.022, .022, .034]).all(1)
    good = np.isfinite(X[:, 0]) & far
    X, obs = X[good], obs[good]
    allX = np.r_[X, S[STABLE]]
    allO = np.concatenate([obs, lm])
    # Com pouca textura (virada, borrão, sombra) a malha volta a mandar.
    firm = .02 + .3 * np.clip(1 - np.isfinite(obs[..., 0]).sum(0) / 25, 0, 1)
    w = np.r_[np.ones((len(X), n)), np.tile(firm, (len(STABLE), 1))]
    R, t, Y, d = rigid_bundle(lens, R, t, allX, allO, w, ease=ease)
    state, err, good = quality(d[:len(X)]) if len(X) else quality(d)
    mesh = np.nanmedian(np.where(ok, d[len(X):], 1e9), 0)
    for i in np.flatnonzero(ok):
        if state[i] == "estimada" and mesh[i] < .03 * np.ptp(L[i, :, 1]):
            state[i], err[i] = "detectada", round(float(mesh[i]), 3)
    state = real.absent(["estimada" if away[i] > 6 else v for i, v in enumerate(state)], ok)
    out = dict(tipo="rosto", R=R, t=t, vertices=S, faces=tri, estado=state, erro_px=err, pontos=good,
               obs=obs, X=Y[:len(X)], d=d[:len(X)])
    if recovery != "off":
        out["estado"] = anatomy_state(state, ok, supported)
        out["reentradas_anatomia"] = reentry
        out["erro_px"] = [error if detected else None for error, detected in zip(err, ok)]
    return out


def _acceleration_rows(n, cuts):
    valid = np.ones(max(0, n-2))
    for c in cuts:
        valid[max(0, c-2):max(0, c)] = 0
    return valid


def _bands(diagonal, acceleration):
    """Três diagonais inferiores da penalidade de segunda diferença."""
    A = np.zeros((3, len(diagonal)))
    A[0] = diagonal + 1e-9
    A[0, :-2] += acceleration
    A[0, 1:-1] += 4 * acceleration
    A[0, 2:] += acceleration
    A[1, :-2] = -2 * acceleration
    A[1, 1:-1] -= 2 * acceleration
    A[2, :-2] = acceleration
    return A


def fuse_path(det, flow, sigma_det, sigma_flow=.35, sigma_acc=3., cuts=()):
    """Une posição detectada e movimento da textura em uma trajetória só (ida e volta)."""
    n = len(det)
    seen, fs = np.isfinite(det[:, 0]), np.isfinite(flow[:, 0])
    x = np.stack([np.interp(np.arange(n), np.where(seen)[0], det[seen, a]) for a in (0, 1)], 1)
    # Cada linha depende só dos dois vizinhos. Faixas inferiores de A,
    # sem montar matrizes densas de diferenças ou multiplicá-las.
    valid = _acceleration_rows(n, cuts)
    pos, motion = np.nan_to_num(det), np.nan_to_num(flow)
    scale = 8.
    for it in range(20):
        scale = max(1., scale * .8)
        wd = seen / (sigma_det**2 * (1 + (np.linalg.norm(x - pos, axis=1) / (sigma_det * scale))**2))
        res = np.linalg.norm(np.diff(x, axis=0) - motion, axis=1)
        wf = fs / (sigma_flow**2 * (1 + (res / (4 * scale * sigma_flow))**2))
        wa = valid / (sigma_acc**2 * (1 + (np.linalg.norm(np.diff(x, n=2, axis=0), axis=1) / (3 * sigma_acc))**2))
        A = _bands(wd, wa)
        A[0, :-1] += wf
        A[0, 1:] += wf
        A[1, :-1] -= wf
        rhs = wd[:, None] * pos
        force = wf[:, None] * motion
        rhs[:-1] -= force
        rhs[1:] += force
        x = solveh_banded(A, rhs, lower=True, check_finite=False)
    return x


def local_flow(T, path, radius, many=12):
    """Movimento da textura em volta de uma trajetória, quadro a quadro."""
    n = len(path)
    flow, count = np.full((n - 1, 2), np.nan), np.zeros(n, int)
    for i in range(n - 1):
        q = T[:, i]
        k = np.where(np.isfinite(q[:, 0]) & np.isfinite(T[:, i + 1, 0]))[0]
        dist = np.linalg.norm(q[k] - path[i], axis=1)
        o = np.argsort(dist)[:many]
        k = k[o[dist[o] < radius]]
        count[i] = len(k)
        if len(k) >= 3:
            flow[i] = np.median(T[k, i + 1] - T[k, i], 0)
    count[-1] = count[-2] if n > 1 else 0
    return flow, count


FINGERS = np.arange(5, 21).reshape(4, 4)


def whole_flow(P, T, size):
    """Movimento da mão inteira (semelhança), para quando a ponta borra e perde textura."""
    m = len(P)
    F = np.full((m - 1, 2, 3), np.nan)
    mid = np.stack([np.interp(np.arange(m), np.where(np.isfinite(P[:, 0, 0]))[0], P[np.isfinite(P[:, 0, 0])].mean(1)[:, a]) for a in (0, 1)], 1)
    for i in range(m - 1):
        q = T[:, i]
        k = np.isfinite(q[:, 0]) & np.isfinite(T[:, i + 1, 0]) & (np.linalg.norm(np.nan_to_num(q) - mid[i], axis=1) < .8 * size)
        a, b = T[k, i], T[k, i + 1]
        if len(a) < 8 and np.isfinite(P[i, 0, 0]) and np.isfinite(P[i + 1, 0, 0]):
            a, b = P[i, :6], P[i + 1, :6]    # punho, polegar e base: os pontos mais estáveis
        if len(a) >= 5:
            A, _ = cv2.estimateAffinePartial2D(a.astype(np.float32), b.astype(np.float32), ransacReprojThreshold=.03 * size)
            if A is not None:
                F[i] = A
    return F


def fix_fingers(P, W, T, size, cuts=()):
    """O detector troca dedos entre quadros. Escolhe a ordem que segue a textura no trecho todo."""
    ok = np.where(np.isfinite(P[:, 0, 0]))[0]
    perms = list(permutations(range(4)))
    idx = np.array(perms)
    price = .03 * (idx != np.arange(4)).sum(1)
    cost, back = price.copy(), []
    for a, b in zip(ok[:-1], ok[1:]):
        q = P[a, FINGERS].reshape(-1, 2).copy()
        for i in range(a, b):
            k = np.isfinite(T[:, i, 0]) & np.isfinite(T[:, i + 1, 0])
            if k.sum() >= 3:
                o, m = T[k, i], T[k, i + 1] - T[k, i]
                near = np.argsort(np.linalg.norm(o[None] - q[:, None], axis=-1), 1)[:, :8]
                q += np.median(m[near], 1)
        q = q.reshape(4, 4, 2)
        d = np.linalg.norm(q[:, None] - P[b, FINGERS][None], axis=-1) / size
        C = np.minimum(d, .2).sum(-1)
        if any(a < c <= b for c in cuts):
            C = C * 0
        M = C[idx[:, None, :], idx[None, :, :]].sum(-1) + cost[:, None]
        back.append(M.argmin(0))
        cost = M.min(0) + price
    k, path = int(cost.argmin()), []
    for b in back[::-1]:
        path.append(k); k = int(b[k])
    path = [k] + path[::-1]
    P, W = P.copy(), W.copy()
    changed = 0
    for i, k in zip(ok, path):
        src = FINGERS[idx[k]].ravel()
        P[i, 5:], W[i, 5:] = P[i, src], W[i, src]
        changed += int(k != 0)
    return P, W, changed


def smooth_robust(z, seen, sigma, cuts=()):
    n = len(z)
    x = np.interp(np.arange(n), np.where(seen)[0], z[seen])
    D = _bands(np.zeros(n), _acceleration_rows(n, cuts) / sigma**2)
    values = np.where(seen, z, 0)
    s = max(1.4826 * np.median(abs(np.diff(z[seen]))), 1e-4) if seen.sum() > 2 else 1e-3
    for _ in range(10):
        w = seen / (s**2 + (x - values)**2)
        A = D.copy()
        A[0] += w
        x = solveh_banded(A, w * values, lower=True, check_finite=False)
    return x


def solve_hands(D, lens, *, recovery="off"):
    """Uma solução por mão e por plano: depois de um corte é outra mão."""
    out = []
    g = lens.shots(int(D["n"]))
    for a in range(len(D["hands"])):
        for v in np.unique(g):
            h = solve_hand(D, lens, a, g == v, recovery=recovery)
            if h:
                out.append(h)
    return out


def hand_misfit(joints, world, lens):
    """Quanto os pontos 2D fogem da mão 3D da detecção, em pixels."""
    good, rv, tv = first_pose(world, joints, lens.K)
    if not good:
        return np.inf
    return np.median(np.linalg.norm(lens.project(world @ cv2.Rodrigues(rv)[0].T + tv.ravel()) - joints, axis=1))


def solve_hand(D, lens, a, inside, *, recovery="off"):
    P, W = D["hands"][a].astype(float), D["hands_world"][a].astype(float)
    P[~inside] = np.nan
    ok = np.isfinite(P[:, 0, 0])
    if ok.sum() < 3:
        return None
    lo, hi = np.where(ok)[0][[0, -1]]
    span = slice(lo, hi + 1)
    P, W, ok = P[span], W[span], ok[span]
    m = len(P)
    size = np.nanmedian(np.ptp(P[ok], axis=1).max(1))
    T = D["tracks"][D["cls"] == MAO][:, span].astype(float)
    cuts = [c - lo for c in lens.cuts if lo < c <= hi]
    if recovery != "off":
        palm = [0, 5, 9, 13, 17]
        supported, cuts, reentry = anatomy_gaps(P[:, palm], ok, cuts)
        T[:, ~supported] = np.nan
        for event in reentry:
            event["perda"] += int(lo)
            event["retorno"] += int(lo)
    raw, rawW = P, W
    P, W, changed = fix_fingers(P, W, T, size, cuts)
    joints, support = np.zeros((m, 21, 2)), np.zeros((m, 21))
    filled = np.stack([np.interp(np.arange(m), np.where(ok)[0], P[ok].reshape(ok.sum(), -1)[:, c])
                       for c in range(42)], 1).reshape(m, 21, 2)
    whole = whole_flow(P, T, size)
    for j in range(21):
        path = cv2.blur(filled[:, j], (1, 5))
        for _ in range(3):   # cada volta procura textura em torno da trajetória já corrigida
            flow, support[:, j] = local_flow(T, path, .14 * size)
            miss = ~np.isfinite(flow[:, 0])
            flow[miss] = (np.einsum("tij,tj->ti", whole[..., :2], path[:-1]) + whole[..., 2] - path[:-1])[miss]
            path = fuse_path(P[:, j], flow, .02 * size, cuts=cuts)
        joints[:, j] = path
    # Conferência por quadro. A detecção erra dedos, mas raramente a palma: se punho e nós dos
    # dedos concordam com ela, vale a textura; se fogem, a textura escorregou e vale a detecção.
    det_cuts = cuts if recovery != "off" else ()
    det = np.stack([fuse_path(raw[:, j], np.full((m - 1, 2), np.nan), .02 * size, sigma_acc=.05 * size, cuts=det_cuts)
                    for j in range(21)], 1)
    palm, bent = np.full(m, np.nan), np.full(m, np.nan)
    for i in np.where(ok)[0]:
        palm[i] = np.linalg.norm(joints[i] - raw[i], axis=-1)[[0, 1, 2, 5, 9, 13, 17]].max() / size
        bent[i] = min(hand_misfit(joints[i], w[i], lens) for w in (rawW, W)) / size
    palm, bent = (np.interp(np.arange(m), np.where(ok)[0], x[ok]) for x in (palm, bent))
    alone = np.clip(np.maximum((palm - .15) / .08, (bent - .2) / .06), 0, 1)
    alone = cv2.blur(cv2.dilate(alone[:, None], np.ones((3, 1))), (1, 3)).ravel()
    joints = (1 - alone[:, None, None]) * joints + alone[:, None, None] * det
    W = np.where(alone[:, None, None] > .5, rawW, W)
    depth = np.full((m, 21), np.nan)
    for i in np.where(ok)[0]:
        s = W[i] - W[i, 0]
        s *= PALM / max(np.linalg.norm(s[9]), 1e-6)
        good, rv, tv = first_pose(s, joints[i], lens.K)
        if good and tv[2, 0] > .02:
            depth[i] = (s @ cv2.Rodrigues(rv)[0].T + tv.ravel())[:, 2]
    seen = np.isfinite(depth[:, 0])
    if seen.sum() < 3:
        return None
    zc = smooth_robust(np.nan_to_num(depth.mean(1)), seen, .004, cuts)
    rel = np.stack([smooth_robust(np.nan_to_num(depth[:, j] - depth.mean(1)), seen, .004, cuts) for j in range(21)], 1)
    P3 = lens.ray(joints) * (zc[:, None] + rel)[..., None]
    # medida: IA e textura concordam. detectada: só a IA, sem confirmação. estimada: nenhuma das duas.
    speed = np.r_[0, np.linalg.norm(np.diff(joints.mean(1), axis=0), axis=1)] / size
    fast = np.convolve(speed > .06, np.ones(3), "same")[:m] > 0
    state = [("detectada" if fast[i] or alone[i] > .3 else "medida") if ok[i] else
             "textura" if support[i].mean() >= 3 and not fast[i] and alone[i] < .3 else "estimada" for i in range(m)]
    out = dict(tipo="mao", inicio=int(lo), pontos3d=P3, pontos2d=joints, estado=state, fator=1.,
               trocas_corrigidas=changed)
    if recovery != "off":
        out["estado"] = hand_evidence_state(state, ok, supported, seen, support.mean(1))
        out["reentradas_anatomia"] = reentry
    return out



def bridge_object(points, seen, way, shots):
    """Match both ends of an occlusion relative to the visible object's motion."""
    out = points.copy()
    for shot in np.unique(shots):
        t = np.flatnonzero(shots == shot)
        f = t[seen[t]]
        if not len(f):
            out[t] = 0
            continue
        gap = t[~seen[t]]
        for axis in range(3):
            out[gap, axis] = way[gap, axis] + np.interp(
                gap, f, points[f, axis] - way[f, axis])
    return out


def solve_camera(D, lens, hold=None, start=None, ease=(.02, .0004), rounds=12, *, adaptive=True):
    """Rotação e zoom da câmera pelo cenário. Sem inventar deslocamento.

    start: (R, zoom) por quadro de onde a conta parte. ease: tranco tolerado por quadro, em graus e em log do zoom.
    """
    k = D["cls"] == FUNDO
    O = D["tracks"][k].astype(float)
    n = O.shape[1]
    seen = np.isfinite(O[..., 0])
    if hold is not None:
        seen &= ~hold[k]
    if (seen.sum(0) >= 8).mean() < .6:
        return None
    r, z = np.zeros((n, 3)), np.zeros(n)

    steps = np.zeros(n)
    # Encadeia uma semente por quadros vizinhos, depois ajusta todos juntos.
    if start is not None:
        r, z = np.stack([rvec(a) for a in start[0]]), np.log(start[1])
    for i in range(1, n):
        if start is not None and abs(z[i]-z[i-1]) < .09:
            continue
        c = seen[:, i] & seen[:, i - 1]
        if c.sum() < 8:
            if start is None:
                r[i], z[i] = r[i - 1], z[i - 1]
            continue
        A, inl = cv2.estimateAffinePartial2D(O[c, i - 1], O[c, i], ransacReprojThreshold=1.5)
        if A is None or not np.isfinite(A).all() or np.hypot(A[0, 0], A[1, 0]) < 1e-6:
            if start is None:
                r[i], z[i] = r[i - 1], z[i - 1]
            continue
        ctr = A @ np.r_[lens.c, 1] - lens.c
        # Preserve only well-supported, centred scale jumps in the temporal prior.
        jump = np.log(np.hypot(A[0, 0], A[1, 0]))
        if (.11 < abs(jump) < .92 and i not in lens.cuts and inl is not None
                and inl.sum() >= 20 and inl.mean() >= .85
                and np.linalg.norm(ctr) < .03 * min(lens.c) and abs(A[1, 0]) < .02):
            support = O[c, i-1][inl.ravel().astype(bool)]
            if np.all(np.ptp(support, axis=0) > .65 * lens.c):
                steps[i] = jump
        if start is not None:
            continue
        r[i] = r[i - 1] + [-ctr[1] / lens.f, ctr[0] / lens.f, np.arctan2(A[1, 0], A[0, 0])]
        z[i] = z[i - 1] + np.log(np.hypot(A[0, 0], A[1, 0]))
    steps = np.cumsum(steps)
    sig = np.r_[[np.radians(ease[0])] * 3, ease[1]]
    # Só as observações presentes entram no ajuste. Em tomadas com cortes,
    # a grande maioria da matriz ponto x tempo é vazia.
    p, t = np.where(seen)
    xy = O[p, t] - lens.c
    def sums(index, a, count):
        return np.stack([np.bincount(index, v, minlength=count) for v in a.T], 1)

    stable, last_cost = 0, None
    simple = adaptive and rounds==12 and not len(lens.cuts) and np.min(seen.sum(0))>=24
    for it in range(rounds):
        R, f = rodrigues(r), lens.f * np.exp(z)
        q = np.column_stack((xy / f[t, None], np.ones(len(t))))
        q /= np.linalg.norm(q, axis=-1, keepdims=True)
        back = np.einsum("kji,kj->ki", R[t], q)
        wm = np.ones(len(t))
        for _ in range(3):
            m = sums(p, wm[:, None] * back, len(O))
            m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-12
            delta = back - m[p]
            wm = 1 / (1 + np.einsum("ki,ki->k", delta, delta) * lens.f**2)
        P = np.einsum("kij,kj->ki", R[t], m[p])
        F = f[t] / P[:, 2]
        uv = P[:, :2] * F[:, None]
        e = uv - xy
        d2 = np.einsum("ki,ki->k", e, e)
        w = 1 / (1 + d2 / (4 if it < 4 else 1.2)**2)
        u, v = uv.T
        # Jacobiano analítico de rotação e zoom, apenas triângulo superior.
        gu = np.stack((-u*v/f[t], f[t]+u*u/f[t], -v, u))
        gv = np.stack((-f[t]-v*v/f[t], u*v/f[t], u, v))
        H = np.empty((n, 4, 4))
        g = np.empty((n, 4))
        for a in range(4):
            g[:, a] = np.bincount(t, w*(gu[a]*e[:, 0]+gv[a]*e[:, 1]), minlength=n)
            for b in range(a, 4):
                H[:, a, b] = H[:, b, a] = np.bincount(t, w*(gu[a]*gu[b]+gv[a]*gv[b]), minlength=n)
        x = np.c_[r, z - steps]
        dx = solve_time(H, g, x, sig, lens.cuts)
        r, z = r + dx[:, :3], z + dx[:, 3]
        # Wait for the final robust weights. Never skip observations or whole frames.
        if simple and it>=4:
            step = np.max(np.linalg.norm(dx,axis=1)*(f+np.linalg.norm(lens.c)))
            cost = np.mean(np.minimum(d2,4.))
            settled = (last_cost is not None and cost<.55 and abs(cost-last_cost)<1e-5 and step<.001)
            stable = stable+1 if settled else 0
            last_cost = cost
            if stable>=2:
                break
    d = np.full(seen.shape, np.nan)
    d[p, t] = np.sqrt(d2)
    state, err, good = quality(d)
    out = dict(tipo="camera", R=rodrigues(r), zoom=np.exp(z - z[0]), estado=state, erro_px=err, pontos=good,
               d=np.where(seen, d, np.nan))
    if hold is not None:
        with np.errstate(all="ignore"):
            pi, ti = np.where(hold[k])
            P = np.einsum("kij,kj->ki", R[ti], m[pi])
            out["guardado"] = np.linalg.norm(P[:, :2] / P[:, 2:] * f[ti, None] + lens.c - O[pi, ti], axis=-1)
    return out


def follow_region(O, frame, corners, limit=3.):
    """Leva uma região pelo trecho todo e recolhe os pontos que nascem dentro dela no caminho.

    Devolve a semelhança por quadro (2x3, a partir do quadro marcado) e quais pontos entraram.
    Assim a região sobrevive quando os primeiros pontos somem ou há troca de zoom.
    """
    n = O.shape[1]
    A = np.repeat(np.eye(2, 3)[None], n, 0)
    seen = np.isfinite(O[..., 0])
    member, held = np.zeros(len(O), bool), np.zeros(n, bool)
    box = np.asarray(corners, float)

    def within(i):
        q = np.nan_to_num(O[:, i])
        inv = cv2.invertAffineTransform(A[i])
        p = q @ inv[:, :2].T + inv[:, 2]
        return seen[:, i] & (p >= box.min(0)).all(1) & (p <= box.max(0)).all(1)
    member |= within(frame)
    held[frame] = True
    for step in (1, -1):
        for i in range(frame + step, n if step == 1 else -1, step):
            j = i - step
            k = within(j) & seen[:, i]
            A[i] = A[j]
            if k.sum() < 5:
                continue
            M, inl = cv2.estimateAffinePartial2D(O[k, j], O[k, i], ransacReprojThreshold=limit)
            if M is None or not .5 < np.hypot(M[0, 0], M[1, 0]) < 2:
                continue
            A[i] = np.c_[M[:, :2] @ A[j][:, :2], M[:, :2] @ A[j][:, 2] + M[:, 2]]
            held[i] = True
            new = np.where(k)[0][inl[:, 0] > 0]
            member[new] = True
    return A, member, held


def region_seed(lens, O, A, center, z):
    """Poses e pontos 3D iniciais, coerentes entre si, a partir da região seguida em 2D."""
    n = O.shape[1]
    s = np.maximum(np.hypot(A[:, 0, 0], A[:, 1, 0]), .05)
    c = lens.ray(np.asarray(center, float)[None])[0] * z
    t = lens.ray(A @ np.r_[center, 1]) * (z / s)[:, None]
    R = rodrigues(np.c_[np.zeros((n, 2)), np.arctan2(A[:, 1, 0], A[:, 0, 0])])
    first = np.isfinite(O[..., 0]).argmax(1)
    q = O[np.arange(len(O)), first]
    P = lens.ray(q) * t[first, 2][:, None]
    X = np.einsum("pji,pj->pi", R[first], P - t[first])
    return R, t, X, c


def solve_surface(D, lens, frame, box, depth=None, *, evidence=None):
    """Superfície ou objeto livre marcado por um retângulo em um quadro."""
    x, y, w, h = box
    O = D["tracks"].astype(float)
    corners2d = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float)
    if evidence is None:
        q = O[:, frame]
        k = np.isfinite(q[:, 0]) & (q >= [x, y]).all(1) & (q <= [x + w, y + h]).all(1)
        if k.sum() < 8:
            raise ValueError(f"Só {int(k.sum())} pontos na região marcada. Aumente o retângulo ou escolha outro quadro.")
        # Uma região fica em um só tipo de superfície, para o fundo não puxar a pele.
        O = O[D["cls"] == np.bincount(D["cls"][k]).argmax()]
        shots = lens.shots(O.shape[1])
        outside = shots != shots[frame]
        O[:, outside] = np.nan
        A, member, held = follow_region(O, frame, corners2d)
        O = O[member]
        if len(O) > 500:
            O = O[np.argsort(-np.isfinite(O[..., 0]).sum(1))[:500]]
    else:
        O = evidence.tracks.astype(float)
        n = O.shape[1]
        outside = lens.shots(n) != lens.shots(n)[frame]
        held = np.array([state != "ausente" for state in evidence.states])
        A = np.repeat(np.eye(2, 3)[None], n, 0)
        for f in np.flatnonzero(held):
            match = np.isfinite(O[:,f,0])
            if match.sum() >= 3:
                estimate, _ = cv2.estimateAffinePartial2D(O[match,frame], O[match,f], ransacReprojThreshold=3.)
                if estimate is not None:
                    A[f] = estimate
        if len(O) < 10:
            # Keep the user's actual rectangle as a nominal front-facing plane at the mark.
            z = depth or .6
            return dict(tipo="superficie", R=np.repeat(np.eye(3)[None],n,0), t=np.zeros((n,3)),
                        vertices=lens.ray(corners2d)*z, faces=np.array([[0,1,2],[0,2,3]]),
                        estado=evidence.states, estado_2d=evidence.states, erro_px=[None]*n, pontos=[0]*n, obs=O,
                        marca=dict(quadro=frame, caixa=[float(v) for v in box]), recuperacao=evidence.report)
    z = depth or .6
    R, t, X, c = region_seed(lens, O, A, [x + w / 2, y + h / 2], z)
    R, t, Y, d = rigid_bundle(lens, R, t, X, O, np.ones(len(X)), rounds=20, prior=.05 * z)
    state, err, good = quality(d)
    state = ["medida" if g >= 6 and m else "estimada" for g, m in zip(good, held)]
    for i in np.flatnonzero(outside):
        state[i] = "ausente"
    if evidence is not None:
        for i, verified in enumerate(evidence.states):
            if verified in ("marcada", "ausente"):
                state[i] = verified
            elif verified == "recuperada" and state[i] == "medida":
                state[i] = "recuperada"
    # O contorno nasce da marca: cada canto é o raio dela no plano que tem mais pontos.
    from areas_static import main_plane, on_plane
    P = Y @ R[frame].T + t[frame]
    uv = lens.project(P)
    near = (P[:, 2] > 0) & (uv >= corners2d[0]).all(1) & (uv <= corners2d[2]).all(1)
    P = P[near] if near.sum() >= 6 else P
    plane = main_plane(P, .02 * float(np.median(P[:, 2])))
    if plane is not None and plane[2] < .5:
        plane = None
    corners, _ = on_plane(np.zeros(3), lens.ray(corners2d), plane, P[:, 2])
    corners = (corners - t[frame]) @ R[frame]
    return dict(tipo="superficie", R=R, t=t, vertices=corners, faces=np.array([[0, 1, 2], [0, 2, 3]]),
                estado=state, erro_px=err, pontos=good, obs=O, X=Y, d=d,
                marca=dict(quadro=int(frame), caixa=[float(v) for v in box]),
                **({"recuperacao": evidence.report, "estado_2d": evidence.states} if evidence is not None else {}))


def link_hands(face, hands, lens, fps):
    """Interação: quando a ponta do dedo para sobre a pele, a mão assume a distância do rosto."""
    for h in hands:
        a, m = h["inicio"], len(h["pontos3d"])
        best = None
        V = [face["vertices"] @ face["R"][a + i].T + face["t"][a + i] for i in range(m)]
        hull = [cv2.convexHull(lens.project(v).astype(np.float32)) for v in V]
        hh = np.array([np.linalg.norm(lens.project(v[[10, 152]])[0] - lens.project(v[[10, 152]])[1]) for v in V])
        for j in (8, 4, 12):
            tip = h["pontos2d"][:, j]
            P = h["pontos3d"][:, j]
            inside = np.array([cv2.pointPolygonTest(hull[i], tuple(map(float, tip[i])), True) for i in range(m)]) > -.10 * hh
            rel = tip - lens.project(face["t"][a:a + m])
            speed = np.r_[0, np.linalg.norm(np.diff(rel, axis=0), axis=1)] / hh * fps
            usable = np.array([v not in ("ausente", "estimada") for v in face["estado"][a:a+m]])
            usable &= np.array([v not in ("ausente", "estimada") for v in h["estado"]])
            on = inside & (speed < .35) & usable
            if on.sum() >= 5 and (best is None or on.sum() > best[1].sum()):
                skin = np.array([np.median(np.sort(v[:, 2])[:80]) if not o else
                                 v[np.argmin(np.linalg.norm(lens.project(v) - tip[i], axis=1)), 2]
                                 for i, (v, o) in enumerate(zip(V, on))])
                best = (j, on, np.median(skin[on] / P[on, 2]))
        if best and .5 < best[2] < 2:
            h["fator"] = float(best[2])
            h["pontos3d"] = h["pontos3d"] * best[2]
            h["contato"] = dict(ponta=best[0], quadros=(np.where(best[1])[0] + a).tolist(), origem="inferido")


def solve_point(D, lens, anchors, face=None, *, evidence=None):
    """Um ponto escolhido no olho (ponta do dedo, pinta, objeto pequeno) seguido no trecho inteiro.

    anchors: [(quadro, x, y)]. Um basta; outros corrigem trechos difíceis. A posição marcada manda.
    """
    n = int(D["n"])
    side = float(max(D["size"]))
    det = np.full((n, 2), np.nan)
    for f, x, y in anchors:
        det[int(f)] = x, y
    f0 = int(anchors[0][0])
    if evidence is None:
        T = D["tracks"].astype(float)
        d = np.linalg.norm(T[:, f0] - det[f0], axis=1)
        near = np.argsort(np.where(np.isfinite(d), d, 1e9))[:7]
        near = near[np.isfinite(d[near]) & (d[near] < .06 * side)]
        cls = np.bincount(D["cls"][near]).argmax() if len(near) else -1   # não mistura o dedo com a pele atrás dele
        T = T[D["cls"] == cls]
        path = np.full((n, 2), np.nan)
        seeds = sorted(int(a[0]) for a in anchors)
        path[:] = det[f0]
        count = np.zeros(n, int)
        # Semente encadeada a partir da âncora, depois ajuste global de ida e volta.
        for step in (1, -1):
            for i in range(f0 + step, n if step == 1 else -1, step):
                q = T[:, i - step]
                k = np.where(np.isfinite(q[:, 0]) & np.isfinite(T[:, i, 0]))[0]
                e = np.linalg.norm(q[k] - path[i - step], axis=1)
                o = np.argsort(e)[:10]
                k = k[o[e[o] < .06 * side]]
                path[i] = path[i - step] + (np.median(T[k, i] - q[k], 0) if len(k) >= 3 else 0)
        for _ in range(2):
            flow, count = local_flow(T, path, .06 * side, 10)
            path = fuse_path(det, flow, .5, cuts=lens.cuts)
        path[seeds] = det[seeds]
        if not len(T):
            path = np.stack([np.interp(np.arange(n),seeds,det[seeds,j]) for j in (0,1)],1)
        state = ["marcada" if i in seeds else "textura" if count[i] >= 3 else "estimada" for i in range(n)]
        state = lens.absent(state, np.isfinite(det[:,0]))
    else:
        path, state = evidence.position, evidence.states
    P3, touch = np.zeros((n, 3)), np.zeros(n, bool)
    normal = np.tile([0., 0., -1.], (n, 1))
    z = np.full(n, np.nan)
    if face:
        hh = np.linalg.norm(np.diff(lens.project(face["vertices"][[10, 152]] @ face["R"][f0].T + face["t"][f0]), axis=0))
        for i in np.flatnonzero(np.isfinite(path[:,0])):
            V = face["vertices"] @ face["R"][i].T + face["t"][i]
            p, m = hit(np.zeros(3), lens.ray(path[i][None]), V, face["faces"])
            e = np.linalg.norm(lens.project(V) - path[i], axis=1)
            if np.isfinite(p[0, 0]):
                z[i], normal[i], touch[i] = p[0, 2], m[0], True
            elif e.min() < .35 * hh:   # logo além da malha (couro cabeludo): continua a superfície
                z[i] = V[np.argsort(e)[:6], 2].mean()
    seen = np.isfinite(z)
    z = np.interp(np.arange(n), np.where(seen)[0], z[seen]) if seen.any() else np.full(n, .6)
    P3 = lens.ray(path) * z[:, None]
    if evidence is not None:
        P3[~np.isfinite(path[:, 0])] = np.nan
    return dict(tipo="ponto", pontos3d=P3, pontos2d=path, normal=normal, sobre_rosto=touch.tolist(), estado=state,
                **({"recuperacao": evidence.report} if evidence is not None else {}))


BODY_BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
              (24, 26), (26, 28), (27, 31), (28, 32), (0, 11), (0, 12)]


def steady_path(lens, R, t, X, op, ot, target, step, rounds=12):
    """Tira trancos de poucos quadros da posição da câmera.

    Com borrão e fundo distante, andar 20 cm para o lado e girar um pouco dão quase a mesma
    imagem, e a solução salta de um para o outro. Aqui os pontos ficam parados, o giro fica
    livre e a posição da câmera no mundo paga por aceleração que mão nenhuma produz.
    step: aceleração tolerada por quadro, na unidade de X.
    """
    m = len(R)
    R, C = R.copy(), -np.einsum("tji,tj->ti", R, t)
    sig = np.r_[[np.radians(1.)] * 3, [step] * 3]
    Q, cut = X[op], np.searchsorted(ot, np.arange(m + 1))
    for _ in range(rounds):
        P = np.einsum("kij,kj->ki", R[ot], Q - C[ot])
        z = np.maximum(P[:, 2], 1e-3)
        e = P[:, :2] / z[:, None] * lens.f + lens.c - target
        w = .25 * (P[:, 2] > 1e-3) / (1 + (e**2).sum(1) / 1.5**2)      # trilhas vizinhas erram juntas: valem menos
        J = np.zeros((len(z), 2, 3))
        J[:, 0, 0] = J[:, 1, 1] = lens.f / z
        J[:, :, 2] = -lens.f * P[:, :2] / z[:, None]**2
        G = np.concatenate([J @ -cross(P), -J @ R[ot]], 2)
        H, g = np.zeros((m, 6, 6)), np.zeros((m, 6))
        for f, (i, j) in enumerate(zip(cut, cut[1:])):
            a = (G[i:j] * w[i:j, None, None]).reshape(-1, 6)
            H[f], g[f] = a.T @ G[i:j].reshape(-1, 6), a.T @ e[i:j].ravel()
        x = np.c_[np.zeros((m, 3)), C]
        # O giro só entra pelo passo: penalizar o acumulado puniria uma virada verdadeira.
        dx = solve_time(H, g, x, sig)
        R, C = rodrigues(dx[:, :3]) @ R, C + dx[:, 3:]
        if np.abs(dx[:, 3:]).max() < .01 * step:
            break
    # O primeiro quadro continua sendo a origem.
    R0, C0 = R[0].copy(), C[0].copy()
    return R @ R0.T, -np.einsum("tij,tj->ti", R, C - C0), (X - C0) @ R0.T


class Gram:
    """Y Y' de uma matriz com um bloco (kinds x 3) para cada ponto visto em cada quadro, o resto zero.

    Os pontos entram na ordem em que aparecem: cada grupo só multiplica os quadros em que existe.
    Com placa NVIDIA a conta é feita nela, em 64 bits; se ela falhar, o processador continua.
    """
    def __init__(self, seen, kinds, ot, op, few=128):
        m = seen.shape[1]
        a, z = seen.argmax(1), m - seen[:, ::-1].argmax(1)
        order = np.lexsort((z, a))
        self.at, self.shape = (ot, np.argsort(order)[op]), (m, kinds, len(seen), 3)
        a, z = a[order], z[order]
        self.parts = [(slice(kinds * a[i:i + few].min(), kinds * z[i:i + few].max()), slice(3 * i, 3 * (i + few))) for i in range(0, len(a), few)]
        self.card = self.host = None
        try:
            import areas_host
            if areas_host.device() == "cuda" and len(seen) > 500:
                import torch
                self.card = torch.zeros(self.shape, dtype=torch.float64, device="cuda")
                self.at_card = [torch.as_tensor(i, device="cuda") for i in self.at]
        except Exception:
            self.card = None

    def __call__(self, B):
        if self.card is not None:
            try:
                import torch
                self.card.transpose(1, 2)[tuple(self.at_card)] = torch.as_tensor(np.ascontiguousarray(B), device="cuda")
                return self._sum(self.card, torch.zeros((self.shape[0] * self.shape[1],) * 2, dtype=torch.float64, device="cuda")).cpu().numpy()
            except Exception:       # sem memória ou placa desligada: segue no processador
                self.card = None
        if self.host is None:
            self.host = np.zeros(self.shape)
        self.host.swapaxes(1, 2)[self.at] = B
        return self._sum(self.host, np.zeros((self.shape[0] * self.shape[1],) * 2))

    def _sum(self, blocks, S):
        Y = blocks.reshape(len(S), -1)
        for f, p in self.parts:
            y = Y[f, p]
            S[f, f] += y @ y.T
        return S


def solve_firm(S, b):
    """S x = b para S simétrica e positiva; se não for, a conta geral."""
    from scipy.linalg import LinAlgError, cho_factor, cho_solve
    try:
        return cho_solve(cho_factor(S, lower=True, check_finite=False), b, check_finite=False)
    except LinAlgError:
        return np.linalg.solve(S, b)


def solve_travel(D, lens, depth, hold=None, rounds=22, zoom=False, start=None):
    """Câmera que anda: giro e deslocamento por quadro, com o cenário ajustado junto.

    zoom: resolve também a mudança da lente. Aproximar a câmera cresce mais o que está perto;
    zoom cresce tudo por igual, e é essa diferença que separa um do outro.
    start: solução anterior das mesmas trilhas, de onde a conta parte.
    """
    kinds = 6 + bool(zoom)
    k = D["cls"] == FUNDO
    O = D["tracks"][k].astype(float)
    n = O.shape[1]
    g = lens.shots(n)
    Rm, tm, zm = np.tile(np.eye(3), (n, 1, 1)), np.zeros((n, 3)), np.ones(n)
    if hold is not None:
        O[hold[k]] = np.nan
    dd = np.full(O.shape[:2], np.nan)
    travel = 0.
    done = np.zeros(n, bool)
    pts = np.full((len(O), 3), np.nan)
    for s in np.unique(g):
        fr = np.where(g == s)[0]
        ks = np.where(g[depth.f] == s)[0]
        if len(ks) < 2 or len(fr) < 8:
            continue
        kf = depth.f[ks]
        E = depth.E[ks].astype(float)
        E0R, E0t = E[0, :, :3], E[0, :, 3]
        R = E[:, :, :3] @ E0R.T
        t = E[:, :, 3] - np.einsum("tij,j->ti", R, E0t)
        r = np.stack([rvec(a) for a in R])
        i0 = lambda v: np.stack([np.interp(fr, kf, v[:, j]) for j in range(3)], 1)
        r = i0(r)
        t = i0(t)
        o = O[:, fr]
        seen = np.isfinite(o[..., 0])
        many = seen.sum(1)
        reach = np.where(many > 0, len(fr) - 1 - seen[:, ::-1].argmax(1) - seen.argmax(1), 0)
        use = (many >= 6) | ((many >= 3) & (reach >= 12))    # religada: poucas leituras, distantes entre si
        o, seen, idx = o[use], seen[use], np.where(use)[0]
        # Semente dos pontos: profundidade dos quadros-chave no espaço do primeiro.
        R0 = rodrigues(r)
        X = np.full((len(o), len(kf), 3), np.nan)
        for j, f in enumerate(kf):
            q = f - fr[0]
            v = seen[:, q] & (o[:, q] > 0).all(1) & (o[:, q] < lens.c * 2).all(1)
            if v.any():
                P = lens.ray(o[v, q]) * depth.raw(ks[j], o[v, q])[:, None]
                X[v, j] = (P - t[q]) @ R0[q]
        if start is not None and start.get("solto"):    # trilha que não passou por quadro-chave já traz um lugar
            X = np.concatenate([X, start["X"][idx][:, None] / depth.scale[ks[0]]], 1)
        have = np.isfinite(X[:, :, 0]).any(1)
        X, o, seen, idx = np.nanmedian(X[have], 1), o[have], seen[have], idx[have]
        if len(X) < 12:
            continue
        X0, m, zs = X.copy(), len(fr), np.median(X[:, 2])
        calm = np.ones((kinds, max(m - 2, 0)))      # quanto vale a suavidade em cada quadro
        A = [_accel(m, w=v) for v in calm]
        shaky = False
        sig = np.r_[[np.radians(.05)] * 3, [.003 * zs] * 3, [.002] * (kinds - 6)]
        s_ = np.zeros(m)          # log do zoom
        if start is not None:
            unit = depth.scale[ks[0]]
            r, t, s_ = np.stack([rvec(a) for a in start["R"][fr]]), start["t"][fr] / unit, np.log(start["zoom"][fr])
            old = start["X"][idx] / unit
            X = np.where(np.isfinite(old[:, :1]), old, X)
            if start.get("solto"):      # giro e zoom de solavanco, já medidos: ali a suavidade não vale
                for a in {0, 1, 2, kinds - 1} - {5}:
                    calm[a] = 1 / (1 + (np.diff(np.c_[r, t, s_][:, a], 2) / (2 * sig[a]))**2)
                A = [_accel(m, w=v) for v in calm]
        lam = 1e-3

        # Só as observações presentes entram nas contas: a matriz ponto x tempo é quase toda vazia.
        ot, op = np.nonzero(seen.T)
        cut = np.searchsorted(ot, np.arange(m + 1))
        byp = np.argsort(op, kind="stable")
        first = np.searchsorted(op[byp], np.arange(len(X)))
        target = o[op, ot]

        def cost(r, t, X, c, s_):
            Rk = rodrigues(r)
            RX = np.einsum("kij,kj->ki", Rk[ot], X[op])
            P = RX + t[ot]
            z = np.maximum(P[:, 2], .02 * zs)
            e = P[:, :2] / z[:, None] * (lens.f * np.exp(s_[ot]))[:, None] + lens.c - target
            d = np.sqrt(e[:, 0]**2 + e[:, 1]**2)
            x = np.c_[r, t, s_][:, :kinds]
            rel = (X - X0) / (.35 * np.maximum(X0[:, 2:], .1 * zs))
            C = c * c * np.log1p((d / c)**2).sum() + sum(x[:, a] @ A[a] @ x[:, a] / sig[a]**2 for a in range(kinds)) + (rel**2).sum()
            return C, Rk, RX, P, z, e, d

        unzoom = lambda uv, s: (uv - lens.c) / np.exp(s) + lens.c

        def points(v):
            """Soma por ponto."""
            return np.add.reduceat(v[byp], first, 0)

        def frames(a, b):
            """Produto a'b de cada quadro, empilhando as linhas u e v."""
            return np.stack([a[0][i:j].T @ b[0][i:j] + a[1][i:j].T @ b[1][i:j] for i, j in zip(cut, cut[1:])])
        iv = 1 / (.35 * np.maximum(X0[:, 2], .1 * zs))**2
        # Mesmo conjunto de observações em todas as iterações. Os blocos
        # ausentes ficam zerados, os presentes são substituídos por inteiro.
        gram = Gram(seen, kinds, ot, op)
        current, settled = None, False
        it, stop = -1 if start is None or start.get("solto") else 5, rounds
        while it + 1 < stop or not shaky:
            it += 1
            if it >= stop or settled:
                # Tranco de corrida: onde a cena ainda não fecha, solta a continuidade,
                # procura a pose pelos pontos já conhecidos e ajusta tudo outra vez.
                if shaky or rounds <= 6:
                    break
                shaky, settled = True, False
                err = current[-1]
                middle = np.array([np.median(err[i:j]) if j > i else 0. for i, j in zip(cut, cut[1:])])
                weak = middle > 1.2
                if not weak.any():
                    break
                Rk = current[1].copy()
                kept = X[op]
                for f in np.flatnonzero(weak):
                    i, j = cut[f], cut[f + 1]
                    if j - i < 12:
                        continue
                    found, rv, tv, inl = cv2.solvePnPRansac(kept[i:j], unzoom(target[i:j], s_[f]), lens.K, None, cv2.Rodrigues(Rk[f])[0], t[f][:, None].copy(),
                                                            True, 200, 3.)
                    if found and inl is not None and len(inl) >= max(12, 1.15 * (err[i:j] < 3).sum()) \
                            and np.linalg.norm(tv.ravel() - t[f]) < .3 * zs:
                        Rk[f], t[f] = cv2.Rodrigues(rv)[0], tv.ravel()
                r = np.stack([rvec(a) for a in Rk])
                loose = np.convolve(weak, np.ones(5), "same") > 0
                A = [_accel(m, w=np.minimum(v, np.where(loose[1:-1], .01, 1.))) for v in calm]
                it, stop, lam, current = 0, 18, 1e-3, None
            c = 6 if it < 6 else 1.2
            if current is None or it == 6:
                current = cost(r, t, X, c, s_)
            C, Rk, RX, P, z, e, d = current
            w = 1 / (1 + (d / c)**2)
            fz = lens.f * np.exp(s_[ot]) / z
            gx, gy = -fz * P[:, 0] / z, -fz * P[:, 1] / z
            vx, vy, vz = RX.T
            o0 = np.zeros(len(z))
            # Linhas u e v do jacobiano: giro, deslocamento e, em JX, a posição do ponto.
            Gu = np.stack([gx * vy, fz * vz - gx * vx, -fz * vy, fz, o0, gx], 1)
            Gv = np.stack([gy * vy - fz * vz, -gy * vx, fz * vx, o0, fz, gy], 1)
            if zoom:
                Gu, Gv = np.c_[Gu, fz * P[:, 0]], np.c_[Gv, fz * P[:, 1]]
            Ro = Rk[ot]
            Xu = fz[:, None] * Ro[:, 0] + gx[:, None] * Ro[:, 2]
            Xv = fz[:, None] * Ro[:, 1] + gy[:, None] * Ro[:, 2]
            wu, wv = Gu * w[:, None], Gv * w[:, None]
            Hc = frames((wu, wv), (np.c_[Gu, e[:, 0]], np.c_[Gv, e[:, 1]]))
            Hc, gc = Hc[:, :, :kinds], Hc[:, :, kinds].copy()
            W = wu[:, :, None] * Xu[:, None] + wv[:, :, None] * Xv[:, None]
            yu, yv = Xu * w[:, None], Xv * w[:, None]
            V = points(yu[:, :, None] * Xu[:, None] + yv[:, :, None] * Xv[:, None]) + np.eye(3) * iv[:, None, None]
            V += lam * np.einsum("pii->pi", V)[:, None] * np.eye(3)
            b = points(yu * e[:, :1] + yv * e[:, 1:]) + (X - X0) * iv[:, None]
            Vi = np.linalg.inv(V)
            L = np.linalg.cholesky(Vi)
            S = gram(W @ L[op])
            S *= -1
            x = np.c_[r, t, s_][:, :kinds]
            q = np.arange(m) * kinds
            for a in range(kinds):
                S[np.ix_(q + a, q + a)] += A[a] / sig[a]**2
                gc[:, a] += A[a] @ x[:, a] / sig[a]**2
            for i in range(m):
                S[kinds*i:kinds*i+kinds, kinds*i:kinds*i+kinds] += Hc[i] + lam * np.diag(np.diag(Hc[i])) + 1e-9 * np.eye(kinds)
            back = np.einsum("pij,pj->pi", Vi, b)
            pull = np.einsum("kij,kj->ki", W, back[op])
            rhs = np.stack([pull[i:j].sum(0) for i, j in zip(cut, cut[1:])]) - gc
            S[:kinds] = 0
            S[:, :kinds] = 0
            S[range(kinds), range(kinds)] = 1    # o primeiro quadro é a origem
            rhs[0] = 0
            dx = solve_firm(S, rhs.ravel()).reshape(m, kinds)
            dX = -np.einsum("pij,pj->pi", Vi, b + points(np.einsum("kij,ki->kj", W, dx[ot])))
            # rotação composta à esquerda
            rn = np.stack([rvec(u) for u in rodrigues(dx[:, :3]) @ Rk])
            sn = s_ + dx[:, 6] if zoom else s_
            trial = cost(rn, t + dx[:, 3:6], X + dX, c, sn)
            C2 = trial[0]
            if C2 < C:
                current = trial
                r, t, X, s_, lam = rn, t + dx[:, 3:6], X + dX, sn, max(lam / 4, 1e-7)
                settled = it > 8 and (C - C2) < 1e-4 * C
            else:
                lam *= 8
        del gram
        _, Rk, RX, P, z, e, d = current if rounds > 6 else cost(r, t, X, 1.2, s_)
        if rounds > 6:
            Rk, t, X = steady_path(lens, Rk, t, X, op, ot, unzoom(target, s_[ot][:, None]) if zoom else target, .0015 / depth.scale[ks[0]])
            _, Rk, RX, P, z, e, d = cost(np.stack([rvec(a) for a in Rk]), t, X, 1.2, s_)
        Rm[fr], tm[fr], zm[fr] = Rk, t * depth.scale[ks[0]], np.exp(s_)
        done[fr] = True
        row = np.full((len(idx), n), np.nan)
        row[op, fr[ot]] = d
        dd[idx] = np.where(np.isfinite(row), row, dd[idx])
        pts[idx] = X * depth.scale[ks[0]]
        cen = -np.einsum("tji,tj->ti", Rk, t)
        travel = max(travel, float(np.linalg.norm(np.ptp(cen, 0)) / np.median(X[:, 2])))
    if not done.any():
        return None
    state, err, good = quality(dd)
    state = [a if v else "estimada" for a, v in zip(state, done)]
    return dict(tipo="camera", movimento="anda", R=Rm, t=tm, zoom=zm, estado=state, erro_px=err, pontos=good,
                deslocamento=round(travel, 4), X=pts, d=dd, solto=bool(start and start.get("solto")))


def camera_background(D, lens, depth, hold=None):
    """Ignora marcas fixas na tela e primeiro plano solidário à câmera.
    Exige movimento do restante da cena e uma reserva de pontos por quadro.
    Mantém a ordem das trilhas para o cenário e a validação independente.
    """
    k = D["cls"] == FUNDO
    O = D["tracks"][k]
    if hold is not None:
        O[hold[k]] = np.nan
    result = None
    n = O.shape[1]
    for start, stop in zip([0, *lens.cuts], [*lens.cuts, n]):
        if stop - start < 8:
            continue
        raw = O[:, start:stop]
        seen = np.isfinite(raw[..., 0])
        ids = np.where(seen.sum(1) >= 6)[0]
        if len(ids) < 32:
            continue
        v = raw[ids]
        span = np.linalg.norm(np.nanmax(v, 1) - np.nanmin(v, 1), axis=1)
        reject = (span < .35) & (np.sum(span > 3) >= max(24, .18 * len(ids)))
        if depth is not None and hasattr(depth, "D"):
            frames = np.where((depth.f >= start) & (depth.f < stop))[0]
            if len(frames):
                f = frames[len(frames)//2]
                z = depth.raw(f, np.nanmean(v, 1))
                near, far = np.percentile(z, [25, 75])
                if near > 0 and far > 3 * near:
                    boundary = np.sqrt(near * far)
                    front = z < boundary
                    a, b = np.median(span[front]), np.median(span[~front])
                    if b > max(8, 2.5 * a):
                        reject |= front
        if not reject.any():
            continue
        retained = seen[ids[~reject]].sum(0)
        if (retained >= 12).mean() < .85:
            continue
        if result is None:
            result = D["tracks"].copy()
        result[np.where(k)[0][ids[reject]], start:stop] = np.nan
    return D if result is None else dict(D, tracks=result)


def travel_misfit(walk, lens, O):
    """Distância em pixels de cada ponto do cenário até a sua trilha, com a lente de cada quadro."""
    P = np.einsum("tij,pj->pti", walk["R"], walk["X"]) + walk["t"]
    with np.errstate(all="ignore"):
        return np.linalg.norm((lens.project(P) - lens.c) * walk["zoom"][None, :, None] + lens.c - O, axis=-1)


LONG = 90     # quadros: acima disso a trilha prende momentos distantes entre si


def place_points(O, lens, walk, use):
    """Posição no mundo de cada trilha para a câmera dada, resistente a pedaços em que ela escorregou."""
    import areas_static as Q
    R = np.asarray(walk["R"]).transpose(0, 2, 1)
    C = -np.einsum("tij,tj->ti", R, walk["t"])
    f = lens.f * np.asarray(walk["zoom"], float)
    w = np.isfinite(O[..., 0]) & use
    best, least = None, None
    for _ in range(4):
        X, _ = Q._triangulate(C, R, f, lens.c, O, w)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            e = np.where(np.isfinite(O[..., 0]) & use, np.minimum(Q._misfit(X, C, R, f, lens.c, O), 1e6), np.nan)
            m = np.nan_to_num(np.nanmedian(e, 1), nan=np.inf)
        if best is None:
            best, least = X.copy(), m
        else:
            better = m < least
            best[better], least[better] = X[better], m[better]
        w = np.isfinite(e) & (e <= np.maximum(1.5 * m, 1.)[:, None])
    return best


def prefer_fixed_zoom(zoom, moving, fixed):
    common = np.isfinite(moving) & np.isfinite(fixed)
    if common.sum() < 30 or common.sum() < .95 * np.isfinite(moving).sum():
        return False
    a, b = (np.percentile(e[common], [50, 90]) for e in (moving, fixed))
    if b[1] > max(1., 1.15 * a[1]):
        return False
    return np.ptp(np.log(zoom)) < .04 or a[0] >= .9 * b[0]


def doubtful_zoom(D, lens, depth, hold, camera, least=.03, same=1.06):
    """Aproximar a lente e recuar a câmera se confundem neste trecho?

    Parte de um zoom bem diferente. Se a conta parar em outra lente e prever quase tão bem as leituras
    reservadas, a imagem sozinha não decide, e o resultado precisa dizer isso.
    """
    z = np.log(np.asarray(camera["zoom"], float))
    if np.ptp(z) < .04:
        return False
    O = D["tracks"][D["cls"] == FUNDO].astype(float)
    held = hold[D["cls"] == FUNDO]
    miss = lambda c: np.where(held, travel_misfit(c, lens, O), np.nan)
    old = miss(camera)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(2) as pool:     # duas partidas que não dependem uma da outra
        trials = list(pool.map(lambda k: solve_travel(D, lens, depth, hold, zoom=True, start=dict(camera, zoom=np.exp(k * z))), (0., 2.)))
    for other in trials:
        if other is None:
            continue
        apart = np.log(np.asarray(other["zoom"], float)) - z
        new = miss(other)
        both = np.isfinite(old) & np.isfinite(new)
        if both.any() and np.ptp(apart) > least and np.median(new[both]) < same * np.median(old[both]):
            return True
    return False


def zoom_jumps(D, whole, lens, depth, hold, camera, k):
    """Zoom digital troca de um quadro para o outro; a suavidade deixa o quadro da troca no meio do caminho.

    Lê o zoom direto nos pontos, solta a suavidade só onde houve salto e aceita só se prever melhor o que não viu.
    """
    O, held = whole[k].astype(float), hold[k]
    z = np.log(np.asarray(camera["zoom"], float))
    q = O - lens.c
    off = np.where(held, np.nan, travel_misfit(camera, lens, O))
    read, pose = z.copy(), dict(camera)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        frame = np.nanmedian(off, 0)
        bad = frame > max(1.5, 3 * np.nanmedian(frame))
        if not bad.any() or bad.mean() > .2:
            return camera
        # A posição do quadro ruim também foi puxada pelo zoom errado: usa a dos vizinhos bons.
        good, every = np.flatnonzero(~bad), np.arange(len(z))
        near = lambda v: np.stack([np.interp(every, good, c) for c in np.asarray(v)[good].reshape(len(good), -1).T], 1).reshape(np.shape(v))
        U, _, V = np.linalg.svd(near(camera["R"]))
        pose["R"] = np.where(bad[:, None, None], U @ V, camera["R"])
        pose["t"] = np.where(bad[:, None], near(camera["t"]), camera["t"])
        P = lens.project(np.einsum("tij,pj->pti", pose["R"], camera["X"]) + pose["t"]) - lens.c
        size = (P * P).sum(-1)
        ratio = np.where(~held & (size > (.1 * max(D["size"]))**2), (P * q).sum(-1) / size, np.nan)
        for f in np.flatnonzero(bad):
            r = ratio[:, f][np.isfinite(ratio[:, f]) & (ratio[:, f] > .05)]
            if f and len(r) >= 24 and np.median(abs(np.log(r / np.median(r)))) < .03:
                read[f] = np.log(np.median(r))
    if np.abs(read - z).max() < .015:
        return camera
    changed = np.abs(read - z) >= .015
    T = D["tracks"].copy()
    T[:, changed] = whole[:, changed]
    trial = solve_travel(dict(D, tracks=T), lens, depth, hold, zoom=True, start=dict(pose, zoom=np.exp(read), solto=True))
    if trial is None:
        return camera
    old, new = (np.where(held, travel_misfit(c, lens, O), np.nan) for c in (camera, trial))
    both = np.isfinite(old) & np.isfinite(new)
    here, rest = both & changed, both & ~changed
    if here.sum() < 8 or np.median(new[here]) > .7 * np.median(old[here]) or rest.any() and np.median(new[rest]) > 1.03 * np.median(old[rest]):
        return camera
    return trial


def coherent_scale_change(tracks, shots):
    """Trigger a competing lens fit, never infer a zoom from scale alone."""
    # Short baselines keep background tracks alive during a rapid push-in.
    for start in range(0, tracks.shape[1] - 8, 4):
        end = start + 8
        if shots[start] != shots[end]:
            continue
        x, y = tracks[:, start], tracks[:, end]
        good = np.isfinite(x).all(1) & np.isfinite(y).all(1)
        if good.sum() < 24:
            continue
        x, y = x[good], y[good]
        span = np.ptp(x, axis=0)
        if min(span) < 60:
            continue
        matrix, inliers = cv2.estimateAffinePartial2D(
            x, y, ransacReprojThreshold=max(2., .006 * max(span)), maxIters=80)
        if matrix is None or inliers.mean() < .65:
            continue
        scale = np.hypot(*matrix[:, 0])
        if scale > 1.18 or 0. < scale < 1 / 1.18:
            return True
    return False


def steadfast(D, lens, depth, hold, walk, limits=(8., 4., 2.5), least=40, ready=False):
    """Fundo com gente e pano se mexendo: fica só com o que se comporta como parado, e confere se a lente mudou.

    Cada passada larga as trilhas que a câmera não explica e resolve de novo. Quadro pobre
    guarda as melhores. O zoom só entra quando prevê melhor as leituras reservadas.
    ready: a câmera já vem limpa, só com a lente trocada; ajusta mesmo que ela pareça boa.
    Devolve ((câmera, parte descartada) ou None, erros reservados ou None).
    """
    k = np.flatnonzero(D["cls"] == FUNDO)
    O = D["tracks"][k].astype(float)
    seen = np.isfinite(O[..., 0])
    distant = O.shape[1] - 1 - seen[:, ::-1].argmax(1) - seen.argmax(1) > LONG
    off = travel_misfit(walk, lens, O)
    def fits(j):
        e = off[j][hold[k][j] & np.isfinite(off[j])]
        return None if len(e) < 30 else np.mean(e < 2.5) >= .75 and np.median(e) < 1.2
    # Trilha curta cabe em quase qualquer câmera; é a longa que denuncia zoom ou deriva.
    if not ready and fits(slice(None)) in (None, True) and fits(distant) in (None, True):
        return None, None
    used = np.isfinite(walk["d"]).any(1)
    keep = used.copy()
    plain, lens_moves = walk, None
    data = D
    count = np.isfinite(O[..., 0]).sum(1)
    for limit in limits:
        ref = lens_moves or plain
        # Todas voltam a ser julgadas: a câmera da passada anterior era pior e pode ter largado trilha boa.
        X = place_points(O, lens, ref, ~hold[k])
        view = dict(ref, X=X)
        off = np.where(hold[k], np.nan, travel_misfit(view, lens, O))
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = np.where(count >= 3, np.nan_to_num(np.nanmedian(off, 1), nan=np.inf), np.inf)
        new = m < limit
        seen = np.isfinite(off)
        for f in np.flatnonzero((seen & new[:, None]).sum(0) < least):
            j = np.flatnonzero(seen[:, f] & np.isfinite(m))
            new[j[np.argsort(m[j])[:least]]] = True
        if new.sum() < 24:
            break
        keep = new
        T = D["tracks"].copy()
        T[k[~keep]] = np.nan
        # Ponto parado que uma borda em movimento arrastou: sai só o pedaço em que ele escorregou.
        with np.errstate(all="ignore"):
            slip = off > 2.5 * limit
        rows, frames = np.nonzero(slip & ~hold[k])
        T[k[rows], frames] = np.nan
        data = dict(D, tracks=T)
        out = solve_travel(data, lens, depth, hold, zoom=True, start=view)
        if out is None:
            break
        lens_moves = out
    if lens_moves is None:
        return None, None
    O = data["tracks"][k].astype(float)
    error = lambda c: travel_misfit(c, lens, O)[hold[k]]
    judge = distant if fits(distant) is not None else np.ones(len(k), bool)
    # Mesmo uma deriva grande pode ser deslocamento confundido com zoom.
    # Compare nas mesmas trilhas reservadas, inclusive nas tomadas longas.
    best = lens_moves
    plain = solve_travel(data, lens, depth, hold, start=dict(walk, zoom=np.ones(len(walk["zoom"]))))
    if plain is not None:
        reserved = hold[k] & judge[:, None]
        moving, fixed = (travel_misfit(c, lens, O)[reserved] for c in (lens_moves, plain))
        if prefer_fixed_zoom(lens_moves["zoom"], moving, fixed):
            best = plain
    if best is lens_moves:
        whole = D["tracks"].copy()      # no quadro do salto as leituras certas foram descartadas como escorregão
        whole[k[~keep]] = np.nan
        best = zoom_jumps(data, whole, lens, depth, hold, best, k)
    return (best, float(1 - keep.sum() / max((count >= 3).sum(), 1))), error(best)


def hidden_focal(camera, lens):
    """Distância focal que o passeio da câmera pede, quando a leitura da imagem errou.

    O primeiro quadro é a origem, com zoom 1 fixo. Se todos os seguintes pedem outro zoom de um salto só
    e ele não acompanha, não houve zoom: a lente é que era outra desde o começo.
    """
    if not camera or "t" not in camera or len(camera["zoom"]) < 12:
        return None
    z, e = np.asarray(camera["zoom"], float), np.asarray(camera["erro_px"], float)
    ratio = float(np.median(z[1:8]))
    odd = camera["estado"][0] != "medida" or not np.isfinite(e[0]) or e[0] > 3 * np.nanmedian(e[1:8])
    if abs(np.log(ratio)) < .03 or np.ptp(np.log(z[1:8])) > .3 * abs(np.log(ratio)) or not odd:
        return None
    return lens.f * ratio


def reinforce(D, lens, depth, camera, extra):
    """Refaz a câmera com pontos novos de coisas paradas. Devolve (câmera, dados) ou None se o cenário piorar."""
    given = D
    D, depth, g = undigital(D, depth)
    if g is not None:
        c = lens.c
        got = reinforce(D, lens, depth, dict(camera, zoom=np.asarray(camera["zoom"], float) / g, d=camera["d"] / g),
                        ((extra - c) / g[None, :, None] + c).astype(extra.dtype))
        return got and (digital(got[0], g), dict(got[1], tracks=np.concatenate([given["tracks"], extra]), zoom_digital=g))
    k = np.flatnonzero(D["cls"] == FUNDO)
    used = np.isfinite(camera["d"]).any(1)
    before = travel_misfit(camera, lens, D["tracks"][k].astype(float))
    T = D["tracks"].copy()
    T[k[~used]] = np.nan
    slip = before > 6
    T[k[np.nonzero(slip)[0]], np.nonzero(slip)[1]] = np.nan
    tracks, cls = np.concatenate([D["tracks"], extra]), np.r_[D["cls"], np.full(len(extra), FUNDO, D["cls"].dtype)]
    fit = dict(D, tracks=np.concatenate([T, extra]), cls=cls)
    start = dict(camera, X=np.concatenate([camera["X"], np.full((len(extra), 3), np.nan)]))
    moves = np.ptp(np.log(camera["zoom"])) > .04
    new = solve_travel(fit, lens, depth, zoom=moves, start=start)
    if new is None:
        return None
    after = travel_misfit(new, lens, tracks[cls == FUNDO].astype(float))[:len(k)]
    both = np.isfinite(before) & np.isfinite(after)
    if not both.any() or np.median(after[both]) > 1.15 * np.median(before[both]):
        return None
    keep = {a: camera[a] for a in ("teste_px", "tomadas", "movimento") if a in camera}
    data = dict(D, tracks=tracks, cls=cls)
    if "indice_original" in D:              # negativo: ponto novo, que não existe na lista do vídeo
        data["indice_original"] = np.r_[D["indice_original"], -1 - np.arange(len(extra))]
    return dict(new, **keep), data


def _excerpt(D, depth, a, b):
    """Os quadros a..b como se fossem um vídeo inteiro."""
    O = D["tracks"][:, a:b].astype(float)
    keep = np.isfinite(O[..., 0]).sum(1) >= 3
    d, q = copy(depth), (depth.f >= a) & (depth.f < b)
    for k in ("D", "E", "scale"):
        setattr(d, k, getattr(depth, k)[q])
    d.f, d.n, d.cuts = depth.f[q] - a, b - a, ()
    d.zoom = None if depth.zoom is None else depth.zoom[q]
    return dict(D, tracks=O[keep], cls=D["cls"][keep]), d


def proven_focal(D, lens, depth, span=150, log=print, known=None):
    """Distância focal que melhor prevê pontos escondidos da conta. None quando a da foto já serve.

    Procura num trecho curto e só aceita se outro trecho, que não participou da busca, concordar.
    known: focal que a câmera gravou no arquivo. O recorte da estabilização só fecha o quadro a partir dela;
    por ser uma segunda fonte, basta um ganho menor, desde que os dois trechos concordem.
    """
    if depth is None or getattr(depth, "E", None) is None:
        return None
    D, depth, _ = undigital(D, depth)
    ends = [0, *lens.cuts, D["tracks"].shape[1]]
    a, b = max(zip(ends, ends[1:]), key=lambda v: v[1] - v[0])
    span = min(span, (b - a) // 2)
    if span < 45:
        return None
    tests = []
    for i in (a, b - span):
        E, d = _excerpt(D, depth, i, i + span)
        hold = np.random.default_rng(0).random(E["tracks"].shape[:2]) < .12
        plain = copy(lens)
        plain.cuts = ()
        E = camera_background(E, plain, d, hold)
        k = E["cls"] == FUNDO
        tests.append((E, d, hold, k, {}))

    def errors(test, m):
        E, d, hold, k, seen = test
        if m not in seen:
            other = copy(lens)
            other.f, other.cuts = lens.f * m, ()
            walk = solve_travel(E, other, d, hold)
            seen[m] = None if walk is None else np.where(hold[k], travel_misfit(walk, other, E["tracks"][k].astype(float)), np.nan)
        return seen[m]

    def gain(test, m):
        """Quanto do erro escondido some em relação à lente da foto, e em que fração dos quadros."""
        old, new = errors(test, 1.), errors(test, m)
        if old is None or new is None:
            return -np.inf, 0.
        q = np.isfinite(old) & np.isfinite(new)
        if q.sum() < 200:
            return -np.inf, 0.
        x, y = (np.log1p(np.where(q, e, 0.)**2) for e in (old, new))
        some = q.any(0)
        return 1 - y.sum() / max(x.sum(), 1e-9), float((y.sum(0) < x.sum(0))[some].mean())

    first, second = tests

    def near_known():
        if not known or not .3 < known / lens.f < 3.4:
            return None
        crops = np.array([1., 1.08, 1.17, 1.27]) * known / lens.f
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda q: errors(*q), [(t, m) for t in tests for m in (1., *crops)]))
        total = lambda m: sum(gain(t, m)[0] for t in tests)
        y = np.array([total(m) for m in crops])
        if not np.isfinite(y).all():
            return None
        i = int(y.argmax())
        m = crops[i]
        if 0 < i < len(crops) - 1:
            x = np.log(crops)
            bend = np.polyfit(x[i-1:i+2] - x[i], y[i-1:i+2], 2)
            m = float(np.exp(x[i] - bend[1] / (2 * bend[0]))) if bend[0] < 0 else m
        (g1, f1), (g2, f2) = gain(first, m), gain(second, m)
        log(f"Lente do arquivo: {known:.0f} px; com o recorte {lens.f * m:.0f}; o erro escondido muda {-100*g1:.1f}% e {-100*g2:.1f}%")
        return lens.f * m if min(g1, g2) > .005 and min(f1, f2) > .5 and abs(np.log(m)) > .02 else None

    score = lambda m: gain(first, m)[0] if m != 1. else 0.
    best, step = 1., 1.18
    # As quatro contas que quase sempre são pedidas, ao mesmo tempo: são independentes e o resultado é o mesmo.
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda q: errors(*q), ((first, 1.), (first, 1 / step), (first, step), (second, 1.))))
    if errors(first, 1.) is None:
        return None
    for way in (1 / step, step):
        m = 1.
        while .3 < m * way < 3.4 and score(m * way) > score(best):
            m = best = m * way
        if best != 1.:
            break
    if best == 1.:
        return near_known()
    x = np.log([best / step, best, best * step])
    y = np.array([-score(m) for m in (best / step, best, best * step)])
    if np.isfinite(y).all():      # fundo da parábola entre os três vizinhos
        top = float(np.exp(x[1] + .5 * (x[1] - x[0]) * (y[0] - y[2]) / max(y[0] - 2 * y[1] + y[2], 1e-9)))
        best = top if best / step < top < best * step and score(top) > score(best) else best
    (g1, f1), (g2, f2) = gain(first, best), gain(second, best)
    log(f"Prova da lente: {lens.f:.0f} para {lens.f * best:.0f} px; o erro escondido muda {-100*g1:.0f}% e {-100*g2:.0f}%")
    return lens.f * best if min(g1, g2) > .15 and min(f1, f2) > .75 else near_known()


def relens(camera, ratio, cuts=()):
    """A mesma câmera descrita com a lente certa. None quando ela não anda numa tomada só.

    Aumentar a focal e diminuir o zoom na mesma medida não muda a imagem: o caminho já achado continua valendo.
    """
    if camera is None or len(cuts) or camera.get("movimento") != "anda" or "X" not in camera:
        return None
    zoom = np.asarray(camera["zoom"], float) / ratio
    zoom[0] = 1.
    return dict(camera, zoom=zoom)


def conflicting_zoom(walk, spin, blind, frames):
    """Evita inventar avanço durante uma lacuna longa de paralaxe."""
    missing = np.asarray(walk["estado"])[frames] == "estimada"
    edges = np.flatnonzero(np.diff(np.r_[False, missing, False]))
    for lo, hi in edges.reshape(-1, 2):
        if hi-lo < 12 or lo < 3 or hi+3 > len(frames):
            continue
        def change(camera):
            z = np.asarray(camera["zoom"])[frames]
            return np.log(np.median(z[hi:hi+3])/np.median(z[lo-3:lo]))
        a, b, c = map(change, (walk, spin, blind))
        # O giro deve indicar zoom forte também sem as observações reservadas.
        if abs(b) > np.log(1.6) and abs(c-b) < .22 and a*np.sign(b) < -np.log(1.15):
            return True
    return False


def refine_zoom_background(D, lens, spin, blind, hold):
    """Uma segunda passagem, aceita só com ganho nos pontos reservados."""
    def fit(camera, reserved):
        tracks = D["tracks"].copy()
        k = D["cls"] == FUNDO
        # Preserve trilhas sem dois apoios para não perder a amostra reservada.
        supported = (camera["d"] <= 8).sum(1, keepdims=True) >= 2
        reject = (camera["d"] > 8) & supported
        tracks[k] = np.where(reject[..., None], np.nan, tracks[k])
        return solve_camera(dict(D, tracks=tracks), lens, reserved,
                            start=(camera["R"], camera["zoom"]), ease=(.045, .0015), rounds=10)

    trial = fit(blind, hold)
    if trial is None:
        return spin
    before, after = blind["guardado"], trial["guardado"]
    good = np.isfinite(before)
    if good.sum() < 50 or not np.isfinite(after[good]).all():
        return spin
    if (np.median(after[good]) >= .95*np.median(before[good]) or
            np.percentile(after[good], 80) > np.percentile(before[good], 80)):
        return spin
    candidate = fit(spin, None)
    if candidate is None or candidate["estado"].count("medida") <= spin["estado"].count("medida"):
        return spin
    if np.max(np.abs(np.log(candidate["zoom"]/spin["zoom"]))) > .1:
        return spin
    candidate["validacao_zoom_px"] = [float(np.median(e[good])) for e in (before, after)]
    return candidate


def choose_camera(D, lens, depth, start=None):
    """Gira ou anda? Decide em cada tomada, por medições que nenhuma das duas contas viu.

    start: câmera destas mesmas trilhas, já resolvida com outra lente (relens). Poupa recomeçar do zero.
    As leituras reservadas são sorteadas sempre iguais, então ela também nunca as viu.
    """
    D, depth, g = undigital(D, depth)
    if g is not None:
        return digital(choose_camera(D, lens, depth, start and dict(start, zoom=np.asarray(start["zoom"], float) / g)), g)
    has_depth = depth is not None and getattr(depth, "E", None) is not None
    hold = np.random.default_rng(0).random(D["tracks"].shape[:2]) < .12 if has_depth else None
    D = camera_background(D, lens, depth, hold)
    spin = solve_camera(D, lens)
    if not has_depth:
        return spin
    walk = start or solve_travel(D, lens, depth, hold)
    blind = solve_camera(D, lens, hold)
    if walk is None or spin is None or blind is None:
        return spin or walk
    k = D["cls"] == FUNDO
    O = D["tracks"][k].astype(float)
    n = O.shape[1]
    kept, a = steadfast(D, lens, depth, hold, walk, **(dict(limits=(2.5,), ready=True) if start else {}))
    if start and not kept:      # não firmou: refaz pelo caminho completo
        walk = solve_travel(D, lens, depth, hold)
        kept, a = steadfast(D, lens, depth, hold, walk)
    walk, dropped = kept if kept else (walk, 0.)
    if not kept:
        a = travel_misfit(walk, lens, O)[hold[k]]
    b = blind["guardado"]
    q = np.isfinite(a) & np.isfinite(b)
    g = lens.shots(n)
    of = g[np.where(hold[k])[1]]
    score = lambda e: float(np.mean(np.log1p(e**2)))
    takes, go = [], np.zeros(n, bool)
    for s in np.unique(g):
        u = q & (of == s)
        fr = np.where(g == s)[0]
        moves = u.sum() >= 30 and score(a[u]) <= .85 * score(b[u])
        conflict = moves and np.median(b[u]) < 1.5 and conflicting_zoom(walk, spin, blind, fr)
        if conflict:
            moves = False
            if len(fr) == n:
                spin = refine_zoom_background(D, lens, spin, blind, hold)
        go[fr] = moves
        test = {"gira": round(float(np.median(b[u])), 3), "anda": round(float(np.median(a[u])), 3)} if u.any() else {}
        # Uma melhora relativa também acontece em água ou multidão.
        # Expõe a fração absoluta de validação para não vender certeza falsa.
        errors = a[u] if moves else b[u]
        support = float(np.mean(errors < 2.5)) if errors.size else 0.
        alert = ("amostra insuficiente" if errors.size < 30 else
                 "fundo inconsistente ou móvel" if support < .75 else None)
        if conflict:
            alert = "zoom divergente sem apoio contínuo do fundo, deslocamento não confirmado"
        takes.append(dict(quadros=[int(fr[0]), int(fr[-1])], movimento="anda" if moves else "gira",
                          teste_px=test, pontos_teste=int(errors.size), apoio=round(support, 3), ressalva=alert,
                          **(dict(fundo_movel=round(dropped, 3)) if moves and kept else {})))
    test = {"gira": round(float(np.median(b[q])), 3), "anda": round(float(np.median(a[q])), 3)} if q.any() else {}
    out = walk if go.all() else spin
    if go.any() and not go.all():
        # Cada tomada tem a própria origem, então cada uma pode ficar com a conta que venceu nela.
        d = np.where(go, walk["d"], spin["d"])
        state, err, good = quality(d)
        first = np.isfinite(O[..., 0]).argmax(1)
        still = ~go[first]
        X = walk["X"].copy()
        X[still] = np.nan
        cut = np.where(go, np.nan, O.transpose(2, 0, 1)).transpose(1, 2, 0)
        Y = spin_points(cut[still], lens, spin, depth)
        X[still] = Y
        out = dict(tipo="camera", R=np.where(go[:, None, None], walk["R"], spin["R"]), t=walk["t"] * go[:, None],
                   zoom=np.where(go, walk["zoom"], spin["zoom"]), estado=state, erro_px=err, pontos=good,
                   deslocamento=walk["deslocamento"], X=X, d=d)
    out["movimento"] = "misto" if go.any() and not go.all() else "anda" if go.all() else "gira"
    if go.all() and doubtful_zoom(D, lens, depth, hold, walk):
        for take in takes:
            take["ressalva"] = take["ressalva"] or "zoom e avanço da câmera se confundem neste trecho, tamanho e distância podem variar"
    return dict(out, teste_px=test, tomadas=takes)


def spin_points(O, lens, camera, depth):
    """Pontos do cenário em 3D quando a câmera só gira: direção medida, distância pela profundidade."""
    Z = depth.along(O)
    seen = np.isfinite(O[..., 0]) & np.isfinite(Z)
    q = (np.nan_to_num(O) - lens.c) / (lens.f * camera["zoom"][None, :, None])
    r = np.concatenate([q, np.ones((*q.shape[:2], 1))], -1)
    r /= np.linalg.norm(r, axis=-1, keepdims=True)
    P = np.einsum("tji,ptj->pti", camera["R"], r) * np.nan_to_num(Z)[..., None]
    P[~seen] = np.nan
    X = np.full((len(O), 3), np.nan)
    keep = seen.sum(1) >= 6
    if keep.any():
        X[keep] = np.nanmedian(P[keep], 1)
    return X


def image_focal(world, size):
    """Focal em pixels pela perspectiva da imagem, mediana dos quadros-chave."""
    K = world["depth_K"]
    return float(np.median(np.r_[K[:, 0, 0] * size[0], K[:, 1, 1] * size[1]]))


class Depth:
    """Profundidade dos quadros-chave, levada à mesma escala do rosto quando ele existe."""

    zoom = None

    def __init__(self, world, lens, n, face=None):
        self.f = world["depth_frames"].astype(int)
        self.D = world["depth"].astype(np.float32)
        self.E = world.get("depth_E")
        self.size = lens.c * 2
        self.cuts, self.n = lens.cuts, n
        self.scale = np.ones(len(self.f))
        self.linked = face is not None
        if face:
            trusted = np.zeros(len(self.f), bool)
            for i, f in enumerate(self.f):
                if face["estado"][f] in ("ausente", "estimada"):
                    continue
                V = face["vertices"][STABLE] @ face["R"][f].T + face["t"][f]
                z = self.raw(i, lens.project(V))
                valid = (z > 0) & np.isfinite(z) & (V[:, 2] > 0)
                if valid.sum() >= 3:
                    self.scale[i] = np.median(V[valid, 2] / z[valid])
                    trusted[i] = True
            # Uma escala por plano: a profundidade já é coerente entre os quadros-chave.
            for s in self.shots():
                refs = s[trusted[s]]
                if len(refs):
                    self.scale[s] = np.median(self.scale[refs])
            self.linked = bool(trusted.any())

    def shot(self, f):
        return sum(f >= c for c in self.cuts)

    def shots(self):
        g = np.array([self.shot(f) for f in self.f])
        return [np.where(g == v)[0] for v in np.unique(g)]

    def seen_at(self, uv, i):
        """Lugar na imagem original: com `zoom`, os pontos chegam como se a lente não tivesse mudado."""
        uv = np.nan_to_num(np.asarray(uv, float))
        return uv if self.zoom is None else (uv - self.size / 2) * self.zoom[i] + self.size / 2

    def raw(self, i, uv):
        """Mediana de uma vizinhança pequena; evita a borda entre frente e fundo."""
        h, w = self.D.shape[1:]
        q = self.seen_at(uv, i) / self.size * [w, h]
        x, y = q[:, 0].round().astype(int), q[:, 1].round().astype(int)
        v = [self.D[i][np.clip(y + b, 0, h - 1), np.clip(x + a, 0, w - 1)] for a in (-1, 0, 1) for b in (-1, 0, 1)]
        return np.median(v, 0)

    def along(self, path, ok=None):
        """Distância ao longo de trajetórias (P,T,2): medida nos quadros-chave, ligada entre eles."""
        P, T = path.shape[:2]
        logs = np.full((P, len(self.f)), np.nan)
        for i, f in enumerate(self.f):
            at = self.seen_at(path[:, f], i)
            k = np.isfinite(path[:, f, 0]) & (at > 0).all(1) & (at < self.size).all(1)
            values = self.raw(i, path[k, f]) * self.scale[i]
            valid = np.isfinite(values) & (values > 0)
            logs[np.flatnonzero(k)[valid], i] = np.log(values[valid])
        out = np.full((P, T), np.nan)
        for s in self.shots():
            v = self.shot(self.f[s[0]])
            fr = [t for t in range(T) if self.shot(t) == v]
            for p in range(P):
                g = s[np.isfinite(logs[p, s])]
                if len(g):
                    out[p, fr] = np.interp(fr, self.f[g], logs[p, g])
        return np.exp(out)


def solve_body(D, lens, depth=None, face=None, *, recovery="off"):
    P, W, S = D["body"].astype(float), D["body_world"].astype(float), D["body_score"]
    ok = np.isfinite(P[:, 0, 0])
    if ok.sum() < 3 or ok.sum() < .3 * (np.ptp(np.flatnonzero(ok)) + 1):
        return None
    n = len(P)
    size = np.nanmedian(np.ptp(P[ok], axis=1).max(1))
    T = D["tracks"][D["cls"] != FUNDO].astype(float)
    J, vis = np.zeros((n, 33, 2)), S > .5
    cuts = lens.cuts
    if recovery != "off":
        vis &= ok[:, None]
        torso = [11, 12, 23, 24]
        landmarks = np.where(vis[:, torso, None], P[:, torso], np.nan)
        supported, cuts, reentry = anatomy_gaps(landmarks, ok, cuts)
        T[:, ~supported] = np.nan
    for j in range(33):
        det = np.where(vis[:, j, None] & ok[:, None], P[:, j], np.nan)
        if np.isfinite(det[:, 0]).sum() < 3:
            det = P[:, j]
        path = np.stack([np.interp(np.arange(n), np.where(np.isfinite(det[:, 0]))[0], det[np.isfinite(det[:, 0]), a]) for a in (0, 1)], 1)
        flow, _ = local_flow(T, path, .05 * size)
        J[:, j] = fuse_path(det, flow, .012 * size, cuts=cuts)
    z = np.full((n, 33), np.nan)
    # A distal image patch can be confirmed without a matching 3D detection.
    # Keep it for the 2D track but never feed that inconsistent pair to PnP.
    image_only = D.get("body_image_only")
    for i in np.where(ok)[0]:
        k = vis[i] if image_only is None else vis[i] & ~image_only[i]
        if k.sum() >= 6:
            good, rv, tv = first_pose(W[i, k], J[i, k], lens.K)
            if good and tv[2, 0] > .1:
                z[i] = (W[i] @ cv2.Rodrigues(rv)[0].T + tv.ravel())[:, 2]
    seen = np.isfinite(z[:, 0])
    if seen.sum() < 3:
        return None
    zc = smooth_robust(np.nan_to_num(z.mean(1)), seen, .004, cuts)
    rel = np.stack([smooth_robust(np.nan_to_num(z[:, j] - z.mean(1)), seen, .004, cuts) for j in range(33)], 1)
    Z = zc[:, None] + rel
    factor = 1.
    if face:
        paired = seen & np.array([v not in ("estimada", "ausente") for v in face["estado"]]) & (Z[:,0] > .01)
        if paired.any():
            factor = float(np.median(face["t"][paired, 2] / Z[paired, 0]))
    elif depth:
        v = depth.along(J[:, [11, 12]].transpose(1, 0, 2))
        valid = (Z[:, [11,12]] > .01) & seen[:,None] & np.isfinite(v.T) & (v.T>0)
        if valid.any():
            factor = float(np.median(v.T[valid] / Z[:, [11,12]][valid]))
    P3 = lens.ray(J) * (Z * factor)[..., None]
    dist = nearest_frame(n, np.flatnonzero(ok))[0]
    state = lens.absent(["medida" if o else "estimada" if d<=5 else "ausente" for o,d in zip(ok,dist)], ok)
    out = dict(tipo="corpo", pontos3d=P3, pontos2d=J, visivel=vis.astype(int), ossos=np.array(BODY_BONES), inicio=0,
               estado=state, fator=factor)
    if recovery != "off":
        out["estado"] = anatomy_state(["medida" if g else "detectada" for g in seen], ok, supported)
        out["reentradas_anatomia"] = reentry
    return out


def hand_depth(hands, depth):
    """Sem contato com a pele, a mão recebe a distância medida pela profundidade."""
    for h in hands:
        if "contato" in h:
            h["origem_distancia"] = "contato"
            continue
        a, m = h["inicio"], len(h["pontos2d"])
        path = np.full((21, depth.n, 2), np.nan)
        path[:, a:a + m] = h["pontos2d"].transpose(1, 0, 2)
        z = depth.along(path)[:, a:a + m].T
        base = h["pontos3d"][..., 2]
        valid = np.isfinite(z) & (z > 0) & np.isfinite(base) & (base > 1e-6)
        k = float(np.median(z[valid] / base[valid])) if valid.any() else np.nan
        if np.isfinite(k) and .3 < k < 3:
            h["pontos3d"], h["fator"], h["origem_distancia"] = h["pontos3d"] * k, k, "profundidade"


def object_support(mask, name):
    """Preserva o eixo de hastes estreitas e exclui o interior de superfícies vazadas."""
    m = mask.astype(np.uint8)
    core = cv2.erode(m, np.ones((5,5),np.uint8))
    if name in {"glass","transparent glass","mirror","screen","television","window"}:
        return (m-core).astype(bool)
    if name in {"pen","needle","wire","catheter"} and core.sum()<.1*m.sum():
        middle = cv2.erode(m,np.ones((3,3),np.uint8))
        return (middle if middle.any() else m).astype(bool)
    return core.astype(bool)


def world_objects(D, world, lens, most=8):
    """Une as máscaras dos quadros-chave em objetos, pelos pontos que passam por dentro delas."""
    from areas_identity import associate, signature
    O = D["tracks"]
    items = []
    for name, d in world["names"]:
        h, w = d["shape"]
        order = np.argsort(-d["obj"][:, 2])
        kept = []
        for i in order:
            f = int(d["frames"][int(d["obj"][i, 0])])
            m = np.unpackbits(d["obj_masks"][i])[:h * w].reshape(h, w) > 0
            # Mesma coisa detectada duas vezes no mesmo quadro: fica a mais confiável.
            if m.sum() < 60 or any(g == f and (m & o).sum() > .6 * min(m.sum(), o.sum()) for g, o in kept):
                continue
            kept.append((f, m))
            q = O[:, f] / D["size"] * [w, h]
            k = np.isfinite(q).all(1) & (q >= 0).all(1) & (q < [w, h]).all(1)
            z = np.clip(np.nan_to_num(q), 0, [w - 1, h - 1]).astype(int)
            inside = k & object_support(m,name)[z[:, 1], z[:, 0]]
            idx = int(d["obj"][i, 0])
            thumb = d["thumbs"][idx] if "thumbs" in d else None
            items.append(dict(nome=name, f=f, idx=idx, sig=signature(thumb, m), mask=m, score=float(d["obj"][i, 2]), inside=inside, seen=k,
                              box=d["obj"][i, 3:] * np.tile(D["size"] / [w, h], 2)))
    groups = associate(items, lens.shots(int(D["n"])))
    # Multidão: ficam os maiores de cada nome.
    size = lambda g: max(a["mask"].mean() for a in g)
    keep = []
    for name in dict.fromkeys(g[0]["nome"] for g in groups):
        keep += sorted((g for g in groups if g[0]["nome"] == name), key=size, reverse=True)[:most]
    return keep, len(groups) - len(keep)


# Vivos e tecidos se deformam: nunca viram peça rígida, mesmo parados.
LIVING = {"camel", "goat", "smoke", "fire", "foam", "fabric", "fur", "person", "hand", "face", "hair", "foot", "animal", "bird", "dog", "cat", "horse", "tree", "plant", "flower",
          "grass", "water", "cloud", "shirt", "clothes", "food", "child", "man", "woman", "baby", "doctor", "hippopotamus", "lion",
          "elephant", "zebra", "cow", "fish", "butterfly", "insect", "arm", "leg", "finger", "skin", "beard", "mouth", "pants",
          "dress", "lab coat", "curtain", "sea", "river", "leaf", "branch", "vein"}


def solve_object(D, lens, group, depth, face=None, camera=None):
    """Objeto por nome. Testa se ele se move como peça rígida; se não, devolve superfície viva."""
    # Um ponto só pertence ao objeto se nunca apareceu fora da máscara.
    O = D["tracks"].astype(float)
    inside = np.any([g["inside"] for g in group], 0)
    out = np.any([g["seen"] & ~g["inside"] for g in group], 0)
    O = O[inside & ~out]
    if len(O) > 260:
        O = O[np.argsort(-np.isfinite(O[..., 0]).sum(1))[:260]]
    boxes = [np.r_[g["f"], g["box"]] for g in group]
    base = dict(nome=group[0]["nome"], confianca=round(float(np.mean([g["score"] for g in group])), 3), caixas=np.array(boxes))
    n = int(D["n"])
    found = np.isin(np.arange(n), [g["f"] for g in group])
    Z = depth.along(O) if len(O) else np.zeros((0, n))
    seen = np.isfinite(O[..., 0]) & np.isfinite(Z)
    if seen.sum() < 20 or len(O) < 8:
        g = group[0]
        # Sem textura para seguir: o centro anda em linha reta entre os quadros-chave.
        f = [b[0] for b in boxes]
        c = np.stack([np.interp(np.arange(n), f, [(b[1 + a] + b[3 + a]) / 2 for b in boxes]) for a in (0, 1)], 1)
        i = int(np.argmin(abs(depth.f - g["f"])))
        z = depth.raw(i, c[[g["f"]]])[0] * depth.scale[i]
        return dict(base, tipo="objeto", movimento="sem textura", centro=lens.ray(c) * z,
                    estado=lens.absent(["estimada"] * n, found))
    per = seen.sum(0)
    ref = int(np.argmax(per))
    k = seen[:, ref]
    z0 = np.median(Z[k, ref])
    X = np.full((len(O), 3), np.nan)
    c = lens.ray(np.median(O[k, ref], 0)[None])[0] * z0
    X[k] = lens.ray(O[k, ref]) * Z[k, ref][:, None] - c
    result = None
    if k.sum() >= 10:
        R, t = np.repeat(np.eye(3)[None], n, 0), np.repeat(c[None], n, 0)
        for step in (1, -1):
            for i in range(ref + step, n if step == 1 else -1, step):
                R[i], t[i] = R[i - step], t[i - step]
                q = np.isfinite(X[:, 0]) & seen[:, i]
                if q.sum() >= 6:
                    good, rv, tv, _ = cv2.solvePnPRansac(X[q], O[q, i], lens.K, None, cv2.Rodrigues(R[i])[0], t[i][:, None].copy(),
                                                         True, 60, 4.)
                    if good and .3 * z0 < tv[2, 0] < 3 * z0:
                        R[i], t[i] = cv2.Rodrigues(rv)[0], tv.ravel()
                        # Pontos que só aparecem agora entram na forma pela pose já achada.
                        new = seen[:, i] & ~np.isfinite(X[:, 0])
                        X[new] = (lens.ray(O[new, i]) * Z[new, i][:, None] - t[i]) @ R[i]
        half = np.where(np.isfinite(X[:, 0]))[0]
        test = half[::4]    # um quarto fica de fora e decide se é mesmo rígido
        fit = np.setdiff1d(half, test)
        if len(fit) >= 8:
            R2, t2, _, _ = rigid_bundle(lens, R, t, X[fit], np.where(seen[fit][..., None], O[fit], np.nan), np.ones(len(fit)), rounds=10, prior=.03 * z0)
            P = np.einsum("tij,pj->pti", R2, X[test]) + t2[None]
            e = np.where(seen[test], np.linalg.norm(lens.project(P) - np.nan_to_num(O[test]), axis=-1), np.nan)
            ev = e[np.isfinite(e)]
            limit = .004 * max(lens.c * 2)
            rigid = len(ev) and (ev < limit).mean() > .7 and base["nome"] not in LIVING
            base["teste_rigido_px"] = round(float(np.median(ev)), 2) if len(ev) else None
            if rigid:
                R, t, Y, d = rigid_bundle(lens, R2, t2, X[half], np.where(seen[half][..., None], O[half], np.nan), np.ones(len(half)), rounds=10, prior=.03 * z0)
                state, err, good = quality(d)
                state = lens.absent(["medida" if g >= 6 else "estimada" for g in good], found)
                result = dict(base, tipo="objeto", movimento="rigido", R=R, t=t, pontos=Y, estado=state, erro_px=err)
    if result is None:
        P3 = lens.ray(np.nan_to_num(O)) * np.nan_to_num(Z)[..., None]
        ok = np.where(seen.sum(1) >= 4)[0]
        ok = ok[np.linspace(0, len(ok) - 1, min(80, len(ok))).astype(int)]
        # Fora da vista, o ponto acompanha o movimento mediano dos que continuam visíveis.
        step = np.zeros((n, 3))
        for i in range(1, n):
            both = seen[ok, i] & seen[ok, i - 1]
            if both.sum() >= 3:
                step[i] = np.median(P3[ok[both], i] - P3[ok[both], i - 1], 0)
        way = np.cumsum(step, 0)
        for p in ok:
            P3[p] = bridge_object(P3[p], seen[p], way, lens.shots(n))
        result = dict(base, tipo="objeto", movimento="organico", pontos_vivos=P3[ok].transpose(1, 0, 2),
                      visivel=seen[ok].T.astype(int), estado=lens.absent(["medida" if v >= 5 else "estimada" for v in per], found))
    return result


def solve_scene(D, lens, camera, depth):
    """Cada tomada tem seu próprio referencial. Descarte trilhas que cruzam cortes."""
    n = int(D["n"])
    tracks = D["tracks"][D["cls"] == FUNDO]
    seen = np.isfinite(tracks).all(axis=-1)
    shots = lens.shots(n)
    first = shots[seen.argmax(axis=1)]
    last = shots[n - 1 - seen[:, ::-1].argmax(axis=1)]
    good = (first == last) & seen.any(axis=1)
    if "t" in camera:
        good &= (camera["d"] < 2.5).sum(1) >= 6
        X = camera["X"]
    else:
        X = spin_points(tracks.astype(float), lens, camera, depth)
    good &= np.isfinite(X).all(axis=1)
    present = np.bincount(first[good], minlength=int(shots[-1])+1) > 0
    return dict(tipo="cenario", pontos=X[good], tomada_por_ponto=first[good],
                estado=np.where(present[shots], "medida", "ausente").tolist())

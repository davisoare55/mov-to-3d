"""Fundo difícil: desfocado, escuro ou quase todo coberto por gente.

A leitura comum de pontos procura cantos nítidos. Com a lente aberta o fundo vira manchas e os
cantos que sobram são da roupa ou da borda da pessoa, que andam com ela. Aqui a gente que ocupa a
cena é recortada em todos os quadros e o fundo é lido em baixa resolução, com o contraste de cada
pedaço igualado: uma mancha de luz vira um ponto tão bom quanto uma quina.
Só entra quando a câmera comum não fecha o trecho.
"""
import hashlib
from areas_progress import measured, report
from pathlib import Path

import cv2
import numpy as np

LINES = 640          # altura da imagem em que as manchas são seguidas
LIFE = 75            # quadros: além disso o ponto escorrega
MANY = 170
FLOW = dict(winSize=(25, 25), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01), minEigThreshold=1e-5)


def crowd(frames, found, cuts=(), least=.012, tick=lambda: None):
    """Recorte por quadro da gente grande na cena. found: achados de "person" nas buscas por segundo."""
    import areas_dense as D
    from areas_sensor import MODELS
    from areas_target import unpack
    n, size = len(frames), frames[0].shape[1::-1]
    out = np.zeros((n, *size[::-1]), bool)
    anchors = {}
    for f, rows in unpack(found, size).items():
        big = [m for m, s in rows if s > .45 and m.mean() > least]
        if big:
            anchors[f] = np.any(big, 0)
    if not anchors:
        return out
    model = D.predictor(MODELS)
    for lo, hi in zip([0, *cuts], [*cuts, n]):
        here = {f: m for f, m in anchors.items() if lo <= f < hi}
        if here:
            masks, _ = D.follow(model, frames, here, lo, hi, tick)
            for f, m in masks.items():
                out[f] = m
    return out


def even(gray, free):
    """Contraste igualado por pedaço, medido só no fundo."""
    g, w = gray.astype(np.float32), free.astype(np.float32)
    blur = lambda x: cv2.GaussianBlur(x, (0, 0), 17)
    s = blur(w) + 1e-3
    mean = blur(g * w) / s
    var = np.maximum(blur(g * g * w) / s - mean**2, 0)
    v = (cv2.GaussianBlur(g, (0, 0), 1.) - mean) / np.sqrt(var + 2.**2)
    return np.uint8(np.clip(128 + 50 * np.where(free, v, 0), 0, 255))


def blobs(frames, hide, cuts=(), lines=None, many=None):
    """Trilhas (P, quadros, 2) em pixels de frames. hide: (quadros, h, w) do que não é cenário."""
    LINES, MANY = lines or globals()["LINES"], many or globals()["MANY"]
    n, (h, w) = len(frames), frames[0].shape[:2]
    k = k_ = LINES / max(h, w)
    leaps = {}
    size = (round(w * k), round(h * k))
    thick = np.ones((15, 15), np.uint8)
    im, free = [], []
    for f in measured(range(n),"Fundo · detecção por quadro|Background · frame detection"):
        g = cv2.resize(cv2.cvtColor(frames[f], cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA)
        m = cv2.resize(hide[f].astype(np.uint8), size, interpolation=cv2.INTER_AREA)
        im.append(even(g, cv2.dilate(m, np.ones((5, 5), np.uint8)) == 0))
        free.append(cv2.dilate(m, thick) == 0)
    shot = np.searchsorted(cuts, np.arange(n), side="right")

    def jump(i, j):
        """Movimento comum entre dois quadros quando o giro é rápido demais para seguir ponto a ponto."""
        from areas_link import features
        both = []
        for f in (i, j):
            g = cv2.cvtColor(frames[f], cv2.COLOR_BGR2GRAY)
            q, d = features(g)
            m = cv2.dilate(hide[f].astype(np.uint8), thick) > 0
            if len(q):
                x, y = np.minimum(q, [w - 1, h - 1]).astype(int).T
                q, d = q[~m[y, x]], d[~m[y, x]]
            both.append((q, d))
        (a, d), (b, e) = both
        if min(len(a), len(b)) < 16:
            return None
        s = d @ e.T
        k = s.argmax(1)
        mutual = s.argmax(0)[k] == np.arange(len(a))
        top = np.partition(-s, 1, 1)[:, :2]
        far = np.sqrt(np.maximum(2 + 2 * top, 0))
        k0 = np.flatnonzero(mutual & (far[:, 0] < .9 * far[:, 1]))
        if len(k0) < 10:
            return None
        cv2.setRNGSeed(0)
        A, ok = cv2.estimateAffinePartial2D(a[k0], b[k[k0]], method=cv2.RANSAC, ransacReprojThreshold=8., maxIters=20000)
        if A is None or ok.sum() < 8 or not .7 < np.hypot(A[0, 0], A[1, 0]) < 1.4:
            return None
        A[:, 2] *= k_
        return A

    def step(i, j, cur):
        q, a, _ = cv2.calcOpticalFlowPyrLK(im[i], im[j], cur[:, None].copy(), None, **FLOW)
        r, b, _ = cv2.calcOpticalFlowPyrLK(im[j], im[i], q, None, **FLOW)
        ok = (a[:, 0] > 0) & (b[:, 0] > 0) & (np.linalg.norm(r[:, 0] - cur, axis=1) < .4)
        q = q[:, 0]
        miss = np.flatnonzero(~ok)
        if len(miss):         # os perdidos tentam de novo a partir do movimento comum
            A = None
            if ok.sum() >= 8:
                A, good = cv2.estimateAffine2D(cur[ok], q[ok], method=cv2.RANSAC, ransacReprojThreshold=3.)
            if A is None or good.sum() < 20:
                far = leaps[i, j] = leaps[i, j] if (i, j) in leaps else jump(i, j)
                if far is not None:
                    A, ok, miss = far, np.zeros(len(cur), bool), np.arange(len(cur))
            if A is not None:
                at = (cur[miss] @ A[:, :2].T + A[:, 2]).astype(np.float32)
                more = dict(FLOW, maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
                q2, a, _ = cv2.calcOpticalFlowPyrLK(im[i], im[j], cur[miss][:, None].copy(), at[:, None].copy(), **more)
                r2, b, _ = cv2.calcOpticalFlowPyrLK(im[j], im[i], q2, cur[miss][:, None].copy(), **more)
                fine = (a[:, 0] > 0) & (b[:, 0] > 0) & (np.linalg.norm(r2[:, 0] - cur[miss], axis=1) < .4)
                q[miss[fine]], ok[miss[fine]] = q2[fine, 0], True
        ok &= (q >= 3).all(1) & (q[:, 0] < size[0] - 4) & (q[:, 1] < size[1] - 4)
        x, y = q.clip(0, [size[0] - 1, size[1] - 1]).astype(int).T
        return q, ok & free[j][y, x]

    rows, born = [], []
    # Para a frente, com plantio onde faltar ponto.
    for i in measured(range(n),"Fundo · ida em quadros|Background · forward frames"):
        live = [a for a in range(len(rows)) if np.isfinite(rows[a][i, 0]) and i - born[a] < LIFE]
        if i % 5 == 0 or len(live) < .4 * MANY:
            m = free[i].astype(np.uint8)
            m[:6] = m[-6:] = 0
            m[:, :6] = m[:, -6:] = 0
            gap = max(6., .55 * np.sqrt(m.sum() / MANY))
            for a in live:
                cv2.circle(m, tuple(map(int, rows[a][i])), int(gap), 0, -1)
            p = cv2.goodFeaturesToTrack(im[i], MANY, .01, gap, mask=m, blockSize=11) if m.any() else None
            for q in (p[:, 0] if p is not None else ()):
                r = np.full((n, 2), np.nan, np.float32)
                r[i] = q
                live.append(len(rows)); rows.append(r); born.append(i)
        if i + 1 < n and shot[i] == shot[i + 1] and live:
            q, ok = step(i, i + 1, np.float32([rows[a][i] for a in live]))
            for a, p, good in zip(live, q, ok):
                if good:
                    rows[a][i + 1] = p
    # E para trás, todos juntos.
    for i in measured(range(n - 1, 0, -1),"Fundo · volta em quadros|Background · backward frames"):
        if shot[i] != shot[i - 1]:
            continue
        live = [a for a in range(len(rows)) if born[a] >= i and born[a] - i < LIFE and np.isfinite(rows[a][i, 0])]
        if live:
            q, ok = step(i, i - 1, np.float32([rows[a][i] for a in live]))
            for a, p, good in zip(live, q, ok):
                if good:
                    rows[a][i - 1] = p
    T = np.array(rows, np.float32).reshape(-1, n, 2)
    T = T[np.isfinite(T[..., 0]).sum(1) >= 5]
    return (T + .5) / k - .5


def turn(a, b, w):
    """Giro que leva as direções a até b."""
    U, _, V = np.linalg.svd((a * w[:, None]).T @ b)
    return V.T @ np.diag([1, 1, np.linalg.det(V.T @ U.T)]) @ U.T


def pair(p, q, f, c, rng):
    """Giro e zoom entre dois quadros vizinhos, sem se deixar levar por quem se mexe."""
    def ray(u, z=1.):
        r = np.c_[(u - c) / (f * z), np.ones(len(u))]
        return r / np.linalg.norm(r, axis=1, keepdims=True)
    a, best = ray(p), None

    def miss(R, z):
        P = a @ R.T
        return np.linalg.norm(P[:, :2] / P[:, 2:] * f * z + c - q, axis=1)
    for _ in range(60):
        h = rng.choice(len(p), 2, False)
        z = np.linalg.norm(q[h[0]] - q[h[1]]) / max(np.linalg.norm(p[h[0]] - p[h[1]]), 1)
        if not .7 < z < 1.4:
            continue
        R = turn(a[h], ray(q[h], z), np.ones(2))
        e = miss(R, z)
        v = (1 / (1 + (e / 3)**2)).sum()
        if best is None or v > best[0]:
            best = v, R, z, e
    if best is None:
        return None
    _, R, z, e = best
    for _ in range(15):
        w = 1 / (1 + (e / 1.5)**2)
        P = a @ R.T
        m = P[:, :2] / P[:, 2:] * f
        z = float((w[:, None] * m * (q - c)).sum() / (w[:, None] * m * m).sum())
        R = turn(a, ray(q, z), w)
        e = miss(R, z)
    return R, z


def chain(O, f, c, shots):
    """Partida: giro e zoom de cada quadro, somando os passos entre vizinhos."""
    n = O.shape[1]
    rng = np.random.default_rng(0)
    R, z, last = np.tile(np.eye(3), (n, 1, 1)), np.ones(n), (np.eye(3), 1.)
    for i in range(1, n):
        if shots[i] != shots[i - 1]:
            last = np.eye(3), 1.
            continue
        s = np.isfinite(O[:, i, 0]) & np.isfinite(O[:, i - 1, 0])
        got = pair(O[s, i - 1], O[s, i], f, c, rng) if s.sum() >= 8 else None
        last = got or last                     # sem ponto, segue o embalo
        R[i], z[i] = last[0] @ R[i - 1], z[i - 1] * last[1]
    return R, z


def joint(O, lens, R, z, seen, robust=(8, 4, 2, 1.2), rounds=8, ease=(.5, .007), loose=.02):
    """Giro, zoom e direção de cada ponto resolvidos juntos.

    Um de cada vez a conta anda devagar demais: com a lente mudando, pontos e quadros se
    acomodam uns aos outros e param longe da resposta. A distância focal média do trecho fica perto
    da partida: giro puro quase não a mede. loose: essa folga, em log. ease: giro (graus) e zoom (log)
    por quadro ao quadrado; zoom mais solto inventa saltos de 1 quadro onde há poucas leituras.
    """
    import scipy.sparse as sp
    import areas_solve as S
    count, n = seen.shape
    p, t = np.nonzero(seen)
    o = np.argsort(t, kind="stable")
    p, t = p[o], t[o]
    xy = O[p, t] - lens.c
    F = lens.f * np.asarray(z, float)
    f0, firm = np.log(F).mean(), 50 / loose**2
    first = [0, *(int(c) for c in lens.cuts)]

    q = np.c_[xy / F[t, None], np.ones(len(p))]
    b = np.einsum("kji,kj->ki", R[t], q / np.linalg.norm(q, axis=1, keepdims=True))
    m, w = np.zeros((count, 3)), np.ones(len(p))
    m[:, 2] = 1.
    for _ in range(6):
        v = np.stack([np.bincount(p, w * b[:, a], minlength=count) for a in range(3)], 1)
        s = np.linalg.norm(v, axis=1)
        m[s > 0] = v[s > 0] / s[s > 0, None]
        w = 1 / (1 + (np.linalg.norm(b - m[p], axis=1) * F[t] / 3)**2)
    A = S._accel(n, lens.cuts)
    A = A.T @ A
    sig = np.r_[[np.radians(ease[0])] * 3, ease[1]]
    spots = np.arange(n) * 4

    def look(R, F, m):
        Q = np.einsum("kij,kj->ki", R[t], m[p])
        uv = Q[:, :2] / np.maximum(Q[:, 2:], 1e-3) * F[t, None]
        return Q, uv, uv - xy

    def cost(R, F, m, c):
        e = look(R, F, m)[2]
        x = np.c_[[S.rvec(a) for a in R], np.log(F)]
        return (c * c * np.log1p((e**2).sum(1) / c**2).sum() + sum(x[:, a] @ A @ x[:, a] / sig[a]**2 for a in range(4))
                + (x[:, 3].mean() - f0)**2 * firm)
    lam = 1e-4
    for c in robust:
        now = cost(R, F, m, c)
        for _ in range(rounds):
            Q, uv, e = look(R, F, m)
            w = 1 / (1 + (e**2).sum(1) / c**2)
            u, v = uv.T
            f = F[t]
            Gu = np.stack([-u * v / f, f + u * u / f, -v, u], 1)
            Gv = np.stack([-f - v * v / f, u * v / f, u, v], 1)
            a0 = np.where(np.abs(m[:, :1]) < .7, [[1., 0, 0]], [[0, 1., 0]])
            t1 = np.cross(m, a0)
            t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
            B = np.stack([t1, np.cross(m, t1)], 2)
            RB = np.einsum("kij,kjl->kil", R[t], B[p])
            g = (f / np.maximum(Q[:, 2], 1e-3))[:, None]
            Xu = g * (RB[:, 0] - RB[:, 2] * (u / f)[:, None])
            Xv = g * (RB[:, 1] - RB[:, 2] * (v / f)[:, None])
            V = np.stack([np.bincount(p, w * (Xu[:, i] * Xu[:, j] + Xv[:, i] * Xv[:, j]), minlength=count)
                          for i in range(2) for j in range(2)], 1).reshape(-1, 2, 2)
            V += np.eye(2) * (lam * np.trace(V, axis1=1, axis2=2)[:, None, None] + 1e-3)
            Vi = np.linalg.inv(V)
            gp = np.stack([np.bincount(p, w * (Xu[:, i] * e[:, 0] + Xv[:, i] * e[:, 1]), minlength=count) for i in range(2)], 1)
            W = w[:, None, None] * (Gu[:, :, None] * Xu[:, None] + Gv[:, :, None] * Xv[:, None])
            row = np.broadcast_to((4 * t[:, None] + np.arange(4))[:, :, None], W.shape)
            col = np.broadcast_to((2 * p[:, None] + np.arange(2))[:, None], W.shape)
            Y = sp.csr_matrix(((W @ np.linalg.cholesky(Vi)[p]).ravel(), (row.ravel(), col.ravel())), (4 * n, 2 * count))
            H = -(Y @ Y.T).toarray()
            x = np.c_[[S.rvec(a) for a in R], np.log(F)]
            G = np.zeros((n, 4))
            for a in range(4):
                G[:, a] = np.bincount(t, w * (Gu[:, a] * e[:, 0] + Gv[:, a] * e[:, 1]), minlength=n) + A @ x[:, a] / sig[a]**2
                H[np.ix_(spots + a, spots + a)] += A / sig[a]**2
                for j in range(4):
                    H[spots + a, spots + j] += np.bincount(t, w * (Gu[:, a] * Gu[:, j] + Gv[:, a] * Gv[:, j]), minlength=n)
            H[np.ix_(spots + 3, spots + 3)] += firm / n**2
            G[:, 3] += (x[:, 3].mean() - f0) * firm / n
            back = np.einsum("pij,pj->pi", Vi, gp)
            pull = (W * back[p][:, None]).sum(2)
            rhs = np.stack([np.bincount(t, pull[:, a], minlength=n) for a in range(4)], 1) - G
            d = np.arange(4 * n)
            H[d, d] += 1e-6 + lam * np.abs(H[d, d])
            for i in first:                    # cada tomada começa de frente
                k = np.arange(4 * i, 4 * i + 3)
                H[k] = 0
                H[:, k] = 0
                H[k, k] = 1
                rhs[i, :3] = 0
            dx = np.linalg.solve(H, rhs.ravel()).reshape(n, 4)
            push = (W * dx[t][:, :, None]).sum(1)
            dp = -np.einsum("pij,pj->pi", Vi, gp + np.stack([np.bincount(p, push[:, j], minlength=count) for j in range(2)], 1))
            R2, F2 = S.rodrigues(dx[:, :3]) @ R, F * np.exp(np.clip(dx[:, 3], -.5, .5))
            m2 = m + np.einsum("pij,pj->pi", B, dp)
            m2 /= np.linalg.norm(m2, axis=1, keepdims=True)
            new = cost(R2, F2, m2, c)
            if new < now:
                done = now - new < 1e-4 * now
                R, F, m, now, lam = R2, F2, m2, new, max(lam / 5, 1e-7)
                if done:
                    break
            else:
                lam *= 10
    return R, F, m


def errors(O, lens, R, F, m):
    with np.errstate(all="ignore"):
        P = np.einsum("tij,pj->pti", R, m)
        e = np.linalg.norm(P[..., :2] / P[..., 2:] * F[None, :, None] + lens.c - O, axis=-1)
    return np.where(P[..., 2] > 1e-3, e, np.inf) + 0 * O[..., 0]


def settle(O, lens, start=None):
    """Ajuste com limpeza: trilha que não anda com o resto do cenário sai. Prova em leituras guardadas."""
    n = O.shape[1]
    seen = np.isfinite(O[..., 0])
    hold = np.random.default_rng(0).random(seen.shape) < .12
    use = seen & ~hold
    R, z = start or chain(np.where(use[..., None], O, np.nan), lens.f, lens.c, lens.shots(n))
    robust = (8, 4, 2, 1.2)
    good = seen
    for limit in (6, 3, None):
        R, F, m = joint(O, lens, R, z, use, robust)
        z, robust = F / lens.f, (1.2,)
        e = errors(O, lens, R, F, m)
        if limit:
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    typical = np.nanmedian(np.where(use, e, np.nan), 1)
            good = seen & (typical < limit)[:, None] & (e < 2.5 * limit)
            use = good & ~hold
    proof = e[hold & seen & (typical < 3)[:, None]]     # trilhas escolhidas só pelas leituras que a conta viu
    kept = float((typical < 3).sum() / max(np.isfinite(typical).sum(), 1))
    R, F, m = joint(O, lens, R, z, good, robust)    # no fim, as guardadas também ajudam
    e = np.where(good, errors(O, lens, R, F, m), np.nan)
    return R, F, e, proof, kept


def lens_of_motion(O, lens, world, zoom, log=print, step=1.25, few=2500, least=.02, same=.01):
    """Distância focal sem o zoom, escolhida pelo passeio da câmera.

    Com teleobjetiva a foto engana: todas dizem uma lente comum, e a maioria errada venceria. Cada lente
    entre a menor e a maior sugeridas é testada em leituras que a conta não viu; a foto só desempata.
    """
    import areas_solve as S
    size = 2 * lens.c
    K, at = world["depth_K"], world["depth_frames"].astype(int)
    tips = np.sqrt(K[:, 0, 0] * size[0] * K[:, 1, 1] * size[1]) / zoom[at]
    photo = float(np.exp(np.median(np.log(tips))))
    n, rng = O.shape[1], np.random.default_rng(0)
    long = np.flatnonzero(np.isfinite(O[..., 0]).sum(1) >= 8)
    if len(long) < 60:
        return photo
    P = O[rng.permutation(long)[:few]]
    seen = np.isfinite(P[..., 0])
    hold = rng.random(seen.shape) < .12
    use = seen & ~hold
    part = np.where(use[..., None], P, np.nan)
    marks = {}

    def mark(k):
        if k not in marks:
            report(f"Lente · hipótese {len(marks)+1}|Lens · candidate {len(marks)+1}")
            own = S.Lens(size, photo * step**k)
            own.cuts = lens.cuts
            R, z = chain(part, own.f, own.c, own.shots(n))
            e = errors(P, own, *joint(P, own, R, z, use, (3,), 6))[hold & seen]
            marks[k] = float(np.log1p((np.where(np.isfinite(e), e, 1e3) / 3)**2).mean())
        return marks[k]
    lo, hi = (int(np.floor(np.log(x / photo) / np.log(step))) - 1 for x in (tips.min(), tips.max()))
    for k in range(lo, hi + 4):
        mark(k)
    while min(marks, key=marks.get) in (min(marks), max(marks)) and len(marks) < 24:      # o melhor está na ponta: procura além dela
        mark(max(marks) + 1 if min(marks, key=marks.get) == max(marks) else min(marks) - 1)
    best = min(marks.values())
    if marks[0] < best * (1 + least):
        return photo
    k = min((k for k in marks if marks[k] < best * (1 + same)), key=abs)
    log(f"Lente: a foto dizia {photo:.0f} px, o movimento da câmera diz {photo * step**k:.0f} px")
    return photo * step**k


def rescue(read, background, links, world, lens, known, cache=None, log=print, kit=None):
    """Câmera que gira e muda o zoom diante de um fundo difícil.

    read(): (quadros, escala). known: a distância focal foi informada. Devolve as contas ou None.
    """
    from areas_link import merge
    from areas_sensor import digest, load_part, save_part
    people = next((d for x, d in world.get("gente") or () if x == "person"), None)
    if people is None:
        return None
    n, size = int(background["n"]), np.asarray(background["size"])
    code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    path = Path(cache) / f"fundo-{digest(code, n, [int(c) for c in lens.cuts], lens.f if known else 0, background['tracks'], np.asarray(links), world['depth_K'], *([background['zoom_digital']] if 'zoom_digital' in background else []))}.npz" if cache else None
    z = load_part(path) if path and path.is_file() else None
    if z is not None:
        log("Fundo difícil reaproveitado")
        return dict(z, focal=float(z["focal"]))
    log("Fundo difícil: lendo de novo, sem a gente")
    kit = kit or {}
    frames, scale = (kit["frames"], kit["scale"]) if "frames" in kit else read()
    report("Fundo · isolando pessoas|Background · isolating people")
    hide = kit["crowd"] if "crowd" in kit else crowd(frames, people, lens.cuts)
    T = (blobs(frames, hide, lens.cuts) + .5) / scale - .5
    del frames
    links = np.array(links, np.float32).reshape(-1, n, 2)
    if len(links):
        p, f = np.nonzero(np.isfinite(links[..., 0]))
        x, y = np.clip((links[p, f] + .5) * scale - .5, 0, [hide.shape[2] - 1, hide.shape[1] - 1]).astype(int).T
        out = hide[f, y, x]
        links[p[out], f[out]] = np.nan
        links = links[np.isfinite(links[..., 0]).sum(1) >= 2]
    O = merge(dict(tracks=T.astype(np.float32), cls=np.zeros(len(T), int)), links)["tracks"].astype(float)
    if len(O) < 30:
        return None
    import areas_solve as S
    punch = background.get("zoom_digital", np.ones(n))
    O = (O - lens.c) / punch[None, :, None] + lens.c
    f = lens.f
    R, z = chain(O, f, lens.c, lens.shots(n))
    if not known:                              # a lente da foto depende do zoom, e o zoom quase não depende dela
        f = lens_of_motion(O, lens, world, z, log)
        R, z = chain(O, f, lens.c, lens.shots(n))
    own = S.Lens(size, f)
    own.cuts = lens.cuts
    report("Câmera · ajuste de rotação e zoom|Camera · fitting rotation and zoom")
    R, F, e, proof, kept = settle(O, own, (R, z))
    # A referência é a lente típica do trecho: assim o resto das contas trabalha em pixels de tamanho parecido.
    focal = float(lens.f) if known else float(np.median(F))
    out = dict(tracks=((O - lens.c) * punch[None, :, None] + lens.c).astype(np.float32), R=R, zoom=F / focal * punch, focal=np.array(focal), d=(e * punch).astype(np.float32), prova=proof, firmes=np.array(kept))
    if path:
        save_part(path, out, fast=True)
    return dict(out, focal=focal)


def camera(found, lens, depth=None):
    """As contas do resgate no formato das outras câmeras."""
    import areas_solve as S
    state, err, good = S.quality(found["d"].astype(float))
    n, proof = len(found["zoom"]), found["prova"]
    g = lens.shots(n)
    support = float(np.mean(proof < 2.5)) if len(proof) else 0.
    takes = [dict(quadros=[int(fr[0]), int(fr[-1])], movimento="gira", teste_px={"gira": round(float(np.median(proof)), 3)} if len(proof) else {},
                  pontos_teste=int(len(proof)), apoio=round(support, 3),
                  ressalva="amostra insuficiente" if len(proof) < 30 else "fundo inconsistente ou móvel" if support < .75 or found["firmes"] < .4 else None)
             for fr in (np.flatnonzero(g == s) for s in np.unique(g))]
    out = dict(tipo="camera", R=found["R"], zoom=found["zoom"], estado=state, erro_px=err, pontos=good, d=found["d"].astype(float),
               movimento="gira", tomadas=takes, teste_px=takes[0]["teste_px"], fundo="manchas")
    return out

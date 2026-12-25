"""De que lado fica o alto, mesmo quando o piso não aparece.

O GeoCalib lê a direção da gravidade em imagens soltas. Aqui ele olha quadros espalhados por cada
tomada, a câmera já resolvida leva todas as leituras ao mundo e a mediana descarta as que erraram.
Leituras que não concordam entre si não valem.
Lente muito fechada quase não mostra a inclinação: cada leitura pesa pela própria incerteza,
separada em giro lateral e inclinação, e tomadas com zoom são lidas também onde a lente mais abre.
walked() firma inclinação e altura pelo caminho dos pés de quem anda na cena.
"""
from pathlib import Path

import numpy as np

LOOKS = 12          # quadros por tomada
SHOTS = 6           # tomadas consultadas, as mais longas
SURE = 3            # leituras vizinhas erram juntas: a média vale no máximo por estas tantas


def middle(G, rounds=30):
    """Mediana de direções: resiste a leituras erradas."""
    m = G.mean(0)
    for _ in range(rounds):
        w = 1 / np.maximum(np.linalg.norm(G - m, axis=1), 1e-3)
        m = (w[:, None] * G).sum(0) / w.sum()
        m /= np.linalg.norm(m)
    return m, np.degrees(np.arccos(np.clip(G @ m, -1, 1)))


def read(video, frames, focal, model=None):
    """Por quadro: direção do alto na câmera (X direita, Y baixo, Z frente) e incerteza do giro lateral e da inclinação, em graus."""
    import cv2
    import torch
    from areas_sensor import MODELS
    path = model or Path(MODELS) / "geocalib-pinhole.tar"
    if not Path(path).is_file():
        raise RuntimeError("Falta o modelo geocalib-pinhole.tar, que mede o horizonte")
    from geocalib import GeoCalib
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    net = GeoCalib(str(path)).to(device)
    cap, out = cv2.VideoCapture(str(video)), []
    try:
        for f, px in zip(frames, focal):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
            ok, im = cap.read()
            if not ok:
                out.append(np.full(5, np.nan))
                continue
            k = 540 / min(im.shape[:2])
            im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            x = torch.tensor(im[..., ::-1].copy() / 255., dtype=torch.float32, device=device).permute(2, 0, 1)
            q = net.calibrate(x, priors={"focal": torch.tensor(px * k, dtype=torch.float32, device=device)})
            sure = [np.degrees(float(q[k + "_uncertainty"].reshape(-1)[0])) for k in ("roll", "pitch")]
            out.append(np.r_[q["gravity"].vec3d[0].float().cpu().numpy(), sure])
    finally:
        cap.release()
    return np.array(out, float)


def looks(shot, focal):
    """Quadros espalhados pela tomada; se há zoom, metade vem de onde a lente mais abre."""
    ids = np.flatnonzero(shot)
    spread = lambda v, k: v[np.linspace(0, len(v) - 1, min(k, len(v))).round().astype(int)]
    f = focal[ids]
    if f.max() < 1.5 * f.min():
        return spread(ids, LOOKS)
    return np.unique(np.r_[spread(ids, LOOKS // 2), spread(ids[f <= 1.15 * f.min()], LOOKS // 2)])


def choose(shots, focal):
    """{tomada: quadros consultados}, nas tomadas mais longas."""
    ids, size = np.unique(shots, return_counts=True)
    return {int(s): looks(shots == s, focal) for s in ids[np.argsort(-size)[:SHOTS]]}


class Early:
    """Lê o horizonte enquanto os objetos são resolvidos. Serve de leitor para up_by_shot.

    Só vale se o pedido final for igual ao adiantado; se a câmera mudou no caminho, lê de novo.
    """

    def __init__(self, video, first):
        self.video, self.first, self.job = video, int(first), None

    def ask(self, shots, focal):
        from concurrent.futures import ThreadPoolExecutor
        shots, focal = np.asarray(shots), np.asarray(focal, float)
        frames = np.concatenate(list(choose(shots, focal).values()))
        pool = ThreadPoolExecutor(1)
        self.job = frames + self.first, focal[frames], pool.submit(read, self.video, frames + self.first, focal[frames])
        pool.shutdown(wait=False)

    def __call__(self, video, frames, focal):
        if self.job and np.array_equal(self.job[0], frames) and np.array_equal(self.job[1], focal):
            return self.job[2].result()
        return read(video, frames, focal)


def tangent(n):
    """Dois eixos perpendiculares à direção."""
    a = np.cross(n, [0., 0., 1.] if abs(n[2]) < .9 else [1., 0., 0.])
    a /= np.linalg.norm(a)
    return np.stack([a, np.cross(n, a)])


def weigh(G, axis, sure, rounds=20):
    """Junta as leituras pelo que cada uma sabe. Devolve direção, informação (2x2, 1/rad²) nos eixos e desvio de cada uma."""
    n, _ = middle(G)
    a = np.cross(axis, G)                                   # giro lateral
    a /= np.maximum(np.linalg.norm(a, axis=1), 1e-6)[:, None]
    J = np.stack([a, np.cross(G, a)], 1) / np.radians(np.maximum(sure, 1.))[..., None]
    for _ in range(rounds):
        T = tangent(n)
        e = np.einsum("tij,tj->ti", J, G - n)
        w = 1 / np.maximum(1, np.linalg.norm(e, axis=1) / 1.5)
        K = J @ T.T
        A = np.einsum("t,tij,tik->jk", w, K, K)
        n = n + np.linalg.solve(A + 1e-9 * np.eye(2), np.einsum("t,tij,ti->j", w, K, e)) @ T
        n /= np.linalg.norm(n)
    away = np.degrees(np.arccos(np.clip(G @ n, -1, 1)))
    return n, A * min(1., SURE / len(G)), away


def segments(video, frames):
    """Traços retos longos de cada quadro: lista de [x1, y1, x2, y2] em pixels."""
    import cv2
    find, cap, out = cv2.createLineSegmentDetector(), cv2.VideoCapture(str(video)), []
    try:
        for f in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
            ok, im = cap.read()
            got = find.detect(cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (0, 0), min(im.shape[:2]) / 1080))[0] if ok else None
            q = np.zeros((0, 4)) if got is None else np.asarray(got, float).reshape(-1, 4)
            out.append(q[np.linalg.norm(q[:, 2:] - q[:, :2], axis=1) > min(im.shape[:2]) / 12] if ok else q)
    finally:
        cap.release()
    return out


def crossing(n, S, W):
    """Quanto os traços, deitados no nível n, caem em duas direções em esquadro. Devolve nota e a menor das duas partes."""
    T, d = tangent(n), np.cross(S, n)
    w = np.where(np.linalg.norm(d, axis=1) > .15, W, 0)      # traço vertical não tem direção no chão
    if w.sum() <= 0:
        return 0., 0.
    a = np.degrees(np.arctan2(d @ T[1], d @ T[0]))
    h = np.bincount((np.mod(a, 90) * 4).astype(int) % 360, w, 360)
    h = np.convolve(np.r_[h[-8:], h, h[:8]], np.exp(-.5 * (np.arange(-8, 9) / 3) ** 2), "valid")
    x = a - h.argmax() / 4
    on = np.abs(np.mod(x + 45, 90) - 45) < 1
    side = np.mod(np.round(x / 90), 2)
    return float(h.max() / w.sum()), float(min((w * on * (side == k)).sum() for k in (0, 1)) / w.sum())


def fit_lines(g, S, W, px=2.):
    """Melhores encaixes de duas direções em esquadro nos traços, com o erro em pixels: [(custo, nível)] do melhor ao pior."""
    from scipy.optimize import least_squares
    T, turn = tangent(g), np.radians(np.arange(0, 90, 1.))
    def axes(x):
        m = g + x[0] * T[0] + x[1] * T[1]
        m /= np.linalg.norm(m)
        u = np.cos(x[2]) * T[0] + np.sin(x[2]) * T[1]
        u -= (u @ m) * m
        u /= np.linalg.norm(u)
        return m, np.stack([u, np.cross(m, u)])
    def miss(x):
        e = (np.abs(S @ axes(x)[1].T) * W[:, None]).min(1) / px     # desvio na ponta do traço
        return np.sqrt(np.log1p(e * e))
    found = []
    for a in np.radians(np.arange(-3, 3.1, 1.5)):
        for b in np.radians(np.arange(-3, 3.1, 1.5)):
            t = min(turn, key=lambda t: (miss([a, b, t]) ** 2).sum())
            fit = least_squares(miss, [a, b, t], x_scale=.01, max_nfev=60)
            found.append((2 * fit.cost, axes(fit.x)[0]))
    out = []
    for c, m in sorted(found, key=lambda r: r[0]):
        if all(m @ q < np.cos(np.radians(.5)) for _, q in out):
            out.append((c, m))
    return out


def squared(n, S, W):
    """Firma o nível pelas linhas em esquadro da cena (campo, quadra, rua, ladrilho). None sem prova clara."""
    if len(S) < 20:
        return None
    T, near = tangent(n), np.radians(np.arange(-5, 5.01, .5))
    def tip(a, b):
        v = n + a * T[0] + b * T[1]
        return v / np.linalg.norm(v)
    usual = np.median([crossing(tip(a, b), S, W)[0] for a in near for b in near])
    fits = fit_lines(n, S, W)
    cost, m = fits[0]
    score, least = crossing(m, S, W)
    alone = len(fits) < 2 or fits[1][0] >= 1.25 * cost        # dois níveis quase tão bons: as linhas não decidem
    return (m, score) if alone and m @ n > np.cos(np.radians(5)) and least >= .15 and score >= max(.4, 1.6 * usual) else None


def up_by_shot(result, video, reader=read, lines=None):
    """{tomada: dict(n, dispersao, quadros, eixos, firmeza)} no mundo do resultado."""
    if lines is None and (reader is read or isinstance(reader, Early)):
        lines = segments
    m = result["mundo"]
    shots, R = np.asarray(m["tomada"]), np.asarray(m["rotacao_camera"], float)
    focal = np.asarray(m["focal_px"], float)
    picks = choose(shots, focal)
    frames = np.concatenate(list(picks.values()))
    got = np.asarray(reader(video, frames + int(result["primeiro_quadro"]), focal[frames]), float)
    world = np.einsum("tij,tj->ti", R[frames], got[:, :3])
    sure = got[:, 3:5] if got.shape[1] >= 5 else np.full((len(got), 2), 5.)
    out, at = {}, 0
    for s, fr in picks.items():
        k = np.arange(at, at + len(fr))
        at += len(fr)
        k = k[np.isfinite(world[k]).all(1) & np.isfinite(sure[k]).all(1)]
        if len(k) < 3:
            continue
        n, info, away = weigh(world[k], R[frames[k], :, 2], sure[k])
        w = 1 / np.maximum(sure[k], 1.).max(1) ** 2
        o = np.argsort(away)
        spread = float(away[o][np.searchsorted(np.cumsum(w[o]), w.sum() / 2)])     # mediana com o peso de cada leitura
        if spread <= 8:
            out[s] = dict(n=n, dispersao=spread, quadros=len(k), eixos=tangent(n), firmeza=info)
            if lines is None:
                continue
            S, W, mid = [], [], np.asarray(result["tamanho"], float) / 2
            for f, q in zip(fr, lines(video, fr + int(result["primeiro_quadro"]))):
                a, b = (np.c_[(q[:, c] - mid) / focal[f], np.ones(len(q))] @ R[f].T for c in ([0, 1], [2, 3]))
                c = np.cross(a, b)
                S.append(c / np.maximum(np.linalg.norm(c, axis=1), 1e-12)[:, None])
                W.append(np.minimum(np.linalg.norm(q[:, 2:] - q[:, :2], axis=1), mid.min()))
            got_ = squared(n, np.concatenate(S), np.concatenate(W))
            if got_:
                out[s].update(n=got_[0], eixos=tangent(got_[0]), firmeza=np.eye(2) / np.radians(.3) ** 2, esquadro=round(got_[1], 2))
    return out


STAND = 1.35        # cabeça acima dos pés, na unidade da cena, de quem está de pé
STEP = 30           # quadros vizinhos repetem a mesma passada e o mesmo erro de distância
FAR = .03           # erro da distância da cabeça; vira erro de altura quando a câmera está alta


def walked(result, body, score, shot, up):
    """Chão pelo caminho dos pés: a cabeça já medida dá a distância, o pé na imagem dá a direção.

    Só vale para quem fica de pé e percorre bem mais que o tamanho de uma cama ou palco pequeno.
    Devolve dict(n, altura, quadros, percurso, sobra) ou None.
    """
    m = result["mundo"]
    n_all, size = int(result["quadros"]), np.asarray(result["tamanho"], float)
    shots, R, eye = np.asarray(m["tomada"]), np.asarray(m["rotacao_camera"], float), np.asarray(m["origem_camera"], float)
    focal, best = np.asarray(m["focal_px"], float), None
    q = np.asarray(body, float)[:, 27:33, :2]
    inside = ((q > 4) & (q < size - 4)).all(2)
    if score is not None:
        inside &= np.asarray(score)[:, 27:33] >= .3
    for a in result["areas"].values():
        if a.get("nome") != "head" or a["tipo"] != "objeto":
            continue
        at = int(a.get("inicio") or 0)
        head = np.full((n_all, 3), np.nan)
        for i, (c, state) in enumerate(zip(a["mundo"]["centro"], a["estado"])):
            if c is not None and state == "medida":
                head[at + i] = c
        local = np.einsum("tji,tj->ti", R, head - eye)
        with np.errstate(invalid="ignore", divide="ignore"):
            spot = local[:, :2] / local[:, 2:] * focal[:, None] + size / 2
            tall = np.nanmax(q[..., 1], 1) - spot[:, 1]
            same = np.linalg.norm(np.asarray(body, float)[:, 0, :2] - spot, axis=1) < .2 * tall      # o corpo é desta cabeça
        ok = (shots == shot) & np.isfinite(head).all(1) & same & inside[:, 0::2].any(1) & inside[:, 1::2].any(1)
        t = np.flatnonzero(ok)
        if len(t) < 30:
            continue
        ray = np.concatenate([(q[t] - size / 2) / focal[t, None, None], np.ones((len(t), 6, 1))], 2)
        ray = np.einsum("tij,tkj->tki", R[t], ray)
        n, info = up["n"], up["firmeza"]
        T, prior = up["eixos"], up["n"]
        rel = head[t] - eye[t]
        for _ in range(12):
            flat = np.linalg.norm(rel - (rel @ n)[:, None] * n, axis=1)
            down = ray @ n
            reach = flat[:, None] / np.maximum(np.linalg.norm(ray - down[..., None] * n, axis=2), 1e-9)
            drop = np.where(inside[t], down * reach, np.inf)
            k = drop.argmin(1)                              # o pé mais baixo é o que apoia
            foot = eye[t] + ray[np.arange(len(t)), k] * reach[np.arange(len(t)), k, None]
            rise = (head[t] - foot) @ n
            stand = rise >= max(STAND, .85 * np.quantile(rise, .9))
            if stand.sum() < 30:
                break
            X, h = foot[stand], foot[stand] @ n
            H = np.median(h) if _ == 0 else H  # noqa: F821
            tol = np.hypot(.05 * np.median(rise[stand]), FAR * np.median(np.abs(h - eye[t][stand] @ n)))
            A, b = np.zeros((3, 3)), np.zeros(3)
            J = np.c_[X @ T.T, -np.ones(len(X))]
            e = h - H
            w = (1 / np.maximum(1, np.abs(e) / tol) ** 2) / tol ** 2 / STEP
            A += (J * w[:, None]).T @ J
            b -= (J * w[:, None]).T @ e
            A[:2, :2] += info
            b[:2] -= info @ (T @ (n - prior))
            d = np.linalg.solve(A + 1e-9 * np.eye(3), b)
            n = n + d[:2] @ T
            n /= np.linalg.norm(n)
            H += d[2]
        else:
            e, size_ = np.abs(X @ n - H), float(np.median(rise[stand]))
            flat = X - (X @ n)[:, None] * n
            path = float(np.linalg.norm(np.quantile(flat, .95, 0) - np.quantile(flat, .05, 0)))
            row = dict(n=n, ponto=X.mean(0) + (H - X.mean(0) @ n) * n, quadros=int(stand.sum()), percurso=path / size_, sobra=float(np.median(e)) / size_)
            if path >= 2.5 * size_ and np.median(e) <= 1.5 * tol and (best is None or row["quadros"] > best["quadros"]):
                best = row
    return best


def support(P, F, eye, n, tol):
    """Altura da superfície horizontal mais baixa que a cena mostra bem, medida da câmera para baixo."""
    h = (eye - P) @ n
    h = h[h > 0]
    if len(h) < 100:
        return None
    low = np.quantile(h, .98)
    grid = np.arange(0, low + tol, tol / 2)
    near = np.array([(np.abs(h - g) < tol).mean() for g in grid])
    good = np.flatnonzero(near >= max(.05, .4 * near.max()))
    top = good[-1]
    while top > 0 and near[top - 1] > near[top]:        # sobe a rampa até o pico desse degrau
        top -= 1
    return float(np.median(h[np.abs(h - grid[top]) < tol]))

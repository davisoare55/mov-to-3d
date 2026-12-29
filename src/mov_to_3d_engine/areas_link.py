"""Religa o cenário entre momentos distantes.

O seguimento quadro a quadro escorrega um pouco a cada borrão e nunca se corrige: depois de um
giro rápido, todos os pontos antigos estão alguns pixels fora. Aqui o mesmo detalhe é reconhecido
direto de um momento ao outro, sem passar pelo meio, e vira uma trilha com poucas leituras boas.
"""
import os
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np

GAPS = (1, 2, 3, 5, 8, 12, 18)


def features(gray, many=3500):
    even = cv2.createCLAHE(3., (12, 8)).apply(gray)
    kp, d = cv2.SIFT_create(many, contrastThreshold=.01, edgeThreshold=14).detectAndCompute(even, None)
    if d is None or len(kp) < 8:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    p = np.float32([k.pt for k in kp])
    # O mesmo lugar em duas direções contaria como dois pontos.
    _, i = np.unique(np.round(p * 2).astype(int), axis=0, return_index=True)
    d = np.sqrt(d[i] / np.maximum(d[i].sum(1, keepdims=True), 1e-6))
    return p[i], d


def pair(a, b, ratio=.8, limit=1.5):
    """Casamentos dos dois lados que uma mesma câmera explica."""
    (p, d), (q, e) = a, b
    if len(p) < 16 or len(q) < 16:
        return np.zeros((0, 2), int)
    s = d @ e.T
    # One scratch matrix. Avoid an image-sized copy and a full table of
    # 64-bit indices per pair. Tied best matches still fail the ratio test.
    ids = np.arange(len(p))
    top = s.argmax(1)
    reciprocal = s.argmax(0)[top] == ids
    first = s[ids, top]
    s[ids, top] = -np.inf
    second = s.max(1)
    i = np.flatnonzero(reciprocal & (np.maximum(1 - first, 0) < ratio**2 * np.maximum(1 - second, 0)))
    j = top[i]
    if len(i) < 16:
        return np.zeros((0, 2), int)
    cv2.setRNGSeed(0)
    try:
        F, ok = cv2.findFundamentalMat(p[i], q[j], cv2.USAC_MAGSAC, limit, .999, 5000)
    except cv2.error:
        # A locked or purely rotating camera has no parallax, so no single epipolar model exists and
        # OpenCV raises instead of returning nothing. One homography explains every match there.
        F, ok = cv2.findHomography(p[i], q[j], cv2.RANSAC, limit)
    if ok is None:
        return np.zeros((0, 2), int)
    ok = ok.ravel() > 0
    return np.c_[i, j][ok] if ok.sum() >= 15 else np.zeros((0, 2), int)


def same_take(frames, i, least=40):
    """Entre i-1 e i não há corte, só algo que cruzou na frente da lente?

    Um corte pode manter o lugar e trocar o enquadramento: por isso não basta reconhecer a cena dos
    dois lados, o deslocamento tem de ser o que a câmera já vinha fazendo antes e depois.
    """
    n, seen = len(frames), {}

    def look(f):
        if f not in seen:
            seen[f] = features(cv2.cvtColor(frames[f], cv2.COLOR_BGR2GRAY))
        return seen[f]

    def move(a, b):
        if not 0 <= a < b < n:
            return None
        m = pair(look(a), look(b))
        if len(m) < least:
            return None
        cv2.setRNGSeed(0)
        A, ok = cv2.estimateAffinePartial2D(look(a)[0][m[:, 0]], look(b)[0][m[:, 1]], ransacReprojThreshold=3.)
        if A is None or ok.sum() < max(least, .6 * len(m)):
            return None
        c = np.array(frames[a].shape[1::-1]) / 2
        return np.r_[np.log(np.hypot(A[0, 0], A[1, 0])), (A[:, :2] @ c + A[:, 2] - c) / max(frames[a].shape)]
    for a, b in ((i - 2, i + 1), (i - 3, i + 2), (i - 4, i + 4)):
        got = move(a, b)
        if got is None:
            continue
        side = [v / 4 for v in (move(a - 4, a), move(b, b + 4)) if v is not None]
        if not side:
            continue
        went = np.mean(side, 0) * (b - a)
        return bool((abs(got - went) < np.maximum([.02, .025, .025], abs(went))).all())
    return False


def relink(grays, scale, hide=None, cuts=(), step=6, least=3, most=220):
    """Trilhas (P, quadros, 2) em pixels do vídeo, com leitura só nos quadros-chave.

    hide(f): máscara do que não é cenário no quadro f, na escala das imagens, ou None.
    """
    n = len(grays)
    keys = np.arange(step // 2, n, step)
    shot = np.searchsorted(cuts, keys, side="right")

    def one(f):
        p, d = features(grays[f])
        m = hide(int(f)) if hide else None
        if m is not None and len(p):
            x, y = np.minimum(p, [m.shape[1] - 1, m.shape[0] - 1]).astype(int).T
            k = ~m[y, x].astype(bool)
            p, d = p[k], d[k]
        return p, d
    if len(keys) < least:
        return np.empty((0, n, 2), np.float32)
    with ThreadPoolExecutor(min(4, os.cpu_count() or 4)) as pool:
        feats = list(pool.map(one, keys))
        jobs = [(a, a + g) for g in GAPS for a in range(len(keys) - g) if shot[a] == shot[a + g]]
        links = list(pool.map(lambda ab: pair(feats[ab[0]], feats[ab[1]]), jobs))
    start = np.r_[0, np.cumsum([len(p) for p, _ in feats])]
    parent = np.arange(start[-1])
    where = [{int(k): int(i)} for k in range(len(keys)) for i in range(start[k], start[k + 1])]

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for (a, b), ij in zip(jobs, links):
        for i, j in ij:
            u, v = root(start[a] + i), root(start[b] + j)
            # Um ponto não pode estar em dois lugares no mesmo quadro.
            if u != v and all(where[v].get(k, x) == x for k, x in where[u].items()):
                if len(where[u]) < len(where[v]):
                    u, v = v, u
                parent[v] = u
                where[u].update(where[v])
    spots = np.concatenate([p for p, _ in feats])
    rows = [where[i] for i in range(len(parent)) if parent[i] == i and len(where[i]) >= least]
    # As de maior alcance corrigem mais; em cada quadro-chave ficam só as melhores.
    reach = np.array([max(w) - min(w) + .1 * len(w) for w in rows])
    full, kept = np.zeros(len(keys), int), []
    for i in np.argsort(-reach, kind="stable"):
        ks = list(rows[i])
        if (full[ks] < most).any():
            full[ks] += 1
            kept.append(rows[i])
    rows = kept
    out = np.full((len(rows), n, 2), np.nan, np.float32)
    for r, w in zip(out, rows):
        for k, i in w.items():
            r[keys[k]] = (spots[i] + .5) / scale - .5
    return out


def merge(data, links, span=60):
    """Junta as trilhas religadas ao fundo. O seguimento comum vale por pedaços curtos; longe, quem manda é o religado."""
    if len(links) < 30:
        return data
    bg = data["cls"] == 0
    O = data["tracks"][bg]
    n = O.shape[1]
    seen = np.isfinite(O[..., 0])
    age = np.arange(n) - seen.argmax(1)[:, None]
    parts = []
    for i in range(int(np.ceil(n / span))):
        k = seen & (age // span == i)
        j = k.sum(1) >= 4
        if j.any():
            parts.append(np.where(k[j][..., None], O[j], np.nan).astype(np.float32))
    new = np.concatenate([*parts, links])
    kept = {k: v for k, v in data.items() if k != "indice_original"}     # as trilhas foram cortadas e religadas: a numeração antiga não vale
    return dict(kept, tracks=np.concatenate([new, data["tracks"][~bg]]),
                cls=np.r_[np.zeros(len(new), data["cls"].dtype), data["cls"][~bg]])

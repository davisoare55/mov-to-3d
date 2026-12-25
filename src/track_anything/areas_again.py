"""Objeto que some e volta: os pontos de antes são achados de novo depois, sem modelo de rede.

Um ponto seguido quadro a quadro morre quando algo passa na frente ou quando o objeto sai da tela, e os
pontos plantados na volta não têm ligação com os antigos. Aqui a estampa do objeto é reconhecida na volta,
dá o lugar aproximado de cada ponto antigo, e o encaixe fino na imagem confirma cada um, ida e volta.
Onde os pontos atravessam sozinhos nada muda.
"""
import cv2
import numpy as np

FEW = 8         # menos pontos que isso atravessando de um quadro ao outro: a ligação se perdeu
BEFORE = 45     # até onde procurar um quadro bom antes da perda
AFTER = 31      # trecho lido depois da volta
STEP = 6
LEAST = 8       # pares de estampa que precisam concordar
TURN = .08      # giro (radianos) ou crescimento a partir do qual a imagem antiga é deformada; abaixo disso a original encaixa melhor


def breaks(O, cuts=()):
    """Perdas de ligação: [(quadro bom antes, quadro da perda, quadros depois)]. Cortes separam tomadas e não contam."""
    seen = np.isfinite(O[..., 0])
    n, alive = seen.shape[1], seen.sum(0)
    weak = np.r_[(seen[:, 1:] & seen[:, :-1]).sum(0) < FEW, False]
    good = alive >= FEW
    out, f = [], 0
    while f < n - 1:
        if not weak[f] or not good[:f+1].any():
            f += 1
            continue
        g = f + 1                       # a volta começa onde os pontos vivem outra vez de um quadro ao outro
        while g < n - 1 and (weak[g] or not good[g]):
            g += 1
        if g >= n - 1:
            break
        if not any(f - BEFORE < c <= g for c in cuts):
            near = np.arange(max(0, f - BEFORE), f + 1)
            top = alive[near].max()
            back = np.arange(g, min(n, g + AFTER), STEP)
            back = back[[good[b] and not any(g < c <= b for c in cuts) for b in back]]
            if top >= FEW and len(back):
                out.append((int(near[alive[near] >= .8 * top][-1]), f, back.tolist()))
        f = g
    return out


def pattern(sift, gray, m):
    x, y, w, h = cv2.boundingRect(m.astype(np.uint8))
    x, y, cut = max(0, x - 8), max(0, y - 8), np.s_[max(0, y - 8):y + h + 8, max(0, x - 8):x + w + 8]
    near = cv2.dilate(m[cut].astype(np.uint8), np.ones((9, 9), np.uint8))
    k, d = sift.detectAndCompute(cv2.createCLAHE(3., (4, 4)).apply(gray[cut]), near)
    return np.float32([v.pt for v in k]).reshape(-1, 2) + np.float32([x, y]), d


def move(a, b):
    """Deformação plana que leva a estampa a até a estampa b, ou None sem acordo suficiente."""
    (pa, da), (pb, db) = a, b
    if da is None or db is None or min(len(pa), len(pb)) < LEAST:
        return None
    pairs = [v[0] for v in cv2.BFMatcher().knnMatch(da, db, k=2) if len(v) > 1 and v[0].distance < .8 * v[1].distance]
    if len(pairs) < LEAST:
        return None
    cv2.setRNGSeed(0)
    M, ok = cv2.estimateAffine2D(pa[[v.queryIdx for v in pairs]], pb[[v.trainIdx for v in pairs]], ransacReprojThreshold=4.)
    if M is None or ok.sum() < LEAST:
        return None
    s = np.linalg.svd(M[:, :2])[1]
    return M if np.linalg.det(M[:, :2]) > 0 and s[1] > .2 and s[0] < 5 else None     # nunca espelhada nem esmagada


def rewind(grays, m, O, scale, j, f, start):
    """Leva as trilhas j do quadro f para trás, um quadro por vez, até start.

    Para quando sobra menos de um terço: poucos pontos numa beirada admitem mais de um giro."""
    h, w = grays[0].shape
    lk = dict(winSize=(17, 17), maxLevel=3)
    p, least = ((O[j, f] + .5) * scale - .5).astype(np.float32), max(6, len(j) / 3)
    for g in range(f - 1, start - 1, -1):
        q, s, _ = cv2.calcOpticalFlowPyrLK(grays[g+1], grays[g], p[:, None], None, **lk)
        r, t, _ = cv2.calcOpticalFlowPyrLK(grays[g], grays[g+1], q, None, **lk)
        q, r = q[:, 0], r[:, 0]
        i = np.clip(np.nan_to_num(q), 0, [w - 1, h - 1]).astype(int)
        ok = (s.ravel() > 0) & (t.ravel() > 0) & (np.linalg.norm(r - p, axis=1) < .8) & m[g][i[:, 1], i[:, 0]] & ~np.isfinite(O[j, g, 0])
        j, p = j[ok], q[ok]
        if len(j) < least:
            return
        O[j, g] = (p + .5) / scale - .5


def again(grays, m, O, scale, cuts=()):
    """Devolve as trilhas com as leituras religadas e quantas perdas foram religadas, de quantas achadas."""
    holes = breaks(O, cuts)
    if not holes:
        return O, 0, 0
    O, (h, w), done = O.copy(), grays[0].shape, 0
    sift = cv2.SIFT_create(1500, contrastThreshold=.005)
    lk = dict(winSize=(25, 25), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    for a, lost, back in holes:
        who = np.flatnonzero(np.isfinite(O[:, a, 0]))
        p = ((O[who, a] + .5) * scale - .5).astype(np.float32)
        first, reach, hit = pattern(sift, grays[a], m[a]), max(6., .06 * max(cv2.boundingRect(m[a].astype(np.uint8))[2:])), False
        for f in back:
            M = move(first, pattern(sift, grays[f], m[f]))
            if M is None:
                continue
            g = (p @ M[:, :2].T + M[:, 2]).astype(np.float32)
            then, at = grays[a], p
            if np.abs(M[:, :2] - np.eye(2)).max() > TURN:       # girou ou cresceu: a imagem antiga acompanha antes da comparação
                then, at = cv2.warpAffine(then, M, (w, h), borderMode=cv2.BORDER_REPLICATE), g
            q, s, _ = cv2.calcOpticalFlowPyrLK(then, grays[f], at[:, None], g[:, None].copy(), **lk)
            r, t, _ = cv2.calcOpticalFlowPyrLK(grays[f], then, q, at[:, None].copy(), **lk)
            q, r = q[:, 0], r[:, 0]
            i = np.clip(np.nan_to_num(q), 0, [w - 1, h - 1]).astype(int)
            ok = (s.ravel() > 0) & (t.ravel() > 0) & (np.linalg.norm(r - at, axis=1) < .8) & (np.linalg.norm(q - g, axis=1) < reach) & m[f][i[:, 1], i[:, 0]]
            ok &= ~np.isfinite(O[who, f, 0])
            if ok.sum() >= 6:
                O[who[ok], f] = (q[ok] + .5) / scale - .5
                if not hit:
                    least = max(6, ok.sum() / 3)
                    # os quadros entre a volta e a primeira confirmação também recebem os pontos antigos
                    rewind(grays, m, O, scale, who[ok], f, back[0])
                hit = True
        if hit:         # ponto nascido durante a perda herdaria um lugar errado: só vale desde a volta dos antigos
            seen = np.isfinite(O[..., 0])
            tied = np.flatnonzero(seen[who][:, lost+1:].sum(0) >= least)[0] + lost + 1
            born = np.argmax(seen, 1)
            O[(born > lost) & (born < tied), :tied] = np.nan
        done += hit
    return O, done, len(holes)

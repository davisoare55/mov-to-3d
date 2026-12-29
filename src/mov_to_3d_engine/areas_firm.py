"""Ajuste conjunto do objeto: posição e giro de todos os quadros ao mesmo tempo, pelos pontos seguidos nele.

Contorno, estampa e textura dão a pose de cada quadro; os pontos seguidos dizem como a peça andou entre eles.
Um quarto dos pontos fica fora da conta e decide se a pose nova entra. Nunca atravessa cortes nem ausências.
"""
import numpy as np

LEAST = 16          # trilhas
HOLD = (4., .02), (1., .02), (.2, .02)      # força da leitura original: pixels e fração da distância


def lift(lens, R, C, O, size):
    """Lugar de cada ponto na peça, por todos os quadros em que ele foi visto."""
    from areas_target import refit
    seen = np.isfinite(O[..., 0])
    mid = np.array([f[len(f) // 2] for f in map(np.flatnonzero, seen)])
    X = lens.ray(O[np.arange(len(O)), mid]) * C[mid, 2:] - C[mid]
    return refit(lens, R, C, np.einsum("pji,pj->pi", R[mid], X), O, size)


def miss(lens, R, C, O, size):
    P = np.einsum("tij,pj->pti", R, lift(lens, R, C, O, size)) + C
    return np.linalg.norm(lens.project(P) - O, axis=-1)


def sane(lens, C, on, box, state, shot, reach=7, ratio=1.5):
    """Distância impossível: atrás da câmera ou, em quadro sem textura medida, longe demais dos vizinhos.

    Esses quadros herdam a distância dos vizinhos bons da mesma tomada e o lugar lido na imagem. Devolve centros e quais mudaram."""
    z, front = C[:, 2], on & (C[:, 2] > 0)
    bad = on & ~front
    for i in np.flatnonzero(front & (state != "medida")):
        k = np.arange(max(i - reach, 0), min(i + reach + 1, len(z)))
        m = np.median(z[k[front[k] & (shot[k] == shot[i])]])
        bad[i] = not m / ratio < z[i] < m * ratio
    C, bad = C.copy(), bad & np.isfinite(box).all(1)
    for s in np.unique(shot[bad]):
        good, k = np.flatnonzero(front & ~bad & (shot == s)), np.flatnonzero(bad & (shot == s))
        if len(good):
            C[k] = lens.ray(box[k]) * np.exp(np.interp(k, good, np.log(z[good])))[:, None]
        else:
            bad[k] = False
    return C, bad


def firm(a, lens, row, log=print):
    """Troca R, t e centro do alvo, só com ganho provado. Alvo sem giro conhecido, como o orgânico, só anda. Devolve o relatório ou None."""
    if a.get("forma_rigida") == "esfera":
        return None  # os vértices da guia e a textura não mediram o giro
    from areas_solve import rigid_bundle
    solid = a.get("movimento") == "rigido" and all(k in a for k in ("R", "t", "pontos"))
    if "centro" not in a or not solid and a.get("movimento") != "posicao":
        return None
    C = np.asarray(a["centro"], float)
    R, t = (np.asarray(a[k], float) for k in ("R", "t")) if solid else (np.repeat(np.eye(3)[None], len(C), 0), C)
    state, n = np.asarray(a["estado"]), len(C)
    on = (state != "ausente") & np.isfinite(C).all(1) & np.isfinite(R).all((1, 2))
    # Trilha que cruza um corte vira ruído: vale só o trecho em que nasceu.
    shot = np.searchsorted(lens.cuts, np.arange(n), side="right")
    box = np.asarray(row["medidas"], float)[:, 1:3]
    C1, wrong = sane(lens, C, on, box, state, shot)
    if wrong.any():
        log(f"{a['nome']}: distância impossível corrigida em {wrong.sum()} quadros")
        t = t + C1 - C
        C = a["centro"] = C1
        if solid:
            a["t"] = t
    O = np.array(row["trilhas"], float)
    if len(O) == 0 or O.shape[1] != n or n < 12 or not (np.isfinite(C).all() and np.isfinite(R).all() and (C[:, 2] > 0).all()):
        return None
    O[:, ~on] = np.nan
    seen = np.isfinite(O[..., 0])
    O[shot[None] != shot[seen.argmax(1)][:, None]] = np.nan
    O = O[np.isfinite(O[..., 0]).sum(1) >= 5]
    if len(O) < LEAST:
        return None
    wide = float(np.median([np.linalg.norm(b[3:5] - b[1:3]) for b in np.asarray(a["caixas"], float)]))
    if solid:
        Y = np.asarray(a["pontos"], float)
        size = float(np.median(np.linalg.norm(Y - np.median(Y, 0), axis=1)))
    else:
        size = float(wide / 4 * np.median(C[on, 2]) / lens.f)
    test = np.arange(len(O)) % 4 == 0
    whole = np.r_[0, on[:-2] & on[1:-1] & on[2:], 0].astype(float)
    known = np.where(state == "estimada", 9., 1.)         # onde a pose já era palpite, ela segura menos
    inner = (whole > 0)[1:-1] & (shot[2:] == shot[:-2])
    if not inner.any():
        return None
    from areas_quality import classes
    direct = np.array([s == "medidos" for s in classes(a)]) & on
    inner &= direct[:-2] & direct[1:-1] & direct[2:]
    if direct.sum() < 3 or not inner.any():
        return None
    e0 = miss(lens, R, C, O[test], size)
    shake = lambda c: float(np.linalg.norm(np.diff(c, 2, axis=0), axis=1)[inner].mean())
    off = lambda c: float(np.nanmedian(np.linalg.norm(lens.project(c[direct]) - box[direct], axis=1)))
    X, w = lift(lens, R, C, O[~test], size), np.ones((~test).sum())
    s0, b0, best, tried = shake(C), off(C), None, []
    for px, far in HOLD:
        R1, C1 = rigid_bundle(lens, R, C, X, O[~test], w, rounds=12, prior=size, accel=(1., 2.) if solid else (.01, 2.), ease=whole,
                              anchor=(3. if solid else .01, px, far, known))[:2]
        if not solid:
            R1 = R.copy()
        if not (np.isfinite(R1).all() and np.isfinite(C1).all() and (C1[:, 2] > 0).all()):
            continue
        R1[~on], C1[~on] = R[~on], C[~on]
        e1 = miss(lens, R1, C1, O[test], size)
        both = np.isfinite(e0 + e1) & direct[None, :]
        if both.sum() < 50:
            return None
        a0, a1 = (np.percentile(e[both], [50, 90]) for e in (e0, e1))
        s1, b1 = shake(C1), off(C1)
        # O contorno também precisa continuar no lugar.
        good = a1[0] <= 1.02 * a0[0] and a1[1] <= 1.02 * a0[1] and s1 <= 1.1 * s0 and (a1[0] < .95 * a0[0] or s1 < .8 * s0) and b1 - b0 <= min(.02 * wide, max(1., .1 * b0))
        tried.append((not good, a1[0] / a0[0] + a1[1] / a0[1] + max(b1 - b0, 0) / (.02 * wide) / 4, len(tried)))
        if best is None or tried[-1] == min(tried):
            best = R1, C1, dict(pontos_px=[round(float(a0[0]), 2), round(float(a1[0]), 2)], pontos_p90_px=[round(float(a0[1]), 2), round(float(a1[1]), 2)],
                                tremor=[round(s0, 5), round(s1, 5)], contorno_px=[round(b0, 2), round(b1, 2)], aceito=bool(good))
    if best is None:
        return None
    R1, C1, report = best
    good, (p0, p1) = report["aceito"], report["pontos_px"]
    log(f"{a['nome']}: pontos fora da conta de {p0:.2f} para {p1:.2f} px, tremor de {s0 * 1e3:.1f} para {report['tremor'][1] * 1e3:.1f} mm" + ("" if good else "; sem ganho, mantido"))
    if good and solid:
        arm = np.einsum("tij,ti->tj", R, C - t)        # do zero da peça ao centro dela, preso à peça
        a["R"], a["t"] = R1, C1 - np.einsum("tij,tj->ti", R1, arm)
    if good:
        a["centro"] = C1
    return report

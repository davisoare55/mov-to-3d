"""Corpo no mundo: a câmera já está firme, então o que treme no corpo é leitura, não movimento.

O SAM 3D Body lê cada quadro sozinho e em relação à câmera. A imagem quase não mostra distância, e por isso
quem está sentado anda para a frente e para trás. Aqui o corpo inteiro é resolvido no mundo, com todos os
quadros juntos: a imagem manda no que ela mostra, o movimento precisa ser plausível, o quadril de quem está
sentado fica no assento e as pernas que ninguém vê guardam a última pose confiável.
Só entra se o tremor cair e a imagem não perder.
"""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, median_filter
from scipy.spatial.transform import Rotation

import areas_body as B

HIPS, KNEES, ANKLES, SHOULDERS = (9, 10), (11, 12), (13, 14), (5, 6)
PELVIS, THIGHS, SHINS = 1, (2, 18), (3, 19)
ARMS = (38, 39, 40, 41, 42, 74, 75, 76, 77, 78)
LEGS = (2, 3, 4, 18, 19, 20, 21)
F = np.diag(B.FLIP)
QUIET = .7           # aceleração permitida ao braço, em partes da que o vídeo mostra
LONG = 960           # lado maior da imagem em que a pessoa é recortada


def pack(mask):
    """Recorte de gente em bits, na metade da resolução: cabe na memória de qualquer trecho."""
    half = np.asarray(mask, bool)[:, ::2, ::2]
    return dict(bits=np.packbits(half), shape=np.array(half.shape))


def unpack(d):
    shape = tuple(int(v) for v in d["shape"])
    return np.unpackbits(d["bits"], count=int(np.prod(shape))).reshape(shape).astype(bool)


def person_mask(video, first, shots, found, ready=None, cache=None):
    """Onde há gente em cada quadro do trecho. Sem ele, o corpo se resolve só com o que a malha diz."""
    if ready is not None:
        return unpack(ready)
    people = dict(found or ()).get("person")
    if people is None:
        return None
    from pathlib import Path
    from areas_sensor import digest, load_frames, load_part, save_part
    n, cuts = len(shots), (np.flatnonzero(np.diff(shots)) + 1).tolist()
    path = None
    if cache:
        s = Path(video).stat()
        path = Path(cache) / f"gente-{digest(1, str(Path(video).resolve()), s.st_size, s.st_mtime_ns, int(first), n, cuts, *(np.asarray(people[k]) for k in ('frames', 'obj', 'obj_masks')))}.npz"
        d = load_part(path) if path.is_file() else None
        if d is not None:
            return unpack(d)
    try:
        from areas_back import crowd
        d = pack(crowd(load_frames(video, int(first), n, LONG)[0], people, cuts))
    except (RuntimeError, OSError, ImportError, KeyError) as error:
        print(f"Corpo no mundo: sem o recorte da pessoa ({error})")
        return None
    if path:
        save_part(path, d)
    return unpack(d)


def present(states, mask):
    """Quadro sem leitura em que o recorte mostra a pessoa: ela continua ali, só a leitura piscou."""
    out = list(states)
    if mask is not None and len(mask) == len(out):
        size = mask.mean((1, 2))
        for i in range(1, len(out) - 1):
            around = np.median(size[max(0, i - 4):i + 5])
            if out[i] in ("ausente", "detectada") and size[i] > max(.012, .5 * around):
                out[i] = "estimada"
    return out


def fill(body, frames):
    """Quadros que a malha preencheu entre dois medidos deixam de constar como ausência."""
    first, states = int(body.get("inicio", 0)), body["estado"]
    p = np.array(body["pontos2d"], float)
    gone = np.array([s == "ausente" for s in states])
    here = [t - first for t in frames if 0 <= t - first < len(p) and gone[t - first]]
    solid = np.flatnonzero(~gone)
    if not here or not len(solid):
        return
    for i in here:
        b = np.searchsorted(solid, i)
        if 0 < b < len(solid):
            l, r = solid[b - 1], solid[b]
            p[i] = p[l] + (p[r] - p[l]) * (i - l) / (r - l)
        states[i] = "estimada"
    body["pontos2d"] = p


def ground(z, R, C):
    """Juntas no mundo, uma por linha da malha."""
    return np.einsum("nij,nkj->nki", R, z["juntas"].astype(float)) + C[:, None]


def runs(frames, shots):
    cut = (np.diff(frames) > 3) | (np.diff(np.asarray(shots)[frames]) != 0)
    return np.split(np.arange(len(frames)), np.flatnonzero(cut) + 1)


def seated(W, up=None):
    """Trechos de quem está sentado: coxa dobrada em relação ao tronco e quadril sem sair do lugar.

    W: juntas no mundo de um trecho contínuo. Devolve verdadeiro por quadro.
    """
    n = len(W)
    if n < 12:
        return np.zeros(n, bool)
    hip, neck = W[:, HIPS].mean(1), W[:, SHOULDERS].mean(1)
    thigh = W[:, KNEES] - W[:, HIPS]
    long = np.median(np.linalg.norm(thigh, axis=2))
    back = neck - hip
    bend = np.degrees(np.arccos(np.clip((thigh * back[:, None]).sum(2) / np.linalg.norm(thigh, axis=2)
                                        / np.linalg.norm(back, axis=1)[:, None], -1, 1))).min(1)
    k = min(n // 2 * 2 - 1, 31)
    bent = median_filter(bend, k, mode="nearest") < 135
    # A distância lida em cada quadro oscila; o lugar é a mediana de um trecho.
    calm = median_filter(hip, (k, 1), mode="nearest")
    if bent.sum() < 12:
        return np.zeros(n, bool)
    near = np.linalg.norm(calm - np.median(calm[bent], 0), axis=1) < .6 * long
    return bent & near


def shown(z, ids, m, vis, mask):
    """Dos pontos que a malha deixa ver, os que caem mesmo na pessoa. Atrás do notebook não há leitura."""
    if mask is None:
        return vis
    out = vis.copy()
    h, w = mask.shape[1:]
    for i, t in enumerate(z["linhas"][:, 0].astype(int)):
        if not mask[t].any():
            continue
        u = m.project(z["malha"][i, ids].astype(float), m.f[i]) / m.s / m.size * [w, h]
        body = cv2.dilate(mask[t].astype(np.uint8), np.ones((5, 5), np.uint8))
        a, b = np.clip(u.astype(int), 0, [w - 1, h - 1]).T
        out[i] &= body[b, a] > 0
    return out


def gesture(X, U, own, vis, m, link, R, C, long=30.):
    """Quanto o braço acelera de verdade em cada quadro, em graus, lido no vídeo; nan onde não dá para ver.

    Do passo que a imagem mostra sai o passo que a câmera sozinha causaria: sobra o do braço.
    """
    T = len(X)
    v = np.full((T, 2), np.nan)
    world = np.einsum("nij,nkj->nki", R, X) + C[:, None]
    for i in np.flatnonzero(link):
        see = own & vis[i] & vis[i + 1]
        if see.sum() < 6:
            continue
        step, ok = m.step(i, (U[i, see] + m.size / 2) * m.s)
        if ok.sum() < 6:
            continue
        x = (world[i, see] - C[i + 1]) @ R[i + 1]
        lazy = x[:, :2] / x[:, 2:] * m.f[i + 1] - U[i, see]
        v[i] = np.median(((step / m.s - lazy) * x[:, 2:] / m.f[i + 1])[ok], 0)
    a = np.full(T, np.nan)
    a[1:-1] = np.degrees(np.linalg.norm(v[1:-1] - v[:-2], axis=1) * 100 / long)
    return a


def solve(z, ids, W, reach, vis, m, link, R, C, rest, rounds=6, near=8.):
    """Como areas_body.solve, com a pose e a aceleração no mundo.

    rest: 1 nos quadros em que a pessoa está sentada. R e C: câmera de cada linha, de câmera para mundo.
    """
    par, P = z["joint_parents"].astype(int), z["pose"].astype(float)
    js, T, f = np.array(B.JOINTS), len(P), m.f
    K, up = len(js), par[js]
    d = 3 + 3 * K
    each = np.arange(d)
    L0, t = B.split(z)
    V = F @ R @ F                        # giro da câmera nos eixos do MHR
    L0 = L0.copy()
    t = t.copy()
    G, p = B.chain(z, L0, t)
    pel = p[:, PELVIS]                   # quadril, em cm, no referencial do modelo
    o0 = z["origin"][:, 0].astype(float)
    here = o0 + pel * B.FLIP * .01       # quadril na câmera
    H0 = np.einsum("nij,nj->ni", R, here) + C
    root0 = V @ L0[:, 0] @ L0[:, PELVIS]
    # Ninguém muda de proporção no meio da cena: o osso guarda o comprimento do meio das leituras.
    t[:, PELVIS + 1:] = np.median(t[:, PELVIS + 1:], 0)
    L = L0.copy()
    L[:, 0], L[:, PELVIS] = np.eye(3), root0
    base = L.copy()
    hip = H0.copy()
    X0 = z["malha"][:, ids].astype(float)
    U0 = X0[..., :2] / X0[..., 2:] * f[:, None, None]
    vi, ji = np.nonzero(W)
    share, ends = W[vi, ji], np.flatnonzero(np.r_[True, np.diff(vi) > 0])
    G0 = Rotation.from_quat(P[..., 3:7].reshape(-1, 4)).as_matrix().reshape(G.shape)
    raw = (X0 - o0[:, None]) * B.FLIP * 100
    held = np.einsum("tkba,tkb->tka", G0[:, ji], raw[:, vi] - P[:, ji, :3])
    # Quanto cada osso é visto: a pose lida só vale onde a imagem a sustenta.
    part = np.zeros((T, K))
    for k, j in enumerate(js):
        own = reach[:, j] > .5
        if own.any():
            part[:, k] = np.minimum(vis[:, own].mean(1) / .15, 1)
    leg = np.isin(js, LEGS)
    trust = np.where(leg, .02 + .98 * part, .1 + .9 * part)
    keep = np.repeat(trust / np.radians(6)**2, 3, 1)
    arm = np.isin(js, ARMS)              # gesto de braço é rápido de verdade; tronco e pernas não
    calm = np.where(arm | leg, 2., 1.2)[None] * np.ones((T, 1))
    # O vídeo diz quando cada braço acelera: parado ele fica firme, no gesto rápido fica solto.
    for side in (ARMS[:5], ARMS[5:]):
        own = reach[:, side[2]] > .5
        a = gesture(X0, U0, own, vis, m, link, R, C) if own.any() else np.full(T, np.nan)
        if np.isfinite(a).any():
            a = np.where(np.isfinite(a), a, 1.)
            a = gaussian_filter1d(maximum_filter1d(a, 5, mode="nearest"), 1.5, mode="nearest")
            calm[:, np.isin(js, side)] = np.clip(QUIET * a, .3, 3.)[:, None]
    calm[np.ix_(np.asarray(rest) > 0, leg)] = .3        # sentado, a perna só se mexe se a imagem mostrar
    calm = np.c_[np.full((T, 3), .0012), np.repeat(np.radians(calm), 3, 1)][1:-1]
    # A leitura absoluta da perna de quem está sentado oscila junto; o passo entre quadros é que diz se ela mexeu.
    lower = reach[:, LEGS].max(1) > .5
    clear = gaussian_filter1d(vis[:, lower].mean(1), 4) if lower.any() else np.zeros(T)
    clear = np.clip((clear - .1) / .05, .1, 1.)         # coxa bem à vista: a leitura volta a valer
    sure = np.where(lower[None] & (np.asarray(rest) > 0)[:, None], clear[:, None], 1.)
    triple = link[:-1] & link[1:]
    kin = np.zeros((len(par), len(par)), bool)
    for j in range(len(par)):
        q = j
        while q >= 0:
            kin[j, q], q = True, par[q]
    rest = np.asarray(rest, float)
    hold = [(j, np.radians(a)) for j, a in ((PELVIS, 14.), *((j, 5.) for j in THIGHS), *((j, 7.) for j in SHINS)) if j in js]

    def pose(L, hip):
        G, p = B.chain(z, L, t)
        p = p - p[:, PELVIS:PELVIS + 1]
        x = np.add.reduceat(share[:, None] * ((G[:, ji] @ held[..., None])[..., 0] + p[:, ji]), ends, 1) * B.FLIP * .01 + hip[:, None]
        return G, p, x

    for _ in range(rounds):
        G, p, Xw = pose(L, hip)
        X = np.einsum("nji,nkj->nki", R, Xw - C[:, None])
        U = X[..., :2] / X[..., 2:] * f[:, None, None]
        H, E, E2, g = np.zeros((T, d, d)), np.zeros((T, d, d)), np.zeros((T, d, d)), np.zeros((T, d))
        old = None
        for i in range(T):
            x = X[i]
            S = np.zeros((len(ids), 2, 3))
            S[:, 0, 0] = S[:, 1, 1] = f[i] / x[:, 2]
            S[:, :, 2] = -U[i] / x[:, 2:]
            S = S @ R[i].T
            J = np.empty((len(ids), 2, d))
            J[:, :, :3] = S
            arm = Xw[i][None] - (p[i, js] * B.FLIP * .01 + hip[i])[:, None]
            spin = np.cross(arm[:, :, None], S[None]) * reach[:, js].T[:, :, None, None]
            axes = B.FLIP[:, None] * G[i, up]
            axes[js == PELVIS] = F
            J[:, :, 3:] = (spin.reshape(K, -1, 3) @ axes).reshape(K, len(ids), 2, 3).transpose(1, 2, 0, 3).reshape(len(ids), 2, -1)
            e = U[i] - U0[i]
            w = sure[i] * np.where(vis[i], 1., .004) / near**2 / (1 + (e**2).sum(1) / (3 * near)**2)
            A = (J * w[:, None, None]).reshape(-1, d)
            H[i] += A.T @ J.reshape(-1, d)
            g[i] += A.T @ e.ravel()
            if i and link[i - 1]:
                u = (U[i - 1] + m.size / 2) * m.s
                step, ok = m.step(i - 1, u)
                ok &= vis[i - 1] & vis[i]
                if ok.sum() >= 8:
                    e = (U[i] - U[i - 1] - step / m.s)[ok]
                    w = .25 / (1 + (e**2).sum(1) / 36.)
                    a, b = old[ok].reshape(-1, d), J[ok].reshape(-1, d)
                    w, e = np.repeat(w, 2)[:, None], e.ravel()
                    H[i - 1] += (a * w).T @ a
                    H[i] += (b * w).T @ b
                    E[i - 1] -= (b * w).T @ a
                    g[i - 1] -= (a * w).T @ e
                    g[i] += (b * w).T @ e
            old = J
        now = B.turn(L[:, js].swapaxes(-1, -2), base[:, js].swapaxes(-1, -2)).reshape(T, K, 3)
        w = keep / (1 + np.repeat((now**2).sum(-1), 3, 1) / np.radians(15)**2)
        H[:, each[3:], each[3:]] += w
        g[:, 3:] += w * now.reshape(T, -1)
        # A distância lida serve de guia fraco: oscila alguns centímetros sem a pessoa sair do lugar.
        e = hip - H0
        w = 1 / .06**2 / (1 + (e**2).sum(1) / .12**2)
        H[:, each[:3], each[:3]] += w[:, None]
        g[:, :3] += w[:, None] * e
        if rest.any():
            on = rest > 0
            seat = np.median(hip[on], 0)
            for _ in range(20):
                w = on / (1 + ((hip - seat)**2).sum(1) / .03**2)
                seat = (w[:, None] * hip).sum(0) / w.sum()
            e = hip - seat
            w = rest / .003**2 / (1 + (e**2).sum(1) / .12**2)
            H[:, each[:3], each[:3]] += w[:, None]
            g[:, :3] += w[:, None] * e
            for j, soft in hold:
                k = int(np.flatnonzero(js == j)[0])
                # Referência: a pose média, contando mais onde a coxa aparece.
                near_thigh = part[:, [int(np.flatnonzero(js == q)[0]) for q in THIGHS]].max(1)
                w = on * (.05 + (part[:, k] if j not in SHINS else near_thigh))
                mean = Rotation.from_matrix(G[on, j]).mean(w[on]).as_matrix()
                for _ in range(10):
                    r = Rotation.from_matrix(G[:, j] @ mean.T).as_rotvec()
                    v = w / (1 + (r**2).sum(1) / np.radians(12)**2)
                    mean = Rotation.from_matrix(G[on, j]).mean(v[on]).as_matrix()
                r = Rotation.from_matrix(G[:, j] @ mean.T).as_rotvec()
                v = rest / soft**2 / (1 + (r**2).sum(1) / (4 * soft)**2)
                Q = np.zeros((T, 3, d))
                for c, q in enumerate(js):
                    if kin[j, q]:
                        Q[:, :, 3 + 3 * c:6 + 3 * c] = np.eye(3) if q == PELVIS else G[:, par[q]]
                H += np.einsum("t,tai,taj->tij", v, Q, Q)
                g += np.einsum("t,tai,ta->ti", v, Q, r)
        v = np.c_[np.diff(hip, axis=0), B.turn(L[1:][:, js].swapaxes(-1, -2), L[:-1][:, js].swapaxes(-1, -2)).reshape(T - 1, -1)]
        a = np.diff(v, axis=0)
        big = np.c_[np.repeat(np.linalg.norm(a[:, :3] / calm[:, :3], axis=1)[:, None], 3, 1),
                    np.repeat(np.linalg.norm((a[:, 3:] / calm[:, 3:]).reshape(T - 2, K, 3), axis=-1), 3, 1)]
        w = triple[:, None] / (1 + big**2 / 16) / calm**2
        for k, c in enumerate((1, -2, 1)):
            g[k:T - 2 + k] += c * w * a
            H[k:T - 2 + k, each, each] += c * c * w
        E[:T - 2, each, each] -= 2 * w
        E[1:T - 1, each, each] -= 2 * w
        E2[:T - 2, each, each] += w
        x = B.banded(H, E, E2, g)
        L[:, js] = B.exp(x[:, 3:].reshape(T, K, 3)) @ L[:, js]
        hip = hip + x[:, :3]
    # De volta à câmera de cada quadro, no formato de sempre.
    out = L.copy()
    out[:, 0] = L0[:, 0]
    out[:, PELVIS] = L0[:, 0].swapaxes(-1, -2) @ V.swapaxes(-1, -2) @ L[:, PELVIS]
    _, p = B.chain(z, out, t)
    o = np.einsum("nji,nj->ni", R, hip - C) - p[:, PELVIS] * B.FLIP * .01
    return out, t, o


def shake(W):
    """Tremor de cada junta no mundo: tamanho da aceleração, em cm por quadro ao quadrado."""
    return np.linalg.norm(W[2:] - 2 * W[1:-1] + W[:-2], axis=2) * 100


def intrudes(old, new, f, size):
    """A leitura deixava joelho e tornozelo fora do quadro e a solução os trouxe para dentro."""
    def inside(J):
        q = J[:, KNEES + ANKLES].astype(float)
        u = q[..., :2] / np.maximum(q[..., 2:], 1e-6) * f[:, None, None] + np.asarray(size) / 2
        return ((q[..., 2] > 0) & ((u > 0) & (u < size)).all(2)).sum()
    return bool(inside(new) > 1.2 * inside(old) + .1 * len(old))


def settle(result, z, m, mask=None, log=print, per=6):
    """Devolve (malha, relatório). Sem tremor menor, ou com a imagem pior, a malha volta como entrou."""
    w = result["mundo"]
    frames = z["linhas"][:, 0].astype(int)
    if len(frames) < 12 or "skin_weights" not in z or z["juntas"].shape[1] < 15:
        return z, None
    shots = np.asarray(w["tomada"])
    R, C = (np.asarray(w[k], float)[frames] for k in ("rotacao_camera", "origem_camera"))
    link = (np.diff(frames) == 1) & (np.diff(shots[frames]) == 0)
    m = B.recount(m, frames, np.asarray(w["focal_px"], float)[frames])
    W0 = ground(z, R, C)
    ids, weights, reach = B.sample(z, 2 * per)
    vis = shown(z, ids, m, B.visible(z, ids, m), mask)
    fit = np.random.default_rng(1).random(len(ids)) < .5
    new, rest = z, np.zeros(len(frames), bool)
    parts = []
    for ix in runs(frames, shots):
        if len(ix) < 12:
            continue
        rest[ix] = seated(W0[ix])
        cut = {k: (v[ix] if np.shape(v)[:1] == (len(frames),) else v) for k, v in z.items()}
        view = B.recount(m, frames[ix], m.f[ix])
        for _ in range(2):
            done = B.rebuild(cut, *solve(cut, ids[fit], weights[fit], reach[fit], vis[ix][:, fit], view, link[ix[:-1]], R[ix], C[ix], rest[ix]))
            sit = rest[ix]
            if not sit.any() or not intrudes(cut["juntas"][sit], done["juntas"][sit], view.f[sit], m.size):
                break
            log("Corpo no mundo: sentado poria a perna onde a imagem não mostra nenhuma, trecho refeito sem isso")
            rest[ix] = False
        if new is z:
            new = {k: (v.copy() if k in ("malha", "juntas", "pose", "origin") else v) for k, v in z.items()}
        for k in ("malha", "juntas", "pose", "origin"):
            new[k][ix] = done[k]
        parts.append(ix)
    if not parts or not all(np.isfinite(new[k]).all() for k in ("malha", "juntas", "pose", "origin")):
        return z, None
    a, b = (B.error(q["malha"][:, ids[~fit]].astype(float), vis[:, ~fit], m) for q in (z, new))
    both = np.isfinite(a + b)
    if both.sum() < 100:
        return z, None
    a, b = (np.percentile(e[both], [50, 90]) for e in (a, b))
    s0, s1 = (float(np.percentile(np.concatenate([shake(W[ix]) for ix in parts])[:, 5:15], 90)) for W in (W0, ground(new, R, C)))
    good = bool(s1 < .9 * s0 and b[0] < 1.03 * a[0] and b[1] < 1.03 * a[1])
    report = dict(tremor_cm=[round(s0, 2), round(s1, 2)], passo_px=[round(float(a[0]), 2), round(float(b[0]), 2)],
                  passo_p90_px=[round(float(a[1]), 2), round(float(b[1]), 2)], sentado=int(rest.sum()), aceito=good)
    log(f"Corpo no mundo: tremor de {s0:.2f} para {s1:.2f} cm, passo contra a imagem de {a[0]:.2f} para {b[0]:.2f} px, "
        f"{rest.sum()} de {len(frames)} quadros sentados" + ("" if good else "; sem ganho, mantida a leitura anterior"))
    return (new if good else z), report


# Junta do esqueleto de 33 pontos: junta da malha. O resto do rosto e da mão acompanha a mais próxima.
SAME = {0: 0, 2: 1, 5: 2, 7: 3, 8: 4, 11: 5, 12: 6, 13: 7, 14: 8, 15: 62, 16: 41, 23: 9, 24: 10,
        25: 11, 26: 12, 27: 13, 28: 14, 29: 17, 30: 20, 31: 15, 32: 18}
NEXT = {1: 0, 3: 0, 4: 0, 6: 0, 9: 0, 10: 0, 17: 15, 19: 15, 21: 15, 18: 16, 20: 16, 22: 16}


def skeleton(result, z):
    """O esqueleto passa a ser o da malha: os dois desenhavam a mesma pessoa em lugares diferentes."""
    w, body = result["mundo"], result["areas"]["Corpo"]
    live = np.array(body["mundo"]["pontos3d"], float)
    local = np.array(body["pontos3d"], float)
    if live.shape[1:] != (33, 3) or local.shape != live.shape or z["juntas"].shape[1] < 63:
        return
    frames = z["linhas"][:, 0].astype(int)
    i = frames - int(body.get("inicio", 0))
    ok = (i >= 0) & (i < len(live)) & np.array([0 <= k < len(live) and body["estado"][k] != "ausente" for k in i])
    i, frames = i[ok], frames[ok]
    if not len(i):
        return
    J = z["juntas"][ok].astype(float)
    R, C = (np.asarray(w[k], float)[frames] for k in ("rotacao_camera", "origem_camera"))
    was = np.einsum("nji,nkj->nki", R, live[i] - C[:, None])
    q = was.copy()
    for a, b in SAME.items():
        q[:, a] = J[:, b]
    for a, b in NEXT.items():
        q[:, a] = q[:, b] + was[:, a] - was[:, b]
    fit = {r["tomada"]: r["fator"] for r in body.get("ajuste_cenario") or [] if r["aplicado"]}
    factor = np.array([fit.get(s, 1.) for s in np.asarray(w["tomada"])[frames]])
    foot = np.asarray(body.get("fator_apoio", np.ones(len(live))), float)
    live[i] = np.einsum("nij,nkj->nki", R, q) + C[:, None]
    q[..., 2] /= (np.asarray(w["focal_px"], float)[frames] / result["focal_px"])[:, None]     # zoom digital: o app o devolve
    local[i] = q / (factor * foot[i])[:, None, None]
    body["mundo"]["pontos3d"], body["pontos3d"] = live, local
    body["esqueleto"] = "malha"

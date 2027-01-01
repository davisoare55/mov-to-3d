"""Mão: pose 3D da palma em todos os quadros, mesmo segurando alguma coisa.

Os dedos dobram, a palma quase não. Três leituras independentes se completam:
o esqueleto, lido em vários recortes girados e aceito só quando eles concordam; a textura da pele,
seguida sobre uma almofada 3D do tamanho da palma; e a continuidade do movimento.
A almofada também vale de lado, quando a palma vista como folha plana sumiria.
"""
import os

import cv2
from areas_masks import bounds
import numpy as np

import areas_solve as S

NAMES = {"hand", "left hand", "right hand"}
PALM = [0, 1, 5, 9, 13, 17]     # punho, base do polegar e nós dos dedos
THICK = .017                    # meia espessura da palma, em metros
SEE = 512                       # lado do recorte que o leitor de mãos recebe
STRIP = .08                     # faixa colada na borda, em relação ao lado maior, fina demais para dizer que é mão


# ---------- leitura ----------
def read(frames, m, tick=lambda: None, *, todo=None):
    """Esqueletos de cada quadro em recortes girados. {quadro: [(pontos na imagem, forma, lado)]}."""
    import mediapipe as mp
    from areas_sensor import MODELS
    V = mp.tasks.vision
    cfg = V.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(MODELS / "hand_landmarker.task")),
                                  num_hands=2, min_hand_detection_confidence=.15, min_hand_presence_confidence=.15)

    def some(frames_):
        out = {}
        with V.HandLandmarker.create_from_options(cfg) as det:
            for f in frames_:
                one(det, f, out)
        return out

    def one(det, f, out):
        tick()
        on = m[f]
        h, w = on.shape
        x, y, a, b = bounds(on)
        if max(a, b) < 24:
            return
        frame = frames[f]
        c, rows = (x + a / 2, y + b / 2), []
        for k in (1.35, 1.9):
            for turn in range(0, 360, 45):
                M = cv2.getRotationMatrix2D(c, turn, SEE / (k * max(a, b)))
                M[:, 2] += SEE / 2 - np.array(c)
                im = cv2.warpAffine(frame, M, (SEE, SEE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(im, cv2.COLOR_BGR2RGB)))
                for lm, wl, hd in zip(r.hand_landmarks, r.hand_world_landmarks, r.handedness):
                    p = (np.array([[l.x, l.y] for l in lm]) * SEE - M[:, 2]) @ np.linalg.inv(M[:, :2]).T
                    q = p.round().astype(int)
                    k_in = ((q >= 0) & (q < [w, h])).all(1)
                    if k_in.mean() < .5 or on[q[k_in, 1], q[k_in, 0]].mean() < .55 or np.ptp(p, 0).max() < .5 * max(a, b):
                        continue
                    rows.append((p, np.array([[l.x, l.y, l.z] for l in wl]), hd[0].category_name == "Right"))
            if len(rows) >= 7:       # já concordam o bastante: poupa a segunda volta
                break
        if rows:
            out[int(f)] = rows

    from concurrent.futures import ThreadPoolExecutor
    if todo is None:
        todo = np.flatnonzero(m.any((1, 2)))
    with ThreadPoolExecutor(4) as pool:
        return {f: v for part in pool.map(some, [todo[i::4] for i in range(4)]) for f, v in part.items()}


def apple():
    """Leitor de mãos do próprio macOS: recorte -> [(21 pontos de 0 a 1, confiança)]. None fora do Mac."""
    try:
        import objc
        import Vision
        from Foundation import NSData
    except ImportError:
        return None
    names = [getattr(Vision, "VNHumanHandPoseObservationJointName" + s) for s in
             ["Wrist"] + [a + b for a, bs in (("Thumb", ("CMC", "MP", "IP", "Tip")), *((x, ("MCP", "PIP", "DIP", "Tip")) for x in ("Index", "Middle", "Ring", "Little"))) for b in bs]]

    def look(im):
        out = []
        with objc.autorelease_pool():
            ask = Vision.VNDetectHumanHandPoseRequest.alloc().init()
            ask.setMaximumHandCount_(2)
            raw = cv2.imencode(".bmp", im)[1].tobytes()
            Vision.VNImageRequestHandler.alloc().initWithData_options_(NSData.dataWithBytes_length_(raw, len(raw)), None).performRequests_error_([ask], None)
            for o in ask.results() or []:
                q = [o.recognizedPointForJointName_error_(j, None)[0] for j in names]
                q = np.array([[v.x(), 1 - v.y(), v.confidence()] if v is not None else [0, 0, 0] for v in q])
                out.append((q[:, :2], q[:, 2]))
        return out
    return look


def read_mac(frames, m, tick=lambda: None, *, todo=None):
    """Segunda leitura: só 2D, mas firme em mão borrada ou enfaixada. No Mac, o leitor do sistema; fora dele, o RTMPose.

    Devolve quadro, pontos (21, na ordem do primeiro leitor) e confiança. Vazio sem nenhum dos dois.
    """
    import areas_second as second
    none = dict(af=np.zeros(0, int), ap=np.zeros((0, 21, 2)), ac=np.zeros((0, 21)))
    look, zooms, crew = apple(), (1.6, 2.5), os.cpu_count() or 4
    if look is None:
        if not second.there(second.HAND):
            return none
        look, zooms, crew = lambda im: [second.hand(im)], (1.25, 1.6), 2     # a rede já usa vários núcleos
    n, h, w = m.shape

    def one(f):
        tick()
        x, y, a, b = bounds(m[f])
        rows = []
        if max(a, b) < 24:
            return rows
        frame = frames[f]
        near = cv2.dilate(m[f].astype(np.uint8, copy=False), np.ones((5, 5), np.uint8))
        # A segunda sequência pode repetir 90 e 270 graus da primeira.
        # Reutilize as leituras aceitas, mantendo a ordem e os pesos da pose.
        previous = {}
        for k, turn in [(k, a) for k in zooms for a in (0, 90, 180, 270)] + [(k, a) for k in (1.25, 1.6, 2, 3.2) for a in range(30, 360, 60)]:
            if len(rows) >= 2 and turn % 90 or len(rows) >= 6:      # já leu o bastante
                break
            key = (k, turn)
            if key in previous:
                rows.extend(previous[key])
                continue
            before = len(rows)
            M = cv2.getRotationMatrix2D((x + a / 2, y + b / 2), turn, SEE / (k * max(a, b)))
            M[:, 2] += SEE / 2 - np.array([x + a / 2, y + b / 2])
            im = cv2.warpAffine(frame, M, (SEE, SEE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            for q, c in look(im):
                p = (q * SEE - M[:, 2]) @ np.linalg.inv(M[:, :2]).T
                i = p.round().astype(int)
                on = (c > .2) & ((i >= 0) & (i < [w, h])).all(1)
                if (c[PALM] > .2).sum() >= 4 and on.sum() >= 6 and near[i[on, 1], i[on, 0]].mean() > .55 and np.ptp(p[c > .2], 0).max() > .5 * max(a, b):
                    rows.append((f, p, c))
            if turn in (90, 270) and k in zooms:
                previous[key] = rows[before:]
        return rows

    from concurrent.futures import ThreadPoolExecutor
    if todo is None:
        todo = np.flatnonzero(m.any((1, 2)))
    with ThreadPoolExecutor(crew) as pool:
        rows = [r for part in pool.map(one, todo) for r in part]
    return dict(af=np.array([r[0] for r in rows], int), ap=np.stack([r[1] for r in rows]), ac=np.stack([r[2] for r in rows])) if rows else none


def pack(found):
    f = np.array([k for k, v in found.items() for _ in v], int)
    rows = [r for v in found.values() for r in v]
    return dict(f=f, p=np.array([r[0] for r in rows], float).reshape(-1, 21, 2), w=np.array([r[1] for r in rows], float).reshape(-1, 21, 3),
                lado=np.array([r[2] for r in rows], bool))


def once(frames, m, cache, log=print):
    """Leitura guardada: só repete se o vídeo ou o recorte da mão mudar."""
    from pathlib import Path
    from areas_sensor import digest, load_part, save_part
    path = Path(cache) / f"palma-{digest('3', len(frames), np.stack([frames[i][::8, ::8].copy() for i in range(0, len(frames), 61)]), np.packbits(m))}.npz"
    z = load_part(path) if path.is_file() else None
    if z is None:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(1) as pool:         # dois leitores que não dependem um do outro
            todo = np.flatnonzero(m.any((1, 2)))
            other = pool.submit(read_mac, frames, m, todo=todo)
            z = pack(read(frames, m, todo=todo))
            z = save_part(path, dict(z, **other.result()))
        log(f"mão: {len(np.unique(z['f']))} quadros lidos pelo esqueleto")
    return z


def turn_to(a, b):
    """Giro Q que leva os pontos a (já centrados) aos pontos b: a @ Q ~ b."""
    U, _, V = np.linalg.svd(a.T @ b)
    return (U * [1, 1, np.sign(np.linalg.det(U @ V))]) @ V


def agree(seen, uv, lado=None):
    """Junta as leituras de cada quadro que concordam entre si. {quadro: (pontos, forma)}. uv(f, p) leva à imagem da solução."""
    if not len(seen["f"]):
        return {}
    side = seen["lado"].mean() > .5 if lado is None else lado == "direita"
    out = {}
    for f in np.unique(seen["f"]):
        j = np.flatnonzero((seen["f"] == f) & ((seen["lado"] == side) | (lado is not None)))
        if len(j) < 4:
            continue
        # Lado trocado pelo leitor: a mesma silhueta é a outra mão vista pelas costas. Espelhar a profundidade desfaz a troca.
        p, w = uv(f, seen["p"][j]), seen["w"][j] * np.where(seen["lado"][j] == side, 1, -1)[:, None, None] ** [0, 0, 1]
        size = np.median(np.ptp(p, axis=1).max(1))
        d = np.linalg.norm(p[:, None] - p[None], axis=-1)[..., PALM].max(-1) / size
        best = (d < .12).sum(1).argmax()
        near = d[best] < .12
        if near.sum() < max(4, .5 * len(j)):
            continue
        ref = w[best] - w[best].mean(0)
        same = [(a - a.mean(0)) @ turn_to(a - a.mean(0), ref) for a in w[near]]
        out[int(f)] = np.median(p[near], 0), np.median(same, 0)
    return out


# ---------- palma ----------
class Pad:
    """A palma como almofada: um elipsoide achatado que contém o punho e os nós dos dedos."""

    def __init__(self, C):
        self.C, self.c = C, C.mean(0)
        y = C[3] - C[0]
        y = y / np.linalg.norm(y)
        z = np.linalg.svd(C - self.c)[2][2]
        z = z - y * (z @ y)
        z /= np.linalg.norm(z)
        x = np.cross(y, z)
        q = C - self.c
        self.B = np.stack([x, y, z])
        self.half = np.array([1.25 * np.abs(q @ x).max(), 1.15 * np.abs(q @ y).max(), THICK])
        u = np.random.default_rng(0).normal(size=(400, 3))
        u /= np.linalg.norm(u, axis=1)[:, None]
        self.X, self.N = (u * self.half) @ self.B + self.c, (u / self.half) @ self.B

    def view(self, R, t):
        P = self.X @ R.T + t
        return P, ((self.N @ R.T) * P).sum(1) < 0

    def land(self, ray, R, t):
        """Onde cada raio toca a almofada, nas coordenadas dela. nan quando passa ao lado."""
        o, d = (-t @ R - self.c) @ self.B.T / self.half, ray @ R @ self.B.T / self.half
        a, b, c = (d**2).sum(1), d @ o, o @ o - 1
        D = b * b - a * c
        s = np.where(D >= 0, (-b - np.sqrt(np.maximum(D, 0))) / a, np.nan)
        return (ray * s[:, None] - t) @ R


def flat_poses(lens, C, p):
    """As duas poses possíveis da palma a partir de um esqueleto só 2D: uma folha vista de longe pode estar virada para lá ou para cá."""
    k = np.isfinite(p).all(1)
    if k.sum() < 4:
        return []
    B = Pad(C).B
    Q = (C - C[k].mean(0)) @ B.T
    try:
        _, rvs, tvs, _ = cv2.solvePnPGeneric((Q * [1, 1, 0])[k][:, None], p[k][:, None], lens.K, None, flags=cv2.SOLVEPNP_IPPE)
    except cv2.error:
        return []
    out = []
    for rv, tv in zip(rvs, tvs):
        R = cv2.Rodrigues(rv)[0] @ B
        if not np.isfinite(tv).all() or tv[2, 0] < .02:
            continue
        rv, tv = cv2.solvePnPRefineLM(C[k], p[k], lens.K, None, cv2.Rodrigues(R)[0], (tv.ravel() - R @ C[k].mean(0))[:, None])
        if np.isfinite(tv).all() and tv[2, 0] > .02:
            R = cv2.Rodrigues(rv)[0]
            out.append((R, tv.ravel(), np.linalg.norm(lens.project(C[k] @ R.T + tv.ravel()) - p[k], axis=1).mean()))
    return out


def far_pose(lens, w, p):
    """Pose pela projeção de longe (sem perspectiva): serve quando a leitura é torta demais para o cálculo exato."""
    a, b = w - w.mean(0), p - p.mean(0)
    M = np.linalg.lstsq(a, b, rcond=None)[0].T
    U, s, V = np.linalg.svd(M, full_matrices=False)
    A = U @ V
    R = np.stack([A[0], A[1], np.cross(A[0], A[1])])
    z = lens.f / max(s.mean(), 1e-6)
    return R, lens.ray(p.mean(0)[None])[0] * z - R @ w.mean(0)


def route(lens, C, seen, uv, lado, tem, reach=None, wrist=None, spare=None):
    """Escolhe uma leitura por quadro pensando no trecho inteiro. {quadro: (pontos da palma, R, t)}.

    Num quadro borrado ou de lado as leituras divergem; a certa é a que tem companhia e combina com os quadros em volta.
    reach: distância da mão pelo tamanho do corpo, com folga de 25% (nan onde o corpo não aparece).
    wrist: onde o corpo põe o punho (x, y, folga em pixels).
    spare: recebe todas as leituras de cada quadro, para confirmar depois as que ficaram de fora.
    """
    side = seen["lado"].mean() > .5 if lado is None else lado == "direita"

    def option(f, near, count, off, pal, R, t):
        """(custo, apoio, bônus, palma, R, t) de uma leitura: companhia, encaixe do modelo e distância plausível."""
        miss = 0 if reach is None or not np.isfinite(reach[f]) else abs(np.log(t[2] / reach[f]))
        fair = 2 * (0 < miss < .35)
        gone = 0 if wrist is None or not np.isfinite(wrist[f, 0]) else np.linalg.norm(lens.project((R @ C[0] + t)[None])[0] - wrist[f, :2]) / wrist[f, 2]
        return 1.5 * (1 - near / max(count, 7)) + 8 * off + .5 * min((miss / .25)**2, 9) + .5 * min(gone**2, 9), near + fair, fair, pal, R, t

    def solid(f):
        """Leituras com profundidade."""
        j = np.flatnonzero(seen["f"] == f)
        if not len(j):
            return
        p, w = uv(f, seen["p"][j]), seen["w"][j] * np.where(seen["lado"][j] == side, 1, -1)[:, None, None] ** [0, 0, 1]
        size = np.median(np.ptp(p, axis=1).max(1))
        d = np.linalg.norm(p[:, None] - p[None], axis=-1)[..., PALM].max(-1) / size
        for i in range(len(j)):
            pal = np.median(p[d[i] < .15], 0)
            good, rv, tv = S.first_pose(w[i], pal, lens.K)
            R, t = (cv2.Rodrigues(rv)[0], tv.ravel()) if good and tv[2, 0] > .02 else far_pose(lens, w[i], pal)
            rv, tv = cv2.solvePnPRefineLM(C, pal[PALM], lens.K, None, cv2.Rodrigues(R @ turn_to(w[i][PALM] - w[i][PALM].mean(0), C))[0], t[:, None])
            if not np.isfinite(tv).all() or tv[2, 0] < .02:
                continue
            R = cv2.Rodrigues(rv)[0]
            off = np.linalg.norm(lens.project(C @ R.T + tv.ravel()) - pal[PALM], axis=1).mean() / size
            yield option(f, (d[i] < .15).sum(), len(j), off, pal[PALM], R, tv.ravel())

    def drawn(f):
        """Leituras só 2D: mais certeiras, valem por duas."""
        j = np.flatnonzero(seen["af"] == f) if "af" in seen else ()
        if not len(j):
            return
        ok = seen["ac"][j] > .2
        p = np.where(ok[..., None], uv(f, seen["ap"][j]), np.nan)
        usable = np.isfinite(p).all(2).sum(1) >= 4
        if not usable.any():
            return
        p, j = p[usable], j[usable]
        size = np.median(np.max(np.nanmax(p, 1) - np.nanmin(p, 1), 1))
        if not np.isfinite(size) or size <= 1e-6:
            return
        with np.errstate(all="ignore"):
            d = np.nan_to_num(np.linalg.norm(p[:, None] - p[None], axis=-1)[..., PALM]).max(-1) / size
        for i in range(len(j)):
            near = d[i] < .15
            pal = p[i, PALM].copy()
            if near.sum() >= 2:
                votes = p[near][:, PALM]
                supported = np.isfinite(votes).all(2).any(0)
                pal[supported] = np.nanmedian(votes[:, supported], 0)
            for R, t, off in flat_poses(lens, C, pal):
                yield option(f, 2 * near.sum(), 2 * len(j), off / size, pal, R, t)

    rows = []
    for f in np.unique(np.r_[seen["f"], seen.get("af", [])].astype(int)):
        opts = [*solid(f), *drawn(f)] if tem[f] else []
        if opts:
            # Mão borrada ou enfaixada: os pontos se espalham, mas o giro ainda pode ser o mesmo em várias leituras.
            Rs = np.stack([o[4] for o in opts])
            same = (np.arccos(np.clip((np.einsum("aij,bij->ab", Rs, Rs) - 1) / 2, -1, 1)) < .45).sum(1)
            rows.append((int(f), [(o[0] - .75 * min(s / 7, 1), max(o[1], s + o[2]), *o[3:]) for o, s in zip(opts, same)]))
    if not rows:
        return {}
    if spare is not None:
        spare.update({f: [o[2:] for o in opts] for f, opts in rows})

    def move(a, b, gap):
        turn = np.array([[np.arccos(np.clip((np.trace(x[3].T @ y[3]) - 1) / 2, -1, 1)) for y in b] for x in a])
        deep = np.array([[np.log(y[4][2] / x[4][2]) for y in b] for x in a])
        return turn, .5 * np.minimum((turn / (.3 * np.sqrt(gap)))**2, 9) + .5 * np.minimum((deep / (.15 * np.sqrt(gap)))**2, 4)
    cost, back = [np.array([o[0] for o in rows[0][1]])], []
    for (f, a), (g, b) in zip(rows, rows[1:]):
        c = cost[-1][:, None] + move(a, b, g - f)[1]
        back.append(c.argmin(0))
        cost.append(c.min(0) + [o[0] for o in b])
    pick = [int(cost[-1].argmin())]
    for b in back[::-1]:
        pick.append(int(b[pick[-1]]))
    pick = pick[::-1]
    best = [(f, o[i]) for (f, o), i in zip(rows, pick)]
    out = {}
    for k, (f, o) in enumerate(best):
        near = [q for q in best[max(0, k - 2):k] + best[k + 1:k + 3] if abs(q[0] - f) <= 6]
        fits = sum(move([o], [q], abs(g - f))[0][0, 0] < .25 * np.sqrt(abs(g - f)) + .1 for g, q in near)
        if o[1] >= 4 or fits >= 1:
            out[f] = o[2:]
    return out


def poses(lens, read_, n, more=None, reach=None):
    """Pose da palma nos quadros em que as leituras concordam, e a forma da palma desta mão."""
    f = sorted(read_)
    W = np.stack([read_[i][1] - read_[i][1][PALM].mean(0) for i in f])
    W = W / np.linalg.norm(W[:, 9] - W[:, 0], axis=1)[:, None, None] * S.PALM
    C = W[len(W) // 2, PALM]
    for _ in range(20):
        C = np.median([w[PALM] @ turn_to(w[PALM], C) for w in W], 0)
        C = C - C.mean(0)
    R, t, known = np.repeat(np.eye(3)[None], n, 0), np.zeros((n, 3)), np.zeros(n, bool)
    J = np.full((len(PALM), n, 2), np.nan)
    for i, (p, a, b) in (more(C) if more else {}).items():
        R[i], t[i], known[i], J[:, i] = a, b, True, p
    for i, w in zip(f, W) if more is None else ():
        good, rv, tv = S.first_pose(w, read_[i][0], lens.K)
        if not good or tv[2, 0] < .02:
            continue
        rv = cv2.Rodrigues(cv2.Rodrigues(rv)[0] @ turn_to(w[PALM], C))[0]
        rv, tv = cv2.solvePnPRefineLM(C, read_[i][0][PALM], lens.K, None, rv, tv)
        if tv[2, 0] < .02:
            continue
        R[i], t[i], known[i] = cv2.Rodrigues(rv)[0], tv.ravel(), True
        J[:, i] = read_[i][0][PALM]
    # Mão cortada pela borda faz o esqueleto encolher sobre os dedos: a distância salta sem o tempo passar.
    far = np.log(np.maximum(t[:, 2], 1e-3))
    for i in np.flatnonzero(known):
        if reach is not None and np.isfinite(reach[i]) and abs(far[i] - np.log(reach[i])) < .45:
            continue
        near = known & (np.abs(np.arange(n) - i) <= 12)
        if near.sum() >= 5 and abs(far[i] - np.median(far[near])) > .3:
            known[i], J[:, i] = False, np.nan
    return Pad(C), R, t, known, J


class Skin:
    """Segue a pele de um quadro ao outro, com a imagem já virada como a pose prevê."""

    def __init__(self, crops, m, lens, scale, zoom, wide=1.):
        """wide: quantas vezes o recorte é maior que o da leitura reduzida; a janela de busca cresce junto."""
        self.m, self.lens, self.scale, self.zoom, self.wide = m, lens, scale, zoom, wide
        clahe = cv2.createCLAHE(3., (8, 8))
        self.at = {f: np.array([x, y], float) for f, (x, y, _) in crops.items()}
        self.im = {f: clahe.apply(g) for f, (_, _, g) in crops.items()}
        self.on = {f: cv2.erode(np.pad(m[f][y:y + g.shape[0], x:x + g.shape[1]].astype(np.uint8), 1), np.ones((5, 5), np.uint8))[1:-1, 1:-1]
                   for f, (x, y, g) in crops.items()}

    def pixel(self, f, uv):
        return ((uv - self.lens.c) * self.zoom[f] + self.lens.c + .5) * self.scale - .5 - self.at[f]

    def back(self, f, p):
        return ((np.asarray(p, float) + self.at[f] + .5) / self.scale - .5 - self.lens.c) / self.zoom[f] + self.lens.c

    def zone(self, f, pad, R, t):
        P, _ = pad.view(R[f], t[f])
        z = np.zeros(self.im[f].shape, np.uint8)
        if P[:, 2].min() > .02:
            cv2.fillConvexPoly(z, cv2.convexHull(self.pixel(f, self.lens.project(P)).astype(np.float32)).round().astype(np.int32), 1)
        return z & self.on[f]

    def warp(self, a, b, pad, R, t):
        """Movimento previsto da pele entre dois quadros vizinhos (matriz afim 3x3)."""
        P, q = pad.view(R[a], t[a])
        Q = pad.X[q] @ R[b].T + t[b]
        if q.sum() < 10 or min(P[:, 2].min(), Q[:, 2].min()) < .02:
            return None
        A, B = self.pixel(a, self.lens.project(P[q])), self.pixel(b, self.lens.project(Q))
        M = np.linalg.lstsq(np.c_[A, np.ones(len(A))], B, rcond=None)[0].T
        return np.r_[M, [[0, 0, 1.]]] if .3 < np.linalg.det(M[:, :2]) < 3 else None

    def search(self, a, b, M):
        """Quando o arranco é grande demais para a previsão: procura a mão inteira em volta, em escala pequena."""
        k = 96 / max(self.im[a].shape)
        small = lambda q, inter=cv2.INTER_AREA: cv2.resize(q, None, fx=k, fy=k, interpolation=inter)
        A = small(self.im[a]).astype(np.float32)
        on = small(self.on[a], cv2.INTER_NEAREST)
        x, y, w, h = cv2.boundingRect(on)
        if min(w, h) < 8:
            return M
        T, mask = A[y:y + h, x:x + w], on[y:y + h, x:x + w].astype(np.float32)
        e, best = 40, (-1, None)
        L = np.diag([k, k, 1.])
        for s in (.82, .9, 1., 1.1, 1.2):
            c = np.array([x + w / 2, y + h / 2, k]) / k     # aumenta em torno do centro da mão
            Z = np.array([[s, 0, c[0] * (1 - s)], [0, s, c[1] * (1 - s)], [0, 0, 1]])
            N = L @ M @ Z @ np.linalg.inv(L) @ np.array([[1, 0, x - e], [0, 1, y - e], [0, 0, 1.]])
            see = cv2.warpAffine(self.im[b].astype(np.float32), (L @ np.linalg.inv(L) @ np.linalg.inv(np.linalg.inv(N) @ L))[:2], (w + 2 * e, h + 2 * e),
                                 flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP)
            r = np.nan_to_num(cv2.matchTemplate(see, T, cv2.TM_CCOEFF_NORMED, mask=mask), nan=-1., posinf=-1., neginf=-1.)
            v = r.max()
            if v > best[0]:
                dy, dx = np.unravel_index(r.argmax(), r.shape)
                D = np.array([[1, 0, (dx - e) / k], [0, 1, (dy - e) / k], [0, 0, 1.]])
                best = v, M @ Z @ D
        return best[1] if best[0] > .5 else M

    def step(self, a, b, p, M, win, back):
        """Pontos p do quadro a encontrados no quadro b."""
        A = self.im[a]
        win = int(win * self.wide) // 2 * 2 + 1
        h, w = A.shape
        B = cv2.warpAffine(self.im[b], M[:2], (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        lk = dict(winSize=(win, win), maxLevel=3, criteria=(3, 30, .01))
        p = p.astype(np.float32)
        q, ok, _ = cv2.calcOpticalFlowPyrLK(A, B, p[:, None], None, **lk)
        r, ok2, _ = cv2.calcOpticalFlowPyrLK(B, A, q, None, **lk)
        good = (ok.ravel() > 0) & (ok2.ravel() > 0) & (np.linalg.norm(r[:, 0] - p, axis=1) < back)
        q = q[:, 0] @ M[:2, :2].T + M[:2, 2]
        H, W = self.im[b].shape
        i = np.clip(np.nan_to_num(q), 0, [W - 1, H - 1]).astype(int)
        return q, good & (self.on[b][i[:, 1], i[:, 0]] > 0)

    def follow(self, pad, R, t, cuts, sure):
        """Trilhas curtas e densas da palma: (P,T,2) na imagem da solução e o peso de cada uma."""
        n, rows, count = len(R), [], 0
        live, ids, soft = np.zeros((0, 2)), np.zeros(0, int), []
        for f in range(n):
            if f not in self.im:
                live, ids = live[:0], ids[:0]
                continue
            if len(live):
                M = self.warp(f - 1, f, pad, R, t) if f - 1 in self.im and f not in cuts else None
                if M is None:
                    live, ids = live[:0], ids[:0]
                else:
                    q, good = self.step(f - 1, f, live, M, 21, .6)
                    if good.sum() < 25:
                        N = M if sure[f] and sure[f - 1] else self.search(f - 1, f, M)
                        q2, more = self.step(f - 1, f, live, N, 41, 1.5)
                        more &= ~good
                        q[more] = q2[more]
                        soft += ids[more].tolist()
                        good |= more
                    live, ids = q[good], ids[good]
            z = self.zone(f, pad, R, t)
            gap = max(3, int(np.sqrt(z.sum() / 400)))
            for p in live:
                cv2.circle(z, tuple(int(v) for v in p), gap, 0, -1)
            new = None
            if z.any():                         # só o pedaço que interessa, com a folga que o detector enxerga
                x, y, w, h = cv2.boundingRect(z)
                x, y, w, h = max(x - 8, 0), max(y - 8, 0), x + w + 8, y + h + 8
                new = cv2.goodFeaturesToTrack(self.im[f][y:h, x:w], 200, .002, gap, mask=z[y:h, x:w], blockSize=7)
                new = None if new is None else new + np.float32([x, y])
            if new is not None:
                live = np.r_[live, new[:, 0]]
                ids = np.r_[ids, np.arange(count, count + len(new))]
                count += len(new)
            rows.append((f, ids.copy(), live.copy()))
        O = np.full((count, n, 2), np.nan)
        for f, i, p in rows:
            if len(i):
                O[i, f] = self.back(f, p)
        w = np.ones(count)
        w[np.unique(soft).astype(int)] = .5
        long = np.isfinite(O[..., 0]).sum(1) >= 3
        return O[long], w[long]


def present(m, scale, read_, guide=None, sure=None, cuts=(), most=5):
    """Quadros em que se vê mão: sem trechos longe de qualquer esqueleto (salvo se o corpo põe a mão ali ou se a lupa, que já conferiu o dono, a achou) nem faixas finas coladas na borda.

    A faixa fina entre dois quadros próximos em que a mão é vista é a mesma mão, cortada pela borda por um instante: fica.
    """
    n, h, w = m.shape
    tem = m.any((1, 2))
    for f in np.flatnonzero(tem):
        x, y, a, b = bounds(m[f])
        edge = (x <= 1 or x + a >= w - 1, y <= 1 or y + b >= h - 1)
        if (edge[0] and a < STRIP * max(h, w)) or (edge[1] and b < STRIP * max(h, w)):
            tem[f] = False
    thin, shot = m.any((1, 2)) & ~tem, np.searchsorted(cuts, np.arange(n), side="right")
    ends = np.flatnonzero(np.diff(np.r_[0, thin.astype(int), 0]))
    for a, b in zip(ends[::2], ends[1::2]):
        if a and b < n and b - a <= most and tem[a - 1] and tem[b] and shot[a - 1] == shot[b]:
            tem[a:b] = True
    ends = np.flatnonzero(np.diff(np.r_[0, tem.astype(int), 0]))
    for a, b in zip(ends[::2], ends[1::2]):
        if not any(a <= f < b for f in read_) and b - a < 45 and (guide is None or guide[a:b].mean() < .5):
            tem[a:b] = False if sure is None else tem[a:b] & sure[a:b]
    return tem


def held(row, others, camera=None):
    """Distância do objeto que a mão segura, quadro a quadro (nan quando ela está vazia).

    Objeto que saiu do lugar enquanto a mão encosta nele está na mão: os dois estão à mesma distância.
    """
    from areas_target import HEADS
    m, n = row["m"], len(row["m"])
    out, best = np.full(n, np.nan), 0
    for o, area in others:
        if area.get("movimento") != "rigido" or o["nome"] in HEADS | NAMES | {"arm","foot","person","leg","body"}:
            continue
        t, ok = np.asarray(area["t"], float), np.array([s == "medida" for s in area["estado"]])
        if ok.sum() < 10:
            continue
        p = t
        if camera is not None and "t" in camera:
            p = np.einsum("tji,tj->ti", np.asarray(camera["R"], float), t - np.asarray(camera["t"], float))
        size = np.ptp(np.asarray(area["pontos"], float), axis=0).max()
        step = np.zeros(n)
        for f in range(n):                      # quanto andou em um terço de segundo
            a, b = max(0, f - 5), min(n - 1, f + 5)
            if ok[a] and ok[b]:
                step[f] = np.linalg.norm(p[b] - p[a])
        thick = np.ones((9, 9), np.uint8)
        near = np.array([bool(ok[f] and m[f].any() and (cv2.dilate(o["m"][f].astype(np.uint8), thick) & m[f]).any()) for f in range(n)])
        grab = near & (step > .08 * size)
        if grab.sum() > max(8, best):
            best = grab.sum()
            out = np.where(grab, t[:, 2], np.nan)
    return out


def solve_grip(row, lens, cuts=(), log=None, near=None, slack=.08):
    """Pose da palma em todos os quadros. None quando o esqueleto nunca é lido com segurança."""
    from areas_target import between, refit
    if "leituras" not in row or not row.get("recortes"):
        return None
    m, n = row["m"], len(row["m"])
    zoom = np.ones(n) if row.get("zoom") is None else np.asarray(row["zoom"], float)
    uv = lambda f, p: ((p + .5) / row["escala"] - .5 - lens.c) / zoom[f] + lens.c
    seen_ = agree(row["leituras"], uv, row.get("lado"))
    if len(seen_) < 5:
        return None
    body = None if row.get("guia") is None else np.isfinite(np.asarray(row["guia"], float)).all(1)
    lens_seen = row.get("lupa", np.zeros(n, bool))
    tem = present(m, row["escala"], seen_, body, lens_seen, cuts)
    seen_ = {f: v for f, v in seen_.items() if tem[f]}
    if len(seen_) < 5:
        return None
    reach = wrist = None
    if row.get("guia") is not None:             # (quadros, 3): comprimento da mão e punho, em pixels do quadro lido
        g = np.asarray(row["guia"], float)
        reach = lens.f * zoom * row["escala"] * .19 / g[:, 0]
        wrist = np.c_[[uv(f, g[f, 1:]) for f in range(n)], .35 * g[:, 0] / row["escala"] / zoom]
    spare = {}
    pad, R, t, known, J = poses(lens, seen_, n, lambda C: route(lens, C, row["leituras"], uv, row.get("lado"), tem, reach, wrist, spare), reach)
    if wrist is not None:                       # sem leitura, o punho do corpo ainda segura a mão no lugar
        lone = np.flatnonzero(tem & ~known & np.isfinite(wrist[:, 0]))
        J[0, lone] = wrist[lone, :2]
    if known.sum() < 5:
        return None
    R, t = between(R, t, known, cuts)
    ease = S.agility(R, t, known, lens.f)
    fine = row.get("fino") or row               # a pele, com o detalhe do vídeo quando ele existe
    skin = Skin({f: v for f, v in fine["recortes"].items() if tem[f]}, fine["m"], lens, fine["escala"], zoom, fine["escala"] / row["escala"])
    sure, out, best = known.copy(), None, np.inf
    for turn in range(8):
        O, trust = skin.follow(pad, R, t, cuts, sure)
        if len(O) < 20:
            break
        seen = np.isfinite(O[..., 0])
        idx = np.flatnonzero(sure)
        away = S.nearest_frame(n, idx)[0]
        at = np.array([np.flatnonzero(s)[np.argmin(away[s])] for s in seen])
        X = np.full((len(O), 3), np.nan)

        def land(j, f):
            z = skin.zone(f, pad, R, t)
            q = np.clip(skin.pixel(f, O[j, f]), 0, np.array(z.shape[::-1]) - 1).astype(int)
            j = j[z[q[:, 1], q[:, 0]] > 0]
            X[j] = pad.land(lens.ray(O[j, f]), R[f], t[f])
        for f in np.unique(at[sure[at]]):
            land(np.flatnonzero(at == f), f)
        # Do que já se sabe para fora: cada quadro sem leitura sai dos pontos do vizinho.
        ready = sure.copy()
        while True:
            gap = [f for f in np.flatnonzero(tem & ~ready) if any(0 <= g < n and ready[g] for g in (f - 1, f + 1))]
            if not gap:
                break
            for f in gap:
                g = f - 1 if f and ready[f - 1] else f + 1
                q = np.flatnonzero(seen[:, f] & np.isfinite(X[:, 0]))
                if len(q) >= 6:
                    good, rv, tv, inside = cv2.solvePnPRansac(X[q], O[q, f], lens.K, None, cv2.Rodrigues(R[g])[0], t[g][:, None].copy(), True, 100, 4.)
                    turned = np.linalg.norm(S.rvec(cv2.Rodrigues(rv)[0] @ R[g].T)) if good else 9
                    if good and inside is not None and len(inside) >= 6 and turned < .6 and .7 < tv[2, 0] / t[g][2] < 1.4:
                        R[f], t[f] = cv2.Rodrigues(rv)[0], tv.ravel()
                ready[f] = True
                new = np.flatnonzero(seen[:, f] & ~np.isfinite(X[:, 0]))
                if len(new):
                    land(new, f)
        k = np.isfinite(X[:, 0])
        O, X, seen, trust = O[k], X[k], seen[k], trust[k]
        hold = np.arange(len(O)) % 5 == 4        # um quinto fica fora da conta, só para conferir
        keep = ~hold
        both = None if near is None else np.isfinite(near) & tem
        far = near / np.median((near / t[:, 2])[both]) if both is not None and both.sum() >= 8 else None
        grip, slack_ = far is not None, slack
        if far is None and reach is not None:
            far, slack_ = np.where(tem, reach, np.nan), .25
        for _ in range(2):
            use = np.flatnonzero(keep)
            if len(use) < 12:
                return out
            share = np.minimum(1, 30 / np.maximum(seen[use].sum(0), 1))
            w = np.r_[.5 * trust[use][:, None] * share, np.full((len(PALM), n), .03)]
            cut = np.r_[np.full(len(use), 1.5), np.full(len(PALM), 12.)][:, None]
            R, t, Y, d = S.rigid_bundle(lens, R, t, np.r_[X[use], pad.C], np.concatenate([O[use], J]), w, rounds=12,
                                        prior=.006, cut=cut, accel=(.3, .6), ease=ease, far=far, slack=slack_)
            d, bones = d[:len(use)], d[len(use):]
            with np.errstate(all="ignore"):
                keep[use[np.nanmedian(d, 1) > 3]] = False
        ease = S.agility(R, t, tem, lens.f)
        # Leitura que ficou de fora mas aponta para o mesmo lugar que os quadros em volta: confirma e passa a valer.
        for f in np.flatnonzero(tem & ~known):
            u = lens.project(pad.C @ R[f].T + t[f])
            size = max(np.ptp(u, 0).max(), lens.f * .08 / t[f, 2])
            fit = [(np.nanmean(np.linalg.norm(p - u, axis=1)) / size, p) for p, a, b in spare.get(int(f), ())
                   if np.trace(a.T @ R[f]) > 1 + 2 * np.cos(.5)]
            if fit and min(e_[0] for e_ in fit) < .25:
                known[f], J[:, f] = True, min(fit, key=lambda e_: e_[0])[1]
        even = np.arange(n) % 2 == 0
        Xh = refit(lens, R, t, X[hold], np.where((seen[hold] & even)[..., None], O[hold], np.nan), .006)
        e = np.linalg.norm(lens.project(np.einsum("tij,pj->pti", R, Xh) + t) - np.nan_to_num(O[hold]), axis=-1)[seen[hold] & ~even]
        test = float(np.median(e)) if len(e) else np.inf
        _, err, good = S.quality(d, 2.5)
        good = np.array(good)
        sure = (known & (good < 6)) | (good >= 8)
        joint = np.full(n, np.nan)
        measured_joint = known & np.isfinite(bones).any(0)
        joint[measured_joint] = np.nanmedian(bones[:, measured_joint], 0)
        how = ["textura" if g >= 6 else "esqueleto" if k_ else "ligacao" for g, k_ in zip(good, known)]
        err = [e_ if h == "textura" else round(float(b), 3) if h == "esqueleto" and np.isfinite(b) else None for e_, h, b in zip(err, how, joint)]
        uvw = lens.project(np.einsum("tij,pj->pti", R, pad.C) + t)
        seen_at = (uvw - lens.c) * zoom[None, :, None] + lens.c
        away = ((seen_at < 0) | (seen_at > 2 * lens.c)).any(-1).mean(0) > .5        # a palma está fora do quadro: não há o que medir
        lost = sum(h == "ligacao" and not o for h, o in zip(np.array(how)[tem], away[tem]))
        if log:
            log(f"volta {turn+1}: {len(use)} trilhas, prova {test:.2f} px, sem leitura {lost}")
        # Sem pose lida, a palma ao menos fica sobre a mão: o centro vem do que se vê no quadro.
        spot = np.full((n, 2), np.nan)
        for f in np.flatnonzero(tem & (np.array(how) == "ligacao")):
            p = row["leituras"]["p"][row["leituras"]["f"] == f]
            if len(p) >= 3:
                spot[f] = uv(f, np.median(p, 0))[PALM].mean(0)
            else:
                x, y, a, b = bounds(m[f])
                q = np.argwhere(m[f][y:y+b, x:x+a])[:, ::-1] + [x, y]
                spot[f] = uv(f, q.mean(0))
            to = lens.ray(spot[f][None])[0] * t[f, 2]
            t[f] += to - (R[f] @ pad.C.mean(0) + t[f]) * [1, 1, 0] - to * [0, 0, 1]
        if lost + 10 * test >= best:
            continue
        best = lost + 10 * test
        out = dict(junto=both if grip else None, fora=away, R=R, t=t, C=pad.C, tem=tem, origem=how, erro_px=err, bons=good, teste_px=round(test, 2), trilhas=O[use], d=d)
    return out

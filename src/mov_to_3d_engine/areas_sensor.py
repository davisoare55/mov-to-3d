"""Leitura única: lê o vídeo uma vez e guarda dados reutilizáveis por todas as áreas.

Lentes: pontos de textura (ida e volta no tempo), malha do rosto, mãos e máscaras.
Tudo sai em pixels da imagem original, em um .npz leve. Sem bpy.
"""
from pathlib import Path
import hashlib
from areas_progress import measured, report
import json
import os

import cv2
import numpy as np

import areas_host
from areas_blocks import append_frame, map_frames
from areas_clip import seek

FORMAT = 4
MODELS = Path(os.environ.get("MOV_TO_3D_MODELS") or areas_host.support() / "models").expanduser()
QUALITY = {"leve": 960, "padrao": 1280, "maxima": 1920}
FUNDO, ROSTO, MAO, CORPO = 0, 1, 2, 3
LK = dict(winSize=(21, 21), maxLevel=4,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, .01))


def signature(video, first, count, quality, masks, every):
    st = os.stat(video)
    mk = [masks and str(Path(masks).resolve())]
    if masks:
        files = sorted(Path(masks).glob("*.png"))
        mk += [len(files), max((f.stat().st_mtime_ns for f in files), default=0)]
    raw = json.dumps([FORMAT, str(Path(video).resolve()), st.st_size, st.st_mtime_ns, first, count,
                      quality, mk, every])
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _timeline(raw, first, fps):
    """Tempos do decodificador em segundos. Interpola buracos e sinaliza toda estimativa."""
    t = np.array(raw, dtype=float)
    use = np.zeros(len(t), bool)
    last = -1.
    for i, v in enumerate(t):
        if not np.isfinite(v) or v <= last or v < 0 or (v == 0 and first + i):
            continue
        if i + 2 < len(t) and last < t[i+1] < t[i+2] <= v:
            continue  # pico isolado
        last, use[i] = v, True
    ids = np.flatnonzero(use)
    idx = np.arange(len(t))
    if len(ids) < 2:
        return (first + idx) / fps, np.zeros(len(t), bool)
    lo, hi = ids[0], ids[-1]
    t = np.interp(idx, ids, t[ids])
    t[:lo] = np.maximum(0., t[lo] - lo / fps) + idx[:lo] * min(t[lo] / max(lo, 1), 1 / fps)
    t[hi+1:] = t[hi] + (idx[hi+1:] - hi) / fps
    return t, use


def load_frames(video, first, count, side, *, timing=False):
    """Decodifica uma vez. Devolve quadros reduzidos em cor, escala, tamanho e fps."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        cap.release()
        raise ValueError("Não consegui abrir o vídeo")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.
    raw = []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    full = count == 0
    if count < 0 or first < 0:
        cap.release()
        raise ValueError("Intervalo inválido")
    if full:
        count = max(0, total - first)
    seek(cap, first, video)
    frames, size, scale = [], None, 1.
    try:
        while full or len(frames) < count:
            ok, img = cap.read()
            if not ok:
                break
            if timing:
                raw.append(cap.get(cv2.CAP_PROP_POS_MSEC) * .001)
            if size is None:
                h, w = img.shape[:2]
                size = (w, h)
                scale = min(1., side / max(w, h))
                # Teto de memória: reduz a imagem em trechos longos, sem falhar.
                while count * w * h * scale**2 * 3 > 2.5e9 and scale * max(w, h) > 480:
                    scale *= .85
            if scale < 1:
                img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            frames = append_frame(frames, img, count)
            if len(frames)%8==0 and len(frames)<=count:
                report("Leitura · quadros|Reading · frames",len(frames),count)
        report("Leitura · quadros|Reading · frames",len(frames),len(frames))
    finally:
        cap.release()
    if len(frames) < 3:
        raise ValueError("O trecho precisa ter ao menos 3 quadros")
    if timing:
        return frames, scale, size, fps, *_timeline(raw, first, fps)
    return frames, scale, size, fps


def load_masks(folder, first, n, shape):
    """Máscaras opcionais numeradas pelo quadro do vídeo (0001.png...)."""
    if not folder:
        return None
    by = {int(f.stem): f for f in Path(folder).glob("*.png") if f.stem.isdigit()}
    out = np.zeros((n, *shape), np.uint8)
    found = 0
    for i in range(n):
        if first + i in by:
            m = cv2.imread(str(by[first + i]), 0)
            if m is not None:
                out[i] = cv2.resize(m, shape[::-1]) > 100
                found += 1
    if not found:
        raise ValueError("Nenhuma máscara corresponde aos quadros do trecho")
    return out


def _crop(img, box, size):
    h, w = img.shape[:2]
    x, y = np.floor(np.maximum(box[:2], 0)).astype(int)
    u, v = np.ceil(np.minimum(box[2:], [w, h])).astype(int)
    if u - x < 16 or v - y < 16:
        return None
    c = img[y:v, x:u]
    k = min(3., size / max(c.shape[:2]))
    c = cv2.cvtColor(cv2.resize(c, None, fx=k, fy=k), cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(c), np.array([x, y], float), np.array([u - x, v - y], float)


def _grow(p, k):
    a, b = p.min(0), p.max(0)
    c, r = (a + b) / 2, max(b - a) * k / 2
    return np.r_[c - r, c + r]


def head_boxes(body, score=None):
    """Onde está a cabeça segundo o corpo: um quadrado por quadro, nan sem corpo."""
    out = np.full((len(body), 4), np.nan)
    ok = np.isfinite(body[:, :13, 0]).all(1)
    head, neck = body[:, :11].mean(1), body[:, [11, 12]].mean(1)
    half = np.maximum(.95 * np.linalg.norm(neck - body[:, 0], axis=1), 1.6 * np.ptp(body[:, :11], axis=1).max(1))
    half = np.maximum(half, 12)[:, None]
    out[ok] = np.c_[head - half, head + half][ok]
    return out


def face_lens(frames, hints=None):
    """Malha 3D do rosto (468 pontos). Recorte guiado pelos vizinhos, nos dois sentidos.

    hints (n,4): caixa da cabeça vinda do corpo. Dá resolução a rostos pequenos e
    distantes, que o detector não vê no quadro inteiro.
    """
    import mediapipe as mp
    V = mp.tasks.vision
    n = len(frames)
    out = np.full((n, 468, 3), np.nan, np.float32)
    cfg = V.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODELS / "face_landmarker.task")),
        num_faces=1, min_face_detection_confidence=.4)
    with V.FaceLandmarker.create_from_options(cfg) as det:
        def run(i, box, inside=None):
            c = _crop(frames[i], box, 512)
            if c is None:
                return False
            img, o, s = c
            r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=img)).face_landmarks
            if not r:
                return False
            p = np.array([[l.x, l.y, l.z] for l in r[0][:468]])
            q = np.c_[p[:, :2] * s + o, p[:, 2] * s[0]]
            if inside is not None:
                m = q[:, :2].mean(0)
                if not ((m > inside[:2]) & (m < inside[2:])).all():
                    return False
            out[i] = q
            return True
        h, w = frames[0].shape[:2]
        for order, step in ((range(n), 1), (range(n - 1, -1, -1), -1)):
            for i in measured(order,"Rosto · ida|Forward · frames" if step==1 else "Rosto · volta|Backward · frames"):
                if np.isfinite(out[i, 0, 0]):
                    continue
                j = i - step
                near = 0 <= j < n and np.isfinite(out[j, 0, 0])
                hint = hints[i] if hints is not None and np.isfinite(hints[i, 0]) else None
                if near and run(i, _grow(out[j, :, :2], 1.6), hint):
                    continue
                if step == 1:
                    if hint is not None and any(run(i, _grow(hint.reshape(2, 2), k), hint) for k in (1., 1.5)):
                        continue
                    run(i, np.array([0, 0, w, h], float), hint)
    return out


def hand_lens(frames, masks):
    """Mãos: quadro inteiro, regiões das máscaras e vizinhos, nos dois sentidos."""
    import mediapipe as mp
    V = mp.tasks.vision
    n, (h, w) = len(frames), frames[0].shape[:2]
    cfg = V.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODELS / "hand_landmarker.task")),
        num_hands=4, min_hand_detection_confidence=.3, min_hand_presence_confidence=.3)
    found = [[] for _ in range(n)]
    with V.HandLandmarker.create_from_options(cfg) as det:
        def run(i, box):
            c = _crop(frames[i], box, 640)
            if c is None:
                return
            img, o, s = c
            r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=img))
            for lm, wl, hd in zip(r.hand_landmarks, r.hand_world_landmarks, r.handedness):
                p = np.array([[l.x, l.y] for l in lm]) * s + o
                size = np.ptp(p, axis=0).max()
                if masks is not None:
                    q = p.round().astype(int)
                    k = (q >= 0).all(1) & (q[:, 0] < w) & (q[:, 1] < h)
                    if not k.any() or masks[i][q[k, 1], q[k, 0]].mean() < .55:
                        continue
                row = dict(p=p, world=np.array([[l.x, l.y, l.z] for l in wl]),
                           score=float(hd[0].score), size=size)
                same = [k for k, a in enumerate(found[i])
                        if np.linalg.norm(a["p"].mean(0) - p.mean(0)) < .4 * max(size, a["size"])]
                if not same:
                    found[i].append(row)
                elif row["score"] > found[i][same[0]]["score"]:
                    found[i][same[0]] = row
        for i in measured(range(n),"Mãos · quadros|Hands · frames"):
            if masks is None:
                run(i, np.array([0, 0, w, h], float))
                continue
            k, _, st, _ = cv2.connectedComponentsWithStats(masks[i])
            for x, y, a, b, area in st[1:]:
                if area > .002 * w * h:
                    pad = .25 * max(a, b)
                    run(i, np.array([x - pad, y - pad, x + a + pad, y + b + pad]))
        for order, step in ((range(1, n), 1), (range(n - 2, -1, -1), -1)):
            for i in measured(order,"Recuperação das mãos · ida|Forward · frames" if step==1 else "Recuperação das mãos · volta|Backward · frames"):
                for a in list(found[i - step]):
                    if not any(np.linalg.norm(a["p"].mean(0) - b["p"].mean(0)) < .6 * a["size"]
                               for b in found[i]):
                        run(i, _grow(a["p"], 1.7))
    return _hand_tracks(found)


def _hand_tracks(found):
    """Só mãos vistas nos últimos 12 quadros concorrem, mantendo a ordem original."""
    n = len(found)
    tracks, active = [], []
    for i, rows in enumerate(found):
        if not rows:
            continue
        active = [a for a in active if i - tracks[a]["f"][-1] <= 12]
        centers = [r["p"].mean(0) for r in rows] if active else []
        pairs = sorted((np.linalg.norm(center - centers[b]) / r["size"], a, b)
                       for a in active for center in (tracks[a]["p"][-1].mean(0),)
                       for b, r in enumerate(rows))
        ua, ub = set(), set()
        for d, a, b in pairs:
            if d < .9 and a not in ua and b not in ub:
                ua.add(a); ub.add(b)
                for key, val in (("f", i), ("p", rows[b]["p"]), ("world", rows[b]["world"]),
                                 ("score", rows[b]["score"])):
                    tracks[a][key].append(val)
        for b, r in enumerate(rows):
            if b not in ub:
                active.append(len(tracks))
                tracks.append(dict(f=[i], p=[r["p"]], world=[r["world"]], score=[r["score"]]))
    tracks = sorted((t for t in tracks if len(t["f"]) >= max(3, .05 * n)), key=lambda t: -len(t["f"]))[:6]
    P = np.full((len(tracks), n, 21, 2), np.nan, np.float32)
    W = np.full((len(tracks), n, 21, 3), np.nan, np.float32)
    S = np.zeros((len(tracks), n), np.float32)
    for a, t in enumerate(tracks):
        P[a, t["f"]], W[a, t["f"]], S[a, t["f"]] = t["p"], t["world"], t["score"]
    return P, W, S


def body_lens(frames, timestamps_s=None):
    """Corpo: 33 pontos por pessoa em foco, com vídeo contínuo."""
    import mediapipe as mp
    V = mp.tasks.vision
    n = len(frames)
    P, W, S = np.full((n, 33, 2), np.nan, np.float32), np.full((n, 33, 3), np.nan, np.float32), np.zeros((n, 33), np.float32)
    cfg = V.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODELS / "pose_landmarker_heavy.task")),
        running_mode=V.RunningMode.VIDEO)
    h, w = frames[0].shape[:2]
    ms = -1
    with V.PoseLandmarker.create_from_options(cfg) as det:
        for i, f in enumerate(measured(frames,"Pose · quadros|Pose · frames")):
            k = min(1., 720 / max(h, w))
            img = cv2.cvtColor(cv2.resize(f, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            ms = max(ms + 1, round(1000 * timestamps_s[i]) if timestamps_s is not None else i * 33)
            r = det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=img), ms)
            if r.pose_landmarks:
                P[i] = [[l.x * w, l.y * h] for l in r.pose_landmarks[0]]
                W[i] = [[l.x, l.y, l.z] for l in r.pose_world_landmarks[0]]
                S[i] = [min(l.visibility, l.presence) for l in r.pose_landmarks[0]]
    return body_check(frames, P, W, S)


# Juntas que os dois leitores de corpo têm em comum: ombros, cotovelos, punhos e quadris.
BOTH = {11: "left_shoulder_1_joint", 12: "right_shoulder_1_joint", 13: "left_forearm_joint", 14: "right_forearm_joint",
        15: "left_hand_joint", 16: "right_hand_joint", 23: "left_upLeg_joint", 24: "right_upLeg_joint"}


def body_mac(frames):
    """Pessoas de cada quadro: (pessoas, 8 juntas, x y confiança). No Mac, o leitor do sistema; fora dele, o RTMO. None sem nenhum dos dois."""
    from concurrent.futures import ThreadPoolExecutor
    try:
        import objc
        import Vision
        from Foundation import NSData
    except ImportError:
        import areas_second as second
        if not second.there(second.BODY):
            return None
        with ThreadPoolExecutor(2) as pool:     # a rede já usa vários núcleos
            return map_frames(pool, second.body, frames)

    def one(im):
        h, w = im.shape[:2]
        with objc.autorelease_pool():
            ask = Vision.VNDetectHumanBodyPoseRequest.alloc().init()
            raw = cv2.imencode(".bmp", _thumb(im, 1280))[1].tobytes()
            Vision.VNImageRequestHandler.alloc().initWithData_options_(NSData.dataWithBytes_length_(raw, len(raw)), None).performRequests_error_([ask], None)
            out = []
            for o in ask.results() or []:
                got = o.recognizedPointsForGroupKey_error_("VNIPOAll", None)[0] or {}
                q = [got.get(j) for j in BOTH.values()]
                q = np.array([[v.x() * w, (1 - v.y()) * h, v.confidence()] if v is not None else [0, 0, 0] for v in q])
                if (q[:, 2] > .3).sum() >= 4:
                    out.append(q)
        return np.array(out).reshape(-1, 8, 3)
    with ThreadPoolExecutor(os.cpu_count() or 4) as pool:
        return map_frames(pool, one, frames)


def body_main(seen, P):
    """Qual das pessoas vistas é a principal: a maior, a que continua e a que o primeiro leitor segue."""
    pts = list(BOTH)
    size = lambda q: np.ptp(q[q[:, 2] > .3, :2], 0).max() + 1.
    best, back = [], []
    for f, rows in enumerate(seen):
        cost, link = np.zeros(len(rows) + 1), np.zeros(len(rows) + 1, int)
        cost[-1] = 3. if len(rows) else 0.      # ninguém
        top = max([size(q) for q in rows], default=1.)
        for i, q in enumerate(rows):
            cost[i] = np.log(top / size(q))
            k = q[:, 2] > .3
            if np.isfinite(P[f, 0, 0]):
                cost[i] += min(1.5, 2 * np.median(np.linalg.norm(P[f, pts][k] - q[k, :2], axis=1)) / size(q))
        if f:
            step = np.full((len(rows) + 1, len(seen[f - 1]) + 1), .5)
            for i, q in enumerate(rows):
                for j, r in enumerate(seen[f - 1]):
                    k = (q[:, 2] > .3) & (r[:, 2] > .3)
                    step[i, j] = min(2., 3 * np.median(np.linalg.norm(q[k, :2] - r[k, :2], axis=1)) / size(r)) if k.any() else 2.
            total = step + best[-1]
            link = total.argmin(1)
            cost = cost + total.min(1)
        best.append(cost); back.append(link)
    i, out = int(np.argmin(best[-1])), [None] * len(seen)
    for f in range(len(seen) - 1, -1, -1):
        out[f] = seen[f][i] if i < len(seen[f]) else None
        i = back[f][i]
    return out


def body_check(frames, P, W, S):
    """Confere o corpo com o segundo leitor. Onde discordam, lê de novo no recorte certo; se não resolver, fica sem medida.

    O primeiro leitor dá as juntas em 3D, mas perde a pessoa com os braços para o alto ou cortada pela borda,
    e aí encolhe o corpo para dentro do rosto. O segundo só dá 2D e não cai nessa.
    """
    seen = body_mac(frames)
    if seen is None:
        return P, W, S
    import mediapipe as mp
    V, pts = mp.tasks.vision, list(BOTH)

    def away(p, q):
        """Distância entre as leituras em relação ao tamanho do corpo: a mediana e a pior."""
        k = q[:, 2] > .3
        d = np.linalg.norm(p[pts][k] - q[k, :2], axis=1) / (np.ptp(q[k, :2], 0).max() + 1.)
        return max(np.median(d) / .07, d.max() / .25)
    who, det = body_main(seen, P), None
    for f, q in enumerate(who):
        if q is None:
            continue
        now = away(P[f], q) if np.isfinite(P[f, 0, 0]) else np.inf
        if now < 1:
            continue
        if det is None:
            det = V.PoseLandmarker.create_from_options(V.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(MODELS / "pose_landmarker_heavy.task")),
                running_mode=V.RunningMode.IMAGE, min_pose_detection_confidence=.3, min_pose_presence_confidence=.3))
        best = None
        for k in (1.2, 1.6, 1.05, 1.4, 2.2, 1.9):
            c = _crop(frames[f], _grow(q[q[:, 2] > .3, :2], k), 512)
            if c is None:
                continue
            img, o, s = c
            r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=img))
            if r.pose_landmarks:
                p = np.array([[l.x, l.y] for l in r.pose_landmarks[0]]) * s + o
                d = away(p, q)
                if best is None or d < best[0]:
                    best = d, p, [[l.x, l.y, l.z] for l in r.pose_world_landmarks[0]], [min(l.visibility, l.presence) for l in r.pose_landmarks[0]]
                if d < .6:
                    break
        if best is not None and best[0] < min(1.3, now):
            P[f], W[f], S[f] = best[1:]
        elif 2 < now < np.inf:      # corpo inventado é pior que corpo sem medida
            P[f], W[f], S[f] = np.nan, np.nan, 0
    if det is not None:
        det.close()
    return P, W, S


def fill_time(a):
    """Preenche lacunas só para montar as regiões, nunca como medição."""
    a = a.copy()
    ok = np.isfinite(a.reshape(len(a), -1)[:, 0])
    if not ok.any():
        return a
    t = np.arange(len(a))
    f = a.reshape(len(a), -1)
    for c in range(f.shape[1]):
        f[~ok, c] = np.interp(t[~ok], t[ok], f[ok, c])
    return a


def segment(n, shape, face, hands, masks):
    """Mapa de regiões por quadro a partir das próprias lentes."""
    h, w = shape
    out = np.zeros((n, h, w), np.uint8)
    F = fill_time(face)
    seen = np.isfinite(F[0, 0, 0])
    for i in range(n):
        if seen:
            hull = cv2.convexHull(F[i, :, :2].astype(np.float32)).astype(np.int32)
            a, b = F[i, :, :2].min(0), F[i, :, :2].max(0)
            s, c = b - a, (a + b) / 2
            cv2.ellipse(out[i], tuple(map(int, (c[0], c[1] - .1 * s[1]))),
                        tuple(map(int, (s[0] * .85, s[1] * .85))), 0, 0, 360, CORPO, -1)
            cv2.rectangle(out[i], (int(c[0] - 1.9 * s[0]), int(b[1])), (int(c[0] + 1.9 * s[0]), h), CORPO, -1)
            cv2.fillConvexPoly(out[i], hull, ROSTO)
        if masks is not None:
            out[i][cv2.dilate(masks[i], np.ones((9, 9))) > 0] = MAO
        else:
            for p in hands[:, i]:
                if np.isfinite(p[0, 0]):
                    m = np.zeros((h, w), np.uint8)
                    cv2.fillConvexPoly(m, cv2.convexHull(p.astype(np.float32)).astype(np.int32), 1)
                    k = int(np.ptp(p, axis=0).max() * .18) | 1
                    out[i][cv2.dilate(m, np.ones((k, k))) > 0] = MAO
    return out


def _thumb(img, side):
    h, w = img.shape[:2]
    k = min(1., side / max(h, w))
    return cv2.resize(img, (max(1, round(w*k)), max(1, round(h*k))),
                      interpolation=cv2.INTER_AREA) if k < 1 else img


def _inspect(gray):
    """Alertas relativos ao entorno. Borrão não identifica a causa (foco ou movimento)."""
    n = len(gray)
    small = []
    for g in gray:
        small = append_frame(small, _thumb(g, 240), n)
    light = np.array([cv2.mean(f)[0] for f in small], np.float32)
    sharp = np.array([cv2.meanStdDev(cv2.Laplacian(f, cv2.CV_32F))[1].item()**2
                      for f in small], np.float32)
    repeated = np.zeros(n, bool)
    change = np.zeros(n, np.float32)
    for i in range(1, n):
        change[i] = cv2.mean(cv2.absdiff(small[i], small[i-1]))[0]
        repeated[i] = (light[i] == light[i-1] and np.array_equal(small[i], small[i-1])
                       and np.array_equal(gray[i], gray[i-1]))
    black = np.array([cv2.minMaxLoc(f)[1] <= 8 for f in small])
    white = np.array([cv2.minMaxLoc(f)[0] >= 247 for f in small])
    flash = np.zeros(n, bool)
    blur = np.zeros(n, bool)
    for i, f in enumerate(small):
        local = sharp[max(0, i-4):i+5]
        blur[i] = not (black[i] or white[i]) and sharp[i] < .18 * np.median(local)
        if not 0 < i < n-1 or black[i] or white[i]:
            continue
        a, b = small[i-1], small[i+1]
        delta = light[i] - .5 * (light[i-1] + light[i+1])
        if abs(delta) >= 24 and abs(light[i-1] - light[i+1]) < 12:
            # Rejeita cortes: o salto de luz precisa ser espacialmente coerente.
            change = f.astype(np.float32) - cv2.addWeighted(a, .5, b, .5, 0.)
            change = cv2.blur(change, (7, 7))
            flash[i] = (np.abs(change - delta) < max(14., abs(delta)*.55)).mean() > .65
    return dict(brightness=light, sharpness=sharp, change=change, repeated=repeated, flash=flash,
                blur=blur, black=black, white=white)


def point_lens(frames, seg, every, per_class=(260, 420, 260, 160), *, diagnostics=None):
    """Pontos semeados ao longo do trecho e seguidos para frente e para trás.

    Cada passo confere ida e volta. Um ponto termina ao trocar de região,
    por isso um dedo na frente do rosto não arrasta a malha.
    """
    n, (h, w) = len(frames), frames[0].shape[:2]
    gray = []
    for f in frames:
        gray = append_frame(gray, cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), n)
    qa = _inspect(gray)
    if diagnostics is not None:
        diagnostics.update(qa)
    blank = qa["black"] | qa["white"]
    for i in np.flatnonzero(qa["flash"] & ~blank):
        light = qa["brightness"]
        bias = float(.5 * (light[i-1] + light[i+1]) - light[i])
        gray[i] = cv2.addWeighted(gray[i], 1., gray[i], 0., bias)
    seeds = {*range(0, n, every), n - 1}
    seeds.update(np.flatnonzero(blank[:-1] & ~blank[1:]) + 1)
    used = set()

    def sow(s, near=None):
        """Pontos novos no quadro s, longe dos que já estão lá."""
        pts, cls = [], []
        for c, budget in enumerate(per_class):
            if near is not None and c != FUNDO:
                continue
            m = (seg[s] == c).astype(np.uint8)
            m = cv2.erode(m, np.ones((7, 7)))
            area = int(m.sum())
            if area < 300:
                continue
            gap = max(4, .6 * np.sqrt(area / budget))
            if near is not None:
                for x, y in near.astype(int):
                    cv2.circle(m, (int(x), int(y)), int(gap), 0, -1)
            p = cv2.goodFeaturesToTrack(gray[s], budget, .002, gap, mask=m, blockSize=7)
            if p is not None:
                pts.append(p[:, 0]); cls += [c] * len(p)
        used.add(s)
        return np.concatenate(pts).astype(np.float32) if pts else np.zeros((0, 2), np.float32), np.array(cls, int)

    for s in sorted(seeds):
        if blank[s]:
            continue
        if qa["blur"][s]:
            # Prefere um vizinho nítido sem atravessar um quadro inutilizável.
            for q in (s+1, s-1):
                if 0 <= q < n and not blank[q] and not qa["blur"][q] and q not in seeds:
                    s = q
                    break
        used.add(s)
    plan = sorted(used)
    tr, cls, seed = [], [], []      # blocos por semente

    def advance(i, j, cur, kind):
        """Leva pontos de i para j, conferindo a volta. Os perdidos tentam uma janela maior."""
        q, a, _ = cv2.calcOpticalFlowPyrLK(gray[i], gray[j], cur[:, None].copy(), None, **LK)
        r, b, _ = cv2.calcOpticalFlowPyrLK(gray[j], gray[i], q, None, **LK)
        q, r = q[:, 0], r[:, 0]
        ok = (a[:, 0] > 0) & (b[:, 0] > 0) & (np.linalg.norm(r - cur, axis=1) < .6)
        miss = np.flatnonzero(~ok & (kind == FUNDO))
        if len(miss) and ok.sum() >= 12:
            # Borrão de corrida: parte do movimento comum da cena e olha uma área maior.
            H, _ = cv2.findHomography(cur[ok], q[ok], cv2.RANSAC, 4.)
            if H is not None:
                at = cv2.perspectiveTransform(cur[miss][:, None], H).astype(np.float32)
                wide = dict(LK, winSize=(41, 41), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
                q2, a, _ = cv2.calcOpticalFlowPyrLK(gray[i], gray[j], cur[miss][:, None].copy(), at.copy(), **wide)
                r2, b, _ = cv2.calcOpticalFlowPyrLK(gray[j], gray[i], q2, cur[miss][:, None].copy(), **wide)
                fine = (a[:, 0] > 0) & (b[:, 0] > 0) & (np.linalg.norm(r2[:, 0] - cur[miss], axis=1) < .6)
                fine &= np.linalg.norm(q2[:, 0] - at[:, 0], axis=1) < .04 * max(h, w)
                q[miss[fine]] = q2[fine, 0]
                ok[miss[fine]] = True
        ok &= (q >= 2).all(1) & (q[:, 0] < w - 2) & (q[:, 1] < h - 2)
        z = q.clip(0, [w - 1, h - 1]).astype(int)
        return q, ok & (seg[j][z[:, 1], z[:, 0]] == kind)

    def sweep(step, grow):
        nonlocal tr, cls, seed
        order = range(n) if step == 1 else range(n - 1, -1, -1)
        for i in measured(order,"Pontos · ida|Forward · frames" if step==1 else "Pontos · volta|Backward · frames"):
            if grow and i in plan:
                p, c = sow(i)
                block = np.full((len(p), n, 2), np.nan, np.float32)
                block[:, i] = p
                tr.append(block); cls.append(c); seed.append(np.full(len(p), i))
                last[0] = i
            j = i + step
            if not 0 <= j < n:
                break
            if blank[i] or blank[j]:
                continue
            index, points, kinds = [], [], []
            for b, (t, c, s) in enumerate(zip(tr, cls, seed)):
                if not len(s) or (i - s[0]) * step < 0 or abs(i - s[0]) >= 4 * every:
                    continue
                k = np.flatnonzero(np.isfinite(t[:, i, 0]))
                index.append((b, k)); points.append(t[k, i]); kinds.append(c[k])
            if not index or not sum(map(len, points)):
                continue
            cur, kind = np.concatenate(points), np.concatenate(kinds)
            if qa["repeated"][max(i, j)]:
                z = cur.astype(int)
                q, ok = cur, seg[j][z[:, 1], z[:, 0]] == kind
            else:
                q, ok = advance(i, j, cur, kind)
            o = 0
            for b, k in index:
                g = ok[o:o + len(k)]
                tr[b][k[g], j] = q[o:o + len(k)][g]
                o += len(k)
            # Fundo quase sem pontos: planta outros ali mesmo, sem esperar a próxima semente.
            alive = ok & (kind == FUNDO)
            if grow and alive.sum() < .5 * per_class[FUNDO] and j - last[0] >= 5 and j not in plan and not qa["blur"][j]:
                p, c = sow(j, q[alive])
                if len(p) >= 20:
                    block = np.full((len(p), n, 2), np.nan, np.float32)
                    block[:, j] = p
                    tr.append(block); cls.append(c); seed.append(np.full(len(p), j))
                last[0] = j
    last = [-99]
    # Uma varredura por sentido, com todos os pontos vivos juntos.
    sweep(1, True)
    sweep(-1, False)
    if not sum(map(len, seed)):
        return np.zeros((0, n, 2), np.float32), np.zeros(0, int), np.zeros(0, int)
    tr, cls, seed = np.concatenate(tr), np.concatenate(cls).astype(int), np.concatenate(seed)
    keep = np.isfinite(tr[..., 0]).sum(1) >= 4
    return tr[keep], cls[keep], seed[keep]


def load_part(path, skip=()):
    """Uma parte guardada. Arquivo ausente ou truncado conta como não lido."""
    import zipfile
    try:
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files if k not in skip}
    except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):
        return None


def save_part(path, data, fast=False):
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    if fast:
        np.savez(tmp, **data)
    else:
        import zipfile
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for key, value in data.items():
                with archive.open(key + ".npy", "w", force_zip64=True) as entry:
                    np.lib.format.write_array(entry, np.asanyarray(value), allow_pickle=False)
    os.replace(tmp, path)
    return data


def digest(*items):
    return digest_stream(items)


def digest_stream(items):
    h = hashlib.sha256()
    for v in items:
        if isinstance(v, np.ndarray):
            h.update(str((v.dtype.str, v.shape)).encode())
            h.update(np.ascontiguousarray(v))
        else:
            h.update(json.dumps(v).encode())
    return h.hexdigest()[:16]


def read_once(video, first=0, count=0, quality="leve", masks=None, cache=None, every=12, log=print, people=1, retain_keys=False, body=True, defer_keys=False, ahead=None):
    """Executa só as lentes que faltam. Cada parte tem o próprio arquivo e a própria dependência.

    rosto e corpo: vídeo e número de pessoas. mãos: vídeo e máscaras.
    pontos: vídeo e regiões, que vêm de rosto, mãos, máscaras e, com várias pessoas, corpos.
    """
    import time
    if not 1 <= people <= 6:
        raise ValueError("Selecione de 1 a 6 pessoas")
    base = signature(video, first, count, quality, None, every)
    full = signature(video, first, count, quality, masks, every)
    cache = Path(cache or areas_host.cache())
    cache.mkdir(parents=True, exist_ok=True)
    # Leituras inteiras da versão anterior continuam valendo.
    old = cache / f"leitura-{full}{f'-p{people}-2' if people > 1 else ''}.npz"
    data = load_part(old) if old.is_file() else None
    if data is not None:
        log("Leitura reaproveitada")
        return data
    times, t, held, fresh, followed = {}, time.time(), {}, [], {}

    def lap(name):
        nonlocal t
        times[name] = round(time.time() - t, 2)
        log(f"{name}: {times[name]} s")
        t = time.time()

    def frames():
        """O vídeo só é decodificado se alguma lente precisar dele."""
        if "frames" not in held:
            out = load_frames(video, first, count, QUALITY[quality], timing=True)
            held["frames"] = out[0]
            held["video"] = dict(zip(("k", "size", "fps", "ts", "measured"), map(np.array, out[1:])),
                                 n=np.array(len(out[0])), shape=np.array(out[0][0].shape[:2]))
        return held["frames"]

    def part(name, make, skip=()):
        path = cache / f"{name}.npz"
        out = load_part(path, skip) if path.is_file() else None
        if out is None:
            fresh.append(name)
            out = save_part(path, make())
        return out

    def opened():
        frames()
        return held["video"]
    info = part(f"video-{base}", opened)
    n, shape, k = int(info["n"]), tuple(map(int, info["shape"])), float(info["k"])
    every = max(every, n // 10)   # trecho longo: menos sementes, vida mais longa
    if fresh:
        lap("abrir vídeo")
    mk = None

    def mask():
        nonlocal mk
        if mk is None and masks:
            mk = load_masks(masks, first, n, shape)
        return mk

    def faces():
        if people == 1:
            hints = head_boxes(followed["body"].result()["p"][0]) if body else None
            return dict(face=face_lens(frames(), hints)[None])
        from areas_people import detect
        return dict(face=detect(frames(), people, MODELS, "face")[0])

    def hands():
        return dict(zip(("p", "world", "score"), hand_lens(frames(), mask())))

    def bodies():
        if people == 1:
            return dict(zip(("p", "world", "score"), (v[None] for v in body_lens(frames(), info["ts"]))))
        from areas_people import detect
        return dict(zip(("p", "world", "score"), detect(frames(), people, MODELS, "body")))
    face_key = str(people) + ("-retrato" if people>1 and shape[0]>1.35*shape[1] else "")
    if people == 1 and body:
        face_key += "-guiado2"    # o corpo mostra onde procurar rostos pequenos
    jobs = {f"rosto-{base}-{face_key}": faces, f"maos-{full}": hands}
    if body or people > 1:
        jobs[f"corpo-{base}-{people}" + ("-conferido" if people == 1 else "")] = bodies
    before = len(fresh)
    if any(not (cache / f"{name}.npz").is_file() for name in jobs):
        frames()
        mask()
        if ahead is not None:       # a identificação não depende das lentes: começa já
            ahead(base, first, frames())
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(3) as pool:   # lentes independentes, ao mesmo tempo
        # O corpo entra primeiro na fila: a leitura do rosto espera por ele.
        for name in sorted(jobs, key=lambda x: not x.startswith("corpo")):
            followed["body" if name.startswith("corpo") else name] = pool.submit(part, name, jobs[name])
        F, H, *B = [followed["body" if x.startswith("corpo") else x].result() for x in jobs]
    face, hp = F["face"], H["p"]
    B = B[0] if B else dict(p=np.full((1, n, 33, 2), np.nan, np.float32), world=np.full((1, n, 33, 3), np.nan, np.float32),
                            score=np.zeros((1, n, 33), np.float32))
    if len(fresh) > before:
        lap(" e ".join(dict(rosto="rosto", maos="mãos", corpo="corpo")[x.split("-")[0]] for x in fresh[before:]))

    def regions():
        if "seg" not in held:
            seg = segment(n, shape, face[0], hp, mask())
            if people > 1:
                from areas_people import mask_people
                mask_people(seg, face, B["p"], B["score"])
                # Preserve as mãos sobre a face.
                for i, frame in enumerate(seg):
                    for hand in hp[:, i]:
                        if np.isfinite(hand).all():
                            cv2.fillConvexPoly(frame, cv2.convexHull(hand.astype(np.float32)).astype(np.int32), MAO)
            held["seg"] = seg
        return held["seg"]
    # O conteúdo das regiões decide se os pontos mudam, não o pedido que as gerou.
    tag = str(part(f"regioes-{full}-{face_key}", lambda: dict(tag=np.array(digest(regions()))))["tag"])

    def points():
        qa = {}
        xy, cl, seed = point_lens(frames(), regions(), every, diagnostics=qa)
        from areas_link import same_take
        from areas_solve import find_cuts
        cuts = find_cuts(dict(tracks=xy / k, cls=cl, size=info["size"], change=qa["change"]))
        return dict(qa, tracks=xy / k, cls=cl, seed=seed, cortes=np.array([c for c in cuts if not same_take(frames(), c)], int))
    before = len(fresh)
    P = part(f"pontos-{base}-{tag}-5", points)
    if len(fresh) > before:
        lap("regiões e pontos ida e volta")

    from areas_solve import find_cuts
    place_cuts = find_cuts(P) if retain_keys else []

    def places():
        ids, cuts = np.unique(np.linspace(0, n-1, min(12, n), dtype=int)), place_cuts
        if retain_keys:
            ids = np.unique(np.r_[ids, depth_frames(n, cuts)])
        images, seg = frames(), regions()
        gray = np.stack([_thumb(cv2.cvtColor(images[i], cv2.COLOR_BGR2GRAY), 320) for i in ids])
        out = dict(place_frames=ids, place_gray=gray,
                   place_mask=np.stack([cv2.resize(np.uint8(seg[i] == FUNDO)*255, gray.shape[:0:-1],
                                                   interpolation=cv2.INTER_NEAREST) for i in ids]))
        if retain_keys:
            ids = wanted(n, cuts)
            if len(ids) <= 24:
                out["frames_idx"] = np.array(ids)
                out["frames_bgr"] = np.stack([_thumb(images[i], 1008) for i in ids])
        return out
    revision = 6 if len(place_cuts) else 5
    keys = f"chaves-{base}-{tag}-{int(retain_keys)}-{revision}"
    K = part(keys, places, ("frames_bgr",) if defer_keys else ())
    if defer_keys and "frames_idx" in K and "frames_bgr" not in K:
        # Apenas a CLI pede leitura tardia. Nenhum caminho vem do conteúdo do NPZ.
        K["_keys_file"] = cache / f"{keys}.npz"
    if not fresh:
        log("Leitura reaproveitada")
    elif len(fresh) < len(jobs) + 4:
        log("Refeito só: " + ", ".join(x.split("-")[0] for x in fresh))
    extra = dict(faces_extra=face[1:] / k, bodies_extra=B["p"][1:] / k, worlds_extra=B["world"][1:],
                 scores_extra=B["score"][1:]) if people > 1 else {}
    return dict(size=info["size"], fps=info["fps"], first=np.array(first), n=info["n"],
                timestamps_s=info["ts"], timestamp_measured=info["measured"], **P, **K, **extra,
                face=face[0] / k, hands=hp / k, hands_world=H["world"], hands_score=H["score"],
                body=B["p"][0] / k, body_world=B["world"][0], body_score=B["score"][0],
                key=np.array(base), times=np.array(json.dumps(times, ensure_ascii=False)))


SAM_NAMES = dict(pessoa="person", mao="hand", cabelo="hair", camisa="shirt", roupa="clothes", animal="animal",
                 passaro="bird", cachorro="dog", gato="cat", cavalo="horse", arvore="tree", planta="plant", flor="flower",
                 grama="grass", ceu="sky", nuvem="cloud", agua="water", montanha="mountain", carro="car", moto="motorcycle",
                 bicicleta="bicycle", predio="building", casa="house", rua="road", chao="floor", parede="wall", porta="door",
                 janela="window", mesa="table", cadeira="chair", sofa="couch", cama="bed", tela="computer screen",
                 celular="cell phone", quadro="picture frame", copo="cup", garrafa="bottle", livro="book", bolsa="bag",
                 bola="ball", microfone="microphone", rosto="face", cabeca="head", pe="foot", oculos="glasses", chapeu="hat",
                 comida="food", instrumento="tool", seringa="syringe", caneta="pen", caixa="box", placa="sign", semaforo="traffic light",
                 olho="eye", boca="mouth", nariz="nose", orelha="ear", barba="beard", braco="arm", perna="leg", dedo="finger",
                 pele="skin", unha="nail", anel="ring", relogio="watch", joia="jewelry", coroa="crown", bone="cap",
                 calca="pants", sapato="shoe", tenis="sneaker", vestido="dress", jaleco="lab coat", gravata="tie", luva="glove",
                 mascara="mask", hipopotamo="hippopotamus", leao="lion", elefante="elephant", zebra="zebra", vaca="cow",
                 peixe="fish", borboleta="butterfly", inseto="insect", caminhao="truck", onibus="bus", aviao="airplane",
                 barco="boat", trem="train", ponte="bridge", poste="pole", cerca="fence", telhado="roof", escada="stairs",
                 mar="sea", praia="beach", areia="sand", pedra="rock", rio="river", sol="sun", folha="leaf", galho="branch",
                 lata="can", xicara="mug", prato="plate", faca="knife", garfo="fork", colher="spoon", panela="pot",
                 notebook="laptop", teclado="keyboard", camera="camera", tripe="tripod", televisao="television", papel="paper",
                 vidro="glass", fio="wire", fumaca="smoke", fogo="fire", tecido="fabric",
                 lampada="lamp", luz="light", espelho="mirror", cortina="curtain", tapete="rug", almofada="pillow", planta_vaso="potted plant",
                 crianca="child", homem="man", mulher="woman", bebe="baby", medico="doctor", texto="text", logo="logo",
                 brinquedo="toy", ferramenta="tool", agulha="needle", bisturi="scalpel", cateter="catheter", veia="vein",
                 raquete="racket", skate="skateboard", capacete="helmet", camiseta="shirt", bandeira="flag",
                 toalha="towel", cachecol="scarf", pano="cloth", coelho="rabbit", urso="bear", mala="suitcase")
COMMON = ["pessoa", "animal", "arvore", "planta", "carro", "predio", "ceu", "parede", "mesa", "tela", "quadro"]


def plain(name):
    import unicodedata
    return unicodedata.normalize("NFKD", name.strip().lower()).encode("ascii", "ignore").decode()


def key_frames(n, cuts, many):
    """Quadros-chave repartidos pelos planos, sempre com pelo menos um em cada um."""
    edge = [0, *cuts, n]
    out = set()
    for a, b in zip(edge[:-1], edge[1:]):
        k = max(1, round(many * (b - a) / n))
        out |= {int(a + (i + .5) * (b - a) / k) for i in range(k)}
    return sorted(out)


def depth_frames(n, cuts, samples=8):
    """Offer a second independent view per shot within the map budget, keeping existing samples."""
    original = key_frames(n, cuts, samples)
    if samples != 8 or len(cuts) == 0:
        return original
    frames = set(original)
    edges = [0, *cuts, n]
    # Short shots with one observation cannot validate a link.
    # Limit extra depth work even for heavily edited videos.
    spans = [(a, b) for a, b in zip(edges, edges[1:]) if b - a >= 4]
    for a, b in sorted(spans, key=lambda ab: ab[0] - ab[1]):
        if len(frames) >= 24:
            break
        i = int(np.searchsorted(original, a))
        if i + 1 == len(original) or original[i + 1] >= b:
            frames.add(a + (b - a) // 8)
    return sorted(frames)


def wanted(n, cuts):
    """Quadros que a profundidade e a identificação vão pedir, dentro do limite do que se guarda."""
    from areas_target import look_at
    ids = sorted(set(depth_frames(n, cuts) + key_frames(n, cuts, 3)))
    every = sorted(set(ids + look_at(n, cuts)))
    return every if len(every) <= 24 else ids


def world_once(data, video, cuts=(), names=(), depth=True, cache=None, log=print, looks=3, depth_samples=8, look_frames=None, map_views=True, children=None):
    """Profundidade e nomes. Cada parte é guardada: pedir um nome novo não refaz os antigos."""
    import subprocess
    import tempfile
    cache = Path(cache or areas_host.cache())
    # Profundidade e nomes dependem só do vídeo: mudar pessoas ou corpo não os refaz.
    base, n, first = str(data["key"]).split("-")[0], int(data["n"]), int(data["first"])
    names = list(dict.fromkeys(SAM_NAMES.get(plain(x), x.strip()) for x in names))
    kd = (depth_frames if map_views else key_frames)(n, cuts, depth_samples)
    kn = list(look_frames) if look_frames else key_frames(n, cuts, looks)
    # Conserve os nomes de arquivo padrão sem acoplar os dois calendários.
    def tag(d, labels):
        return hashlib.sha256(json.dumps([d, labels]).encode()).hexdigest()[:8]
    cache.mkdir(parents=True,exist_ok=True)
    td, tn = tag(kd,key_frames(n,cuts,3)), tag(key_frames(n,cuts,8),kn)
    where = {"": cache / f"prof-{base}-{td}.npz"} if depth else {}
    where.update({x: cache / f"nome-{base}-{tn}-{hashlib.sha256(x.encode()).hexdigest()[:10]}.npz" for x in names})
    ready = {}
    for x,path in where.items():
        item = load_part(path) if path.is_file() else None
        required = ("frames","obj","obj_masks","shape","thumbs") if x else ("depth_frames","depth")
        if item and all(k in item for k in required) and np.array_equal(item[required[0]],kn if x else kd):
            ready[x] = item
    todo = [x for x in where if x not in ready]
    if todo:
        python = areas_host.vision_python()
        if not python.is_file():
            raise ValueError("A identificação e a profundidade precisam do ambiente .venv-sam31")
        from contextlib import ExitStack
        if "_keys_file" in data:
            saved = load_part(data.pop("_keys_file")) or {}
            if np.array_equal(saved.get("frames_idx"),data["frames_idx"]) and "frames_bgr" in saved:
                data["frames_bgr"] = saved["frames_bgr"]
        reuse = dict(zip(data.get("frames_idx", []), data.get("frames_bgr", [])))
        needed = set(kd if "" in todo else ()) | set(kn if any(todo) else ())
        with ExitStack() as stack, tempfile.TemporaryDirectory() as tmp:
            cap = None
            if not needed.issubset(reuse):
                cap = cv2.VideoCapture(str(video))
                stack.callback(cap.release)
            tmp = Path(tmp)

            def run(frames, label, **job):
                imgs = []
                common_size = next((reuse[f].shape[1::-1] for f in frames if f in reuse), None)
                for f in frames:
                    if f in reuse:
                        imgs.append(reuse[f])
                        continue
                    seek(cap, first + f, video)
                    ok, img = cap.read()
                    if not ok:
                        raise ValueError("Não consegui ler um quadro-chave")
                    k = min(1., 1008 / max(img.shape[:2]))
                    image = cv2.resize(img, common_size, fx=k, fy=k, interpolation=cv2.INTER_AREA)
                    if len(reuse) < 24:
                        reuse[f] = image
                    imgs.append(image)
                np.save(tmp / "k.npy", np.stack(imgs))
                (tmp / "j.json").write_text(json.dumps(dict(job, frames=str(tmp / "k.npy"), out=str(tmp / "o.npz"))))
                command = [str(python), str(Path(__file__).with_name("areas_world.py")), str(tmp / "j.json")]
                if children is None:
                    r = subprocess.run(command, stdout=None if os.getenv("TRACK_STUDIO_PROGRESS")=="1" else subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=None, env=areas_host.vision_env())
                    code, said = r.returncode, r.stderr if r.returncode else ""
                else:                   # adiantado: calado, para não misturar o andamento, e ao alcance de quem cancela
                    child = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, env=areas_host.vision_env())
                    children.append(child)
                    said = child.communicate()[1]
                    code = child.returncode
                if code:
                    raise RuntimeError(f"{label}: " + said.strip()[-400:])
                with np.load(tmp / "o.npz") as z:
                    out = {k: z[k] for k in z.files}
                log(f"{label}: {out.pop('times')}")
                if "names" in job:
                    out["thumbs"] = np.stack([_thumb(img, 320) for img in imgs])
                return out, imgs[0].shape[:2]
            if "" in todo:
                out, _ = run(kd, "Profundidade", depth=str(MODELS / "da3-small"))
                ready[""] = save_part(where[""], dict(depth_frames=np.array(kd), **out))
            new = [x for x in todo if x]
            if new:
                out, shape = run(kn, "Identificação", names=new, sam=str(MODELS / "sam31-mlx"))
                for i, x in enumerate(new):
                    k = out["obj"][:, 1] == i
                    ready[x] = save_part(where[x], dict(obj=out["obj"][k], obj_masks=out["obj_masks"][k],
                                        shape=np.array(shape), frames=np.array(kn), thumbs=out["thumbs"]))
    res = dict(names=[])
    for x in where:
        d = ready[x]
        if x:
            res["names"].append((x, d))
        else:
            res.update(d)
    return res

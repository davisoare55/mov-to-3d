"""Recuperação de trilhas por fluxo denso entre recortes observados."""
from dataclasses import dataclass
from time import monotonic

import cv2
import numpy as np

from areas_identity import dense_returns

SIDE = 112
INNER = np.ones((5, 5), np.uint8)
MAX_RIVALS = 3
MAX_SECONDS = 1.0
MIN_EXTENT_RATIO = .4
MAX_EXTENT_RATIO = 2.5


@dataclass
class View:
    gray: np.ndarray
    mask: np.ndarray
    to_crop: np.ndarray
    extent: int


def view(gray, mask):
    """Escala isométrica da caixa. Fora da máscara, o fundo não participa."""
    x, y, w, h = cv2.boundingRect(mask.view(np.uint8))
    if min(w, h) < 12:
        return None
    extent = max(w, h)
    rate = (SIDE - 24) / extent
    mat = np.c_[np.eye(2) * rate, (SIDE - 1) / 2 - rate * np.array([x + (w - 1) / 2, y + (h - 1) / 2])]
    small = cv2.warpAffine(mask.view(np.uint8), mat, (SIDE, SIDE), flags=cv2.INTER_NEAREST) > 0
    image = cv2.warpAffine(gray, mat, (SIDE, SIDE))
    inner = cv2.erode(small.astype(np.uint8), INNER) > 0
    ink = image[inner]
    if len(ink) < 96 or ink.std() < 8:
        return None
    # Exposição global pode mudar. A comparação abaixo ainda exige detalhes locais.
    image = np.clip(128 + (image.astype(np.float32) - ink.mean()) * 35 / ink.std(), 0, 255).astype(np.uint8)
    image[~small] = 128
    return View(image, small, mat, extent)


def mapped(flow):
    xy = np.indices(flow.shape[:2], dtype=np.float32)[::-1].transpose(1, 2, 0)
    return xy + flow


def confidence(a, b, flow):
    uv = mapped(flow)
    # Filtro fotométrico e de textura sobre regiões internas dos dois objetos.
    # O gradiente médio evita que o contorno uniforme seja interpretado como estampa.
    inner = lambda v: cv2.erode(v.mask.astype(np.uint8), INNER)
    warp = lambda v: cv2.remap(v, uv, None, cv2.INTER_LINEAR)
    diff = cv2.blur(cv2.absdiff(a.gray, warp(b.gray)).astype(np.float32), (5, 5))
    detail = cv2.blur(np.abs(cv2.Laplacian(a.gray, cv2.CV_32F)), (5, 5))
    good = (inner(a) > 0) & (warp(inner(b)) > 0) & (diff < 18) & (detail > 3)
    return np.dstack((flow, good.astype(np.float32)))


def aligned(a, b):
    """Pré-alinha rotação e escala visual. O fluxo mede e confirma depois."""
    side = SIDE // 2
    size = side, side
    ga, gb = (cv2.resize(v.gray, size, interpolation=cv2.INTER_AREA).astype(np.float32) for v in (a, b))
    ma, mb = (cv2.resize(v.mask.view(np.uint8), size, interpolation=cv2.INTER_NEAREST) for v in (a, b))
    rate = float(np.sqrt(mb.sum() / ma.sum()))
    if not .65 <= rate <= 1.55:
        return None

    def score(angle):
        mat = cv2.getRotationMatrix2D(((side - 1) / 2,) * 2, angle, rate)
        m = cv2.warpAffine(ma, mat, size, flags=cv2.INTER_NEAREST) & mb
        core = cv2.erode(m, np.ones((5, 5), np.uint8)) > 0
        if core.sum() < .45 * mb.sum():
            return -1.
        warped = cv2.warpAffine(ga, mat, size, borderValue=128)
        u, v = warped[core] - 128, gb[core] - 128
        return float(np.dot(u, v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1.))

    angles = np.arange(-180, 180, 12)
    values = np.array([score(angle) for angle in angles])
    center = angles[values.argmax()]
    close = range(center - 10, center + 11, 2)
    best, angle = max((score(angle), angle) for angle in close)
    separate = np.abs((angles - angle + 180) % 360 - 180) >= 24
    if best < .42 or best - values[separate].max() < .10:
        return None
    mat = cv2.getRotationMatrix2D(((SIDE - 1) / 2,) * 2, angle, rate)
    crop = mat @ np.vstack([a.to_crop, [0, 0, 1]])
    gray = cv2.warpAffine(a.gray, mat, (SIDE, SIDE), borderValue=128)
    mask = cv2.warpAffine(a.mask.view(np.uint8), mat, (SIDE, SIDE), flags=cv2.INTER_NEAREST) > 0
    return View(gray, mask, crop, a.extent)


def pair(a, b, first, last, cuts, deadline):
    if a is None or b is None or not MIN_EXTENT_RATIO <= b.extent / a.extent <= MAX_EXTENT_RATIO:
        return None
    a = aligned(a, b)
    if a is None:
        return None
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    fwd = confidence(a, b, flow.calc(a.gray, b.gray, None))
    if monotonic() >= deadline:
        raise TimeoutError
    rev = confidence(b, a, flow.calc(b.gray, a.gray, None))
    if monotonic() >= deadline:
        raise TimeoutError
    hits = dense_returns(first, last, [a.mask], [b.mask], fwd, rev, cuts)
    if not hits:
        return None
    y, x = np.nonzero(fwd[..., 2] > 0)
    # Fit a single similarity on measured points, holding out half the samples.
    src = np.c_[x, y].astype(np.float32)[::3]
    dst = mapped(fwd[..., :2])[y, x][::3]
    mat, _ = cv2.estimateAffinePartial2D(src[::2].copy(), dst[::2].copy(), ransacReprojThreshold=1.6)
    if mat is None or not .7 <= np.linalg.norm(mat[:, 0]) <= 1.45:
        return None
    residual = np.linalg.norm(src[1::2] @ mat[:, :2].T + mat[:, 2] - dst[1::2], axis=1)
    good = residual < 2
    if good.sum() < 24 or good.mean() < .7 or min(np.ptp(src[1::2][good], axis=0)) < 16:
        return None
    # Comparing the independently warped interior rejects locally plausible flows
    # with an incorrect global pose, including different prints on the same shape.
    image = cv2.warpAffine(a.gray, mat, (SIDE, SIDE))
    mask = cv2.warpAffine(a.mask.view(np.uint8), mat, (SIDE, SIDE), flags=cv2.INTER_NEAREST) > 0
    core = cv2.erode((mask & b.mask).astype(np.uint8), INNER) > 0
    if min(core.sum() / max((mask | b.mask).sum(), 1), 1.) < .52:
        return None
    ink = np.stack([image[core], b.gray[core]]).astype(float)
    ink -= ink.mean(1, keepdims=True)
    if (den := np.linalg.norm(ink, axis=1).prod()) <= 0:
        return None
    resemblance = float(np.dot(*ink) / den)
    if resemblance < .8:
        return None
    return mat, fwd, min(hits[0]["apoio"], resemblance), resemblance, a


def points(b, result, source):
    """Confirma em subpixel e retorna pontos efetivamente medidos no segundo quadro."""
    mat, flow, _, _, a = result
    src = (source @ a.to_crop[:, :2].T + a.to_crop[:, 2]).astype(np.float32)
    fit = (src @ mat[:, :2].T + mat[:, 2]).astype(np.float32)
    xy = np.clip(np.rint(src), 0, SIDE - 1).astype(int)
    initial = src + flow[xy[:, 1], xy[:, 0], :2]
    good = ((src >= 4) & (src < SIDE - 4)).all(1) & (flow[xy[:, 1], xy[:, 0], 2] > 0)
    good &= np.linalg.norm(initial - fit, axis=1) < 2.5
    ids = np.flatnonzero(good)
    if len(ids) < 8:
        return np.empty(0, int), np.empty((0, 2))
    image = cv2.warpAffine(a.gray, mat, (SIDE, SIDE))
    lk = dict(winSize=(13, 13), maxLevel=1, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    p = fit[ids, None].copy()
    q, ok, _ = cv2.calcOpticalFlowPyrLK(image, b.gray, p, initial[ids, None].copy(), **lk)
    if q is None:
        return np.empty(0, int), np.empty((0, 2))
    back, rev, _ = cv2.calcOpticalFlowPyrLK(b.gray, image, q, p.copy(), **lk)
    if back is None:
        return np.empty(0, int), np.empty((0, 2))
    q, p, back = q[:, 0], p[:, 0], back[:, 0]
    xy = np.rint(np.nan_to_num(q, nan=-1)).clip(0, SIDE - 1).astype(int)
    inner = cv2.erode(b.mask.astype(np.uint8), INNER)
    good = (ok.ravel() > 0) & (rev.ravel() > 0) & (np.linalg.norm(back - p, axis=1) < .65)
    good &= (np.linalg.norm(q - p, axis=1) < 2) & ((q >= 4) & (q < SIDE - 4)).all(1) & (inner[xy[:, 1], xy[:, 0]] > 0)
    for i in np.flatnonzero(good):
        u, v = [cv2.getRectSubPix(im, (9, 9), tuple(pt)) for im, pt in ((image, p[i]), (b.gray, q[i]))]
        good[i] = min(u.std(), v.std()) >= 6 and cv2.matchTemplate(u, v, cv2.TM_CCOEFF_NORMED)[0, 0] >= .82
    pick = q[good]
    out = (pick - b.to_crop[:, 2]) / b.to_crop[0, 0]
    return ids[good], out


def overlap(a, b):
    """Quantidade da menor máscara compartilhada."""
    return np.count_nonzero(a & b) / max(1, min(np.count_nonzero(a), np.count_nonzero(b)))


def same_mask(a, b):
    return np.count_nonzero(a & b) >= .72 * max(1, np.count_nonzero(a | b))


def challenge(gray, mask, rivals, reference_extent):
    """Silhuetas distintas para testar. Partes misturadas tornam a leitura ambígua."""
    distinct = []
    for rival in rivals:
        if same_mask(mask, rival):
            continue
        if overlap(mask, rival) > .2:
            return None
        if not any(same_mask(other, rival) for other in distinct):
            distinct.append(rival)
            if len(distinct) > MAX_RIVALS:
                return None
    views = []
    for rival in distinct:
        q = view(gray, rival)
        if q is not None:
            views.append(q)
            continue
        extent = max(cv2.boundingRect(rival.view(np.uint8))[2:])
        if MIN_EXTENT_RATIO <= extent / reference_extent <= MAX_EXTENT_RATIO:
            # Um rival do porte esperado ainda pode ser o alvo se a textura estiver ilegível.
            return None
    return views


def recover(grays, masks, obs, scale, a, f, cuts, rivals):
    """Aceita a ligação só com apoio denso, giro e escala coerentes e textura única.

    O limite de tempo é verificado entre chamadas OpenCV. Entradas ficam intocadas;
    quem chama só escreve a trilha se esta função devolver observações válidas.
    """
    if a >= f or any(a < cut <= f for cut in cuts):
        return None, "corte"
    deadline = monotonic() + MAX_SECONDS
    try:
        left, right = view(grays[a], masks[a]), view(grays[f], masks[f])
        if left is None or right is None:
            return None, "textura_insuficiente"
        before = challenge(grays[a], masks[a], rivals(a), right.extent)
        after = challenge(grays[f], masks[f], rivals(f), left.extent)
        if before is None or after is None:
            return None, "ambigua"
        report = pair(left, right, a, f, cuts, deadline)
        if report is None:
            return None, "sem_acordo"
        tests = [(other, right) for other in before] + [(left, other) for other in after]
        for v1, v2 in tests:
            alt = pair(v1, v2, a, f, cuts, deadline)
            if alt is not None and (alt[2] >= report[2] - .12 or alt[3] >= report[3] - .06):
                return None, "ambigua"
        who = np.flatnonzero(np.isfinite(obs[:, a]).all(1) & ~np.isfinite(obs[:, f, 0]))
        source = (obs[who, a] + .5) * scale - .5
        ids, measured = points(right, report, source)
        if monotonic() >= deadline:
            return None, "tempo_esgotado"
    except TimeoutError:
        return None, "tempo_esgotado"
    except cv2.error:
        return None, "fluxo_indisponivel"
    if len(ids) < 8 or min(np.ptp(source[ids], axis=0)) < .18 * left.extent:
        return None, "pontos_insuficientes"
    return (who[ids], (measured + .5) / scale - .5, report[2]), "aceita"


def follow(grays, masks, obs, scale, ids, first, end, rivals, *, step=1):
    """Mede a continuação adjacente, sem cruzar máscaras concorrentes."""
    h, w = grays[0].shape
    last = first
    least = max(6, len(ids) / 3)
    p = ((obs[ids, first] + .5) * scale - .5).astype(np.float32)
    lk = dict(winSize=(17, 17), maxLevel=3)
    for f in range(first + step, end, step):
        m = masks[f]
        if not m.any() or any(overlap(m, r) > .2 and not same_mask(m, r) for r in rivals(f)):
            break
        x, y, mw, mh = cv2.boundingRect(m.view(np.uint8))
        lo = np.maximum(np.minimum([x, y], p.min(0)).astype(int) - 32, 0)
        hi = np.minimum(np.maximum([x + mw, y + mh], p.max(0)).astype(int) + 32, [w, h])
        cut = np.s_[lo[1]:hi[1], lo[0]:hi[0]]
        a, b = grays[f - step][cut], grays[f][cut]
        local = (p - lo).astype(np.float32)
        try:
            q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, local[:, None], None, **lk)
            if q is None:
                break
            rev, confirmed, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **lk)
        except cv2.error:
            break
        if rev is None:
            break
        q = q[:, 0] + lo
        xy = np.rint(np.nan_to_num(q, nan=-1)).clip(0, [w - 1, h - 1]).astype(int) - lo
        xy = xy.clip(0, hi - lo - 1)
        inside = cv2.erode(m[cut].view(np.uint8), None)
        good = (ok.ravel() > 0) & (confirmed.ravel() > 0) & (np.linalg.norm(rev[:, 0] - local, axis=1) < .8)
        good &= ((q > lo) & (q < hi - 1)).all(1) & (inside[xy[:, 1], xy[:, 0]] > 0) & ~np.isfinite(obs[ids, f, 0])
        if good.sum() < least:
            break
        ids, p = ids[good], q[good].astype(np.float32)
        obs[ids, f] = (p + .5) / scale - .5
        last = f
    return last

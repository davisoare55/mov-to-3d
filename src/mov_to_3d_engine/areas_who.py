"""De quem é o corpo, quando duas pessoas se sobrepõem na imagem.

O leitor de esqueleto pode juntar a cabeça de uma pessoa com os braços de outra. O identificador já
separou as pessoas em alguns quadros. Se nesses quadros a cabeça e os braços caem em pessoas diferentes,
vale a dona dos braços: o recorte dela anda pelo fluxo da imagem até os outros quadros e o resto é
apagado antes da leitura 3D. Sem essa mistura nada muda.
"""
import cv2
import numpy as np

from areas_clip import seek

HEAD, ARMS = np.arange(11), np.arange(13, 23)
SIDE = 512                  # lado maior da imagem do fluxo
MORE = .35                  # folga da caixa para a parte que não aparece


def people(found):
    """{quadro: [(nota, recorte)]} das pessoas vistas pelo identificador."""
    out = {}
    for name, d in found or ():
        if name != "person":         # mão e cabeça soltas também vêm na lista
            continue
        h, w = map(int, d["shape"])
        for r, bits in zip(d["obj"], d["obj_masks"]):
            out.setdefault(int(d["frames"][int(r[0])]), []).append((float(r[2]), np.unpackbits(bits)[:h * w].reshape(h, w) > 0))
    return out


def owner(seen, body, score, size):
    """(quadro, recorte) da dona dos braços, ou None se o esqueleto é de uma pessoa só."""
    best, mixed = None, 0
    for f, rows in seen.items():
        if len(rows) < 2:
            continue
        h, w = rows[0][1].shape
        p = np.nan_to_num(body[f] * [w / size[0], h / size[1]], nan=-1)
        inside = (score[f] > .5) & (p >= 0).all(1) & (p < [w, h]).all(1)
        q = p.astype(int)
        on = np.array([[inside[j] and m[q[j, 1], q[j, 0]] for j in range(23)] for _, m in rows])
        head, arms = on[:, HEAD].sum(1), on[:, ARMS].sum(1)
        apart = (arms >= 3) & (head <= 1)
        if head.max() < 4 or not apart.any():
            continue
        mixed += 1
        for i in np.flatnonzero(apart):
            if best is None or rows[i][0] > best[0]:
                best = rows[i][0], f, rows[i][1]
    return best[1:] if best and mixed >= 2 else None


def close(m):
    k = max(3, round(max(m.shape) * .012)) | 1
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def same(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


def follow(gray, seen, f0, mask, alike=.5):
    """O recorte de f0 em todos os quadros. Onde o identificador viu a mesma pessoa, ele corrige o caminho."""
    n, (h, w) = len(gray), gray[0].shape
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    grid = np.stack(np.meshgrid(np.arange(w), np.arange(h)), -1).astype(np.float32)
    fit = lambda m: cv2.resize(close(m), (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)

    def walk(m, a, b):
        """De a até b, quadro a quadro."""
        out, way = {}, 1 if b > a else -1
        for f in range(a, b, way):
            m = cv2.remap(m, grid + flow.calc(gray[f + way], gray[f], None), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            out[f + way] = m
        return out
    keys, out = {f0: fit(mask)}, {}
    out[f0] = keys[f0]
    for way in (1, -1):
        last = f0
        for g in sorted((f for f in seen if (f - f0) * way > 0 and 0 <= f < n), key=lambda f: abs(f - f0)):
            go = walk(keys[last], last, g)
            rows = [fit(m) for _, m in seen[g]]
            i = max(range(len(rows)), key=lambda i: same(rows[i] > .5, go[g] > .5))
            if same(rows[i] > .5, go[g] > .5) < alike:
                continue
            keys[g] = rows[i]
            back = walk(rows[i], g, last)
            for f in go:
                k = abs(f - last) / abs(g - last)
                out[f] = (1 - k) * go[f] + k * back.get(f, rows[i])
            last = g
        out.update(walk(keys[last], last, n - 1 if way > 0 else 0))
    return np.stack([out[f] > .5 for f in range(n)]), sorted(keys)


def alone(video, data, found):
    """(recortes, caixas em pixels do vídeo, quadros em que ela aparece) quando há duas pessoas misturadas; senão None."""
    seen, size, n = people(found), data["size"], len(data["body"])
    got = owner(seen, data["body"], data["body_score"], size)
    if got is None:
        return None
    g = SIDE / max(size)
    small = tuple(round(v * g) for v in size)
    cap, gray = cv2.VideoCapture(str(video)), []
    seek(cap, data["first"], video)
    while len(gray) < n:
        ok, frame = cap.read()
        if not ok:
            return None
        gray.append(cv2.cvtColor(cv2.resize(frame, small, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
    mask, _ = follow(gray, seen, *got)
    mask = np.stack([cv2.dilate(close(m), np.ones((5, 5), np.uint8)) for m in mask])
    there = mask.mean((1, 2)) > .02
    if not there.any():
        return None
    box = np.zeros((n, 4))
    for f in np.flatnonzero(there):
        y, x = np.nonzero(cv2.morphologyEx(mask[f], cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)))
        if len(x):
            box[f] = x.min(), y.min(), x.max() + 1, y.max() + 1
        else:
            there[f] = False
    at = np.flatnonzero(there)
    if not len(at):
        return None
    for j in range(4):
        box[:, j] = np.interp(np.arange(n), at, box[at, j])
    # a pessoa continua para fora da imagem: a folga dá lugar à cabeça e ao tronco que não aparecem
    wide, tall = (box[:, 2:] - box[:, :2]).T
    left, right = box[:, 0] < 2, box[:, 2] > small[0] - 2
    box += np.column_stack((-MORE * wide * left, -MORE * tall, MORE * wide * right, 0 * tall))
    return mask, cv2.GaussianBlur(box, (1, 7), 1) * np.tile(np.array(size) / small, 2), there

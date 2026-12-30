"""Mão de quem está longe: a lupa que acompanha a cabeça.

Longe, o corpo deixa de ser lido e a mão tem poucos pixels, sacudidos pela câmera e pela corrida. A cabeça,
que continua seguida, vira o centro de um recorte ampliado e parado no corpo. Ali a mão é procurada
e seguida de novo, e só vale a que está presa a esta pessoa.
"""
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

import areas_host
import areas_dense as D
from areas_clip import seek

SIDE = 576          # lado do recorte, em pixels
HALF = 4.5          # meia largura do recorte, em cabeças
DOWN = 2.3          # centro do recorte abaixo da cabeça, em cabeças
REACH = 4.5         # até onde vai a mão, em cabeças
OVER = 24           # quadros já seguidos que entram junto, para ligar uma parte à outra
EVERY = 8           # quadros entre buscas
BIG = 2.            # maior área da mão, em relação às achadas pela busca
ALONE = 12          # quadros em que uma mão sem ligação com o trecho já seguido vale em volta de cada achado
TINT = 16.          # diferença de cor (Lab) para as vistas confirmadas acima da qual já é manga, cotovelo ou camisa


class Still:
    """Na lupa o corpo está parado: o caminho da câmera já foi descontado."""

    def __init__(self, n, cuts):
        self.shot = np.searchsorted(cuts, np.arange(n), side="right")

    def go(self, a, b, p):
        return None if self.shot[a] != self.shot[b] else (np.asarray(p, float), 1.)


class Lens:
    def __init__(self, head, way):
        """head (quadros, h, w): a cabeça seguida. Lugares nos pixels dos quadros lidos."""
        from areas_way import Same
        n = len(head)
        on = np.flatnonzero(head.any((1, 2)))
        c, s = np.full((n, 2), np.nan), np.full(n, np.nan)
        for f in on:
            c[f], s[f] = Same.spot(head[f])
        for f in range(n):              # lacuna curta: anda com a câmera entre um lado e outro
            if np.isfinite(s[f]):
                continue
            a, b = on[on < f][-1:], on[on > f][:1]
            if len(a) and len(b) and b[0] - a[0] <= 8:
                p, q = way.go(a[0], f, c[a[0]]), way.go(b[0], f, c[b[0]])
                if p and q:
                    k = (f - a[0]) / (b[0] - a[0])
                    c[f], s[f] = (1 - k) * p[0] + k * q[0], (1 - k) * s[a[0]] * p[1] + k * s[b[0]] * q[1]
        self.c, self.s = c, s.copy()
        for f in np.flatnonzero(np.isfinite(s)):        # o tamanho não treme com o recorte
            self.s[f] = np.nanmedian(s[max(f - 4, 0):f + 5])
        self.has = np.isfinite(s)

    def matrix(self, f):
        k = SIDE / (2 * HALF * self.s[f])
        x, y = self.c[f] + [0, DOWN * self.s[f]]
        return np.float32([[k, 0, SIDE / 2 - k * x], [0, k, SIDE / 2 - k * y]])

    def back(self, f, m, size):
        """Recorte da lupa de volta ao quadro: cada pixel conta quanto dele foi coberto."""
        M = cv2.invertAffineTransform(self.matrix(f))
        up = 4          # amostras por pixel, para não perder uma mão de 3 pixels
        x0, y0 = np.floor(M[:, 2]).astype(int) - 1
        w = int(np.ceil(SIDE * M[0, 0])) + 3
        A = np.float32([[M[0, 0] * up, 0, (M[0, 2] - x0) * up], [0, M[1, 1] * up, (M[1, 2] - y0) * up]])
        part = cv2.resize(cv2.warpAffine(m.astype(np.float32), A, (w * up, w * up), flags=cv2.INTER_AREA), (w, w), interpolation=cv2.INTER_AREA)
        out = np.zeros(size[::-1], np.float32)
        a, b = max(x0, 0), max(y0, 0)
        c, d = min(x0 + w, size[0]), min(y0 + w, size[1])
        if c > a and d > b:
            out[b:d, a:c] = part[b - y0:d - y0, a - x0:c - x0]
        best = out > .5
        return best if best.sum() >= 4 else out >= np.sort(out.ravel())[-4] if out.max() > .05 else best


def search(imgs, frames, log=print):
    """{quadro: [(mão, nota)]} das mãos ligadas à pessoa do centro da lupa."""
    from areas_sensor import MODELS
    python = areas_host.vision_python()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        np.save(tmp / "k.npy", np.stack([imgs[f] for f in frames]))
        (tmp / "j.json").write_text(json.dumps(dict(frames=str(tmp / "k.npy"), out=str(tmp / "o.npz"), names=["hand", "person"],
                                                    sam=str(MODELS / "sam31-mlx"), score=.3)))
        r = subprocess.run([str(python), str(Path(__file__).with_name("areas_world.py")), str(tmp / "j.json")], capture_output=True, text=True, timeout=None, env=areas_host.vision_env())
        if r.returncode:
            raise RuntimeError("Busca na lupa: " + r.stderr.strip()[-400:])
        with np.load(tmp / "o.npz") as z:
            obj, bits = z["obj"], z["obj_masks"]
            log(f"Lupa: {z['times']}")
    got = {f: ([], []) for f in frames}
    for row, b in zip(obj, bits):
        got[frames[int(row[0])]][int(row[1])].append((np.unpackbits(b)[:SIDE * SIDE].reshape(SIDE, SIDE) > 0, float(row[2])))
    return {f: own(*v) for f, v in got.items()}


def own(hands, people):
    """Só as mãos que tocam o corpo desta pessoa, e mais o dela que o de outra."""
    unit = SIDE / (2 * HALF)
    y, x = int(SIDE / 2 - DOWN * unit), SIDE // 2
    near = lambda m: m[max(y - 8, 0):y + 9, x - 8:x + 9].mean()
    mine = max((m for m, _ in people), key=near, default=None)
    if mine is None or near(mine) < .3:
        return []
    ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(.12 * unit) + 1,) * 2)
    out = []
    for m, s in hands:
        wide = cv2.dilate(m.astype(np.uint8), ring) > 0
        touch = lambda p: (wide & p).sum()
        if touch(mine) and touch(mine) >= max((touch(p) for p, _ in people if p is not mine), default=0):
            out.append((m, s))
    return out


def far_hands(images, n, size, head, way, hands, near, cuts, cache_path, load, log=print, tick=lambda: None):
    """Continua as mãos onde o corpo não é mais lido.

    images(f0, f1): quadros originais desse trecho. hands: {lado: (quadros, h, w)} já seguidas. load(): o modelo que segue.
    Devolve {lado: {quadro: recorte}} só dos quadros novos.
    """
    from areas_sensor import load_part, save_part
    lens = Lens(head, way)
    zone = lens.has & ~near
    if zone.sum() < 10:
        return {}
    z = load_part(cache_path) if cache_path.is_file() else None
    if z is None:
        wide = lens.has & (np.convolve(zone, np.ones(2 * OVER + 1))[OVER:OVER + len(zone)] > .5)
        imgs, at = {}, np.flatnonzero(wide)
        for f, img in images(at[0], at[-1] + 1):
            if wide[f]:
                k = img.shape[1] / size[0]
                M = lens.matrix(f)
                M[:, :2] /= k
                imgs[f] = cv2.warpAffine(img, M, (SIDE, SIDE), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        z = {}
        for a, b in runs(wide):         # cada trecho é um filme à parte
            ok = follow([imgs[f] for f in range(a, b)], a, lens, hands, zone, cuts, load, log, tick)
            for lado, masks in ok.items():
                z.setdefault(lado + "_f", []).extend(masks)
                z.setdefault(lado + "_m", []).extend(np.packbits(m) for m in masks.values())
        z = {k: np.array(v) for k, v in z.items()} or dict(vazio=np.array(1))
        save_part(cache_path, z)
    out = {}
    for lado in hands:
        if lado + "_f" in z:
            out[lado] = {}
            for f, b in zip(z[lado + "_f"], z[lado + "_m"]):
                m = lens.back(int(f), np.unpackbits(b)[:SIDE * SIDE].reshape(SIDE, SIDE) > 0, size)
                if m.any():
                    out[lado][int(f)] = m
    return out


def runs(on):
    e = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    return list(zip(e[::2], e[1::2]))


def tint(img, m):
    """Cor do meio do recorte."""
    q = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    q = q if q.sum() > 20 else m
    return np.median(cv2.cvtColor(img[q][None].astype(np.float32) / 255, cv2.COLOR_BGR2LAB)[0], 0)


def even(masks):
    """Tira o recorte que incha de repente: pegou algo vizinho da mesma cor."""
    area = {f: m.sum() for f, m in masks.items()}
    for f in list(masks):
        near = [a for g, a in area.items() if 0 < abs(g - f) <= 10]
        if len(near) >= 4 and area[f] > 2.2 * np.median(near):
            masks.pop(f)
    return masks


def compact(m):
    """Uma peça só, sem braço comprido nem duas coisas grudadas."""
    edges = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    big = max(edges, key=len)
    area = m.sum()
    whole = np.zeros(m.shape, np.uint8)
    cv2.drawContours(whole, [big], -1, 1, -1)
    if (whole & m).sum() < .7 * area:
        return False
    _, (w, h), _ = cv2.minAreaRect(big)
    hull = cv2.fillConvexPoly(np.zeros(m.shape, np.uint8), cv2.convexHull(big), 1).sum()
    return max(w, h) + 1 < 2.4 * (min(w, h) + 1) and area > .78 * hull


def fill(imgs, masks, inside, most=6, least=.6):
    """Falha curta com a mão à vista: a mesma imagem da mão, procurada dos dois lados. Só vale onde a ida e a volta concordam."""
    keys = sorted(masks)
    for a, b in zip(keys, keys[1:]):
        if not 1 < b - a <= most + 1:
            continue
        ways = []
        for start, stop, step in ((a, b, 1), (b, a, -1)):
            m, way = masks[start], {}
            for f in range(start + step, stop, step):
                y, x = np.nonzero(m)
                r = int(max(.8 * np.sqrt(len(x)), 8))
                cy, cx, R = int(y.mean()), int(x.mean()), int(2.2 * r)
                if min(cy, cx) < R + r or max(cy, cx) > SIDE - R - r - 1:
                    break
                T = imgs[f - step][cy - r:cy + r + 1, cx - r:cx + r + 1]
                Q = cv2.matchTemplate(imgs[f][cy - R - r:cy + R + r + 1, cx - R - r:cx + R + r + 1], T, cv2.TM_CCOEFF_NORMED)
                _, v, _, (dx, dy) = cv2.minMaxLoc(Q)
                m = cv2.warpAffine(m.astype(np.uint8), np.float32([[1, 0, dx - R], [0, 1, dy - R]]), (SIDE, SIDE)) > 0
                if v < least or not m.any():
                    break
                way[f] = m
            ways.append(way)
        there, back = ways
        for f in set(there) & set(back):
            if D.iou(there[f], back[f]) > .3:
                m = min(there[f], back[f], key=lambda m: m.sum())
                if inside(f, m):
                    masks[f] = m
    return masks


def follow(imgs, first, lens, hands, zone, cuts, load, log, tick):
    from areas_target import pursue, tidy
    n = len(imgs)
    here = np.flatnonzero(zone[first:first + n])
    edge = lambda i: np.abs(here - i).min()
    before = [i for i in range(n) if edge(i) in (4, 12)]        # já seguidos: a busca diz onde a mão acaba e de que cor é
    found = search(imgs, sorted({int(f) for f in (*here[EVERY // 2::EVERY], *before)}), log)
    still = Still(n, np.asarray(cuts, int) - first)
    boundaries = np.flatnonzero(np.diff(still.shot)) + 1
    unit = SIDE / (2 * HALF)
    face = np.array([SIDE / 2, SIDE / 2 - DOWN * unit])
    sizes = [m.sum() for v in found.values() for m, _ in v]
    if not sizes:
        return {}
    top = BIG * np.median(sizes)
    sure = [(i, m, s, tint(imgs[i], m)) for i, v in found.items() for m, s in v if s > .4]

    known = {}          # o que já era seguido, visto na lupa
    for lado, m in hands.items():
        known[lado] = {}
        for i in range(n):
            f = first + i
            if not zone[f] and m[f].any():
                w = cv2.warpAffine(m[f].astype(np.float32), lens.matrix(f), (SIDE, SIDE), flags=cv2.INTER_LINEAR) > .5
                if w.sum() >= 12:
                    known[lado][i] = w
    got, looks = {}, {}
    model = load()
    for lado in sorted(hands, key=lambda x: min(map(edge, known[x]), default=n)):      # primeiro a que se liga ao trecho já seguido
        others = [got[o] for o in got]
        linked = link = [r for r in sure if r[0] in known[lado] and (r[1] & known[lado][r[0]]).sum() > .5 * r[1].sum()]
        if not link:    # sem ligação: a mão desta pessoa que não é a outra, onde as duas aparecem
            link = [r for r in sure if others and r[0] in others[0] and D.iou(r[1], others[0][r[0]]) < .1
                    and np.hypot(*(np.argwhere(r[1]).mean(0) - np.argwhere(others[0][r[0]]).mean(0))) > .8 * unit]
        if not link:
            continue
        i, seed, _, color = max(link, key=lambda r: r[2])
        far = lambda c, o: min(np.linalg.norm(c - q) for q in o)
        looks[lado] = [color]
        for r in sorted(sure, key=lambda r: abs(r[0] - i)):         # vistas confirmadas desta mão, sem as da outra
            if not any(r[0] in o and D.iou(r[1], o[r[0]]) > .3 for o in others) and far(r[3], looks[lado]) < TINT:
                looks[lado].append(r[3])

        def inside(f, m):
            y, x = np.nonzero(m)
            if len(x) > top or not .6 * unit < np.hypot(x.mean() - face[0], y.mean() - face[1]) < REACH * unit:      # nem a pele do rosto
                return False
            if any(f in o and (o[f] & m).any() for o in others):
                return False
            d = far(tint(imgs[f], m), looks[lado])
            return compact(m) and d < TINT and all(d < far(tint(imgs[f], m), looks[o]) for o in got)

        model.max_cond_frames_in_attn = D.RECALL
        masks = {}
        for _ in range(3):          # outra partida para cada aparição que a primeira não alcançou
            more, _, _ = pursue(model, imgs, found, (i, seed), [*others, masks], boundaries, tick, way=still, inside=inside)
            masks = {**more, **masks}
            rest = [r for r in link if r[0] not in masks and inside(r[0], r[1])]
            if not rest:
                break
            i, seed = max(rest, key=lambda r: r[2])[:2]
        if not linked:
            seen = np.array([r[0] for r in sure if r[0] in masks and D.iou(r[1], masks[r[0]]) > .3])
            masks = {f: m for f, m in masks.items() if len(seen) and np.abs(seen - f).min() <= ALONE}
        got[lado] = {}
        for shot in {still.shot[f] for f in masks}:
            part = {f: m for f, m in masks.items() if still.shot[f] == shot}
            got[lado].update(fill(imgs, tidy(even(part), n), inside))
    return {lado: {first + i: m for i, m in v.items() if zone[first + i]} for lado, v in got.items()}


def extend(video, first, rows, guides, way, size, cuts, cache, log=print):
    """Põe nos alvos de mão os quadros em que só a lupa a alcança."""
    from areas_sensor import MODELS, digest, save_part
    from areas_target import HEADS
    head = next((r for r in rows if r["nome"] in HEADS), None)
    hands = {r["lado"]: r for r in rows if r.get("lado")}
    near = {g.lado: g.near for g in guides}
    if head is None or not hands or way is None:
        return
    n = len(head["m"])

    def images(a, b):
        cap = cv2.VideoCapture(str(video))
        seek(cap, first + a, video)
        for f in range(a, b):
            ok, img = cap.read()
            if not ok:
                break
            yield f, img
        cap.release()

    code = "".join(Path(__file__).with_name(x).read_text() for x in ("areas_near.py", "areas_way.py", "areas_dense.py")) + Path(__file__).with_name("areas_target.py").read_text().split("\n# --- pose")[0]
    close = np.all([near[x] for x in near], 0)
    path = Path(cache) / f"lupa-{digest(code, head['recorte']['arquivo'], *(r['recorte']['arquivo'] + r['recorte']['parte'] for r in hands.values()), close, n)}.npz"
    more = far_hands(images, n, size, head["m"], way, {k: r["m"] for k, r in hands.items()}, close, cuts, path, lambda: D.predictor(MODELS), log)
    for lado, masks in more.items():
        r = hands[lado]
        new = [f for f in masks if not r["m"][f].any()]
        if not new:
            continue
        r["m"] = r["m"].copy()
        for f in new:
            r["m"][f] = masks[f]
        r["tem"] = r["m"].any((1, 2))
        r["lupa"] = np.isin(np.arange(n), new)
        name = f"{path.stem}-{lado}.npz"
        save_part(path.with_name(name), dict(m0=np.packbits(r["m"].reshape(n, -1), 1)))
        r["recorte"] = dict(r["recorte"], arquivo=name, parte="m0")
        log(f"Mão {lado}: mais {len(new)} quadros pela lupa")

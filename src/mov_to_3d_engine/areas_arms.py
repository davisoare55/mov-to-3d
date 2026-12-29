"""O braço diz onde está a mão: de quem ela é, qual das duas e onde acaba o antebraço.

O corpo da pessoa principal é lido em todos os quadros. O punho e a direção do antebraço separam a mão
da pele que continua por ela (braço, pescoço) e das mãos de outras pessoas.
"""
import cv2
import numpy as np

SIDES = (("esquerda", 11, 13, 15, (17, 19)), ("direita", 12, 14, 16, (18, 20)))     # ombro, cotovelo, punho, dedos
HAND = .19              # comprimento da mão, em metros
LOST = 20               # quadros sem ler o corpo em que a mão ainda é desta pessoa
SURE, SOME = .5, .3     # para procurar a mão ali; para recusar o que está longe


class Arm:
    """Guia de uma das mãos, em pixels dos quadros lidos."""

    def __init__(self, lado, body, world, score, scale, size):
        _, sh, el, wr, tips = next(s for s in SIDES if s[0] == lado)
        self.lado, self.n = lado, len(body)
        with np.errstate(all="ignore"):
            P, W = body * scale, world[..., :2]
            ok = np.where(score > SURE, 1., np.nan)[..., None]
            def spread(a):
                valid = np.isfinite(a * ok).all(-1)
                enough = valid.sum(1)>=2
                out = np.full(len(a),np.nan)
                if enough.any():
                    out[enough] = np.sqrt(np.nanvar(a[enough] * ok[enough],1).sum(-1))
                return out
            self.length = HAND * spread(P) / spread(W)
            self.wrist, self.elbow = P[:, wr], P[:, el]
            way = P[:, list(tips)].mean(1) - self.wrist
            far = np.linalg.norm(way, axis=1)
            arm = self.wrist - self.elbow
            self.reach = np.linalg.norm(arm, axis=1)
            self.arm = arm / np.maximum(self.reach, 1e-6)[:, None]
            way = np.where((far > .2 * self.length)[:, None], way / np.maximum(far, 1e-6)[:, None], self.arm)
            self.center = self.wrist + .45 * self.length[:, None] * way
            w, h = size
            inside = ((self.center > 0) & (self.center < [w, h])).all(1)
            self.known = (score[:, wr] > SOME) & (score[:, el] > SOME) & np.isfinite(self.length) & (self.length > 6)
            self.sure = self.known & (score[:, wr] > SURE) & inside     # inside: a mão esperada está no quadro
        # Sem ver o corpo por muito tempo não há como dizer de quem é a mão que aparece.
        self.near = np.convolve(np.isfinite(P[:, 0, 0]), np.ones(2 * LOST + 1))[LOST:LOST + len(P)] > .5
        self.other, self.block = None, []
        grid = np.mgrid[:h, :w].astype(np.float32)
        self.x, self.y = grid[1], grid[0]

    def off(self, f, m):
        """Distância do recorte à mão esperada, em comprimentos de mão."""
        if not self.sure[f] or not m.any():
            return np.inf
        d = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3)
        x, y = np.clip(self.center[f].astype(int), 0, np.array(m.shape[::-1]) - 1)
        return float(d[y, x] / self.length[f])

    def clip(self, f, m):
        """Só a parte do recorte que pode ser a mão. None quando não sobra mão."""
        if any((m & b[f]).sum() > .5 * m.sum() for b in self.block):        # pele do rosto não é mão
            return None
        if not self.known[f]:
            o = self.other          # sem ver este braço, a mão ainda não pode ser um pedaço do outro
            if o is None or not o.known[f]:
                return m
            return None if _limb(o, f, m, .4).sum() > .5 * m.sum() else m
        L, c, w, a = self.length[f], self.center[f], self.wrist[f], self.arm[f]
        k = (self.x - c[0])**2 + (self.y - c[1])**2 < (1.05 * L)**2
        if self.reach[f] > .6 * L:
            k &= (self.x - w[0]) * a[0] + (self.y - w[1]) * a[1] > -.12 * L
        k &= m
        count, lab, stats, _ = cv2.connectedComponentsWithStats(k.astype(np.uint8))
        if count < 2:
            return None
        big = stats[1:, 4]
        keep = np.isin(lab, 1 + np.flatnonzero(big > .2 * big.max()))
        return keep if keep.sum() >= max(12, .04 * L * L) else None


def _limb(self, f, m, wide):
    """Parte do recorte que fica sobre o antebraço e a mão deste guia."""
    u = np.clip((self.x - self.elbow[f, 0]) * self.arm[f, 0] + (self.y - self.elbow[f, 1]) * self.arm[f, 1], 0, self.reach[f] + .8 * self.length[f])
    return m & (np.hypot(self.x - self.elbow[f, 0] - u * self.arm[f, 0], self.y - self.elbow[f, 1] - u * self.arm[f, 1]) < wide * self.length[f])


def arms(body, world, score, scale, size):
    """Guias das duas mãos da pessoa principal; vazio quando o corpo não foi lido em trecho suficiente."""
    if body is None or not np.isfinite(body).any():
        return []
    out = [Arm(s[0], np.asarray(body, float), np.asarray(world, float), np.asarray(score, float), scale, size) for s in SIDES]
    out[0].other, out[1].other = out[1], out[0]
    return [a for a in out if a.sure.sum() >= max(10, .1 * a.n)]


def share(found, arm, others=()):
    """Achados do nome que são desta mão, já sem o antebraço."""
    out = {}
    for f, rows in found.items():
        if not arm.sure[f]:
            continue
        for m, s in rows:
            d = arm.off(f, m)
            if d < .5 and all(d <= o.off(f, m) + .15 for o in others):
                c = arm.clip(f, m)
                if c is not None:
                    out.setdefault(f, []).append((c, s))
    return out

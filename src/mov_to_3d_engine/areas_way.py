"""O caminho da imagem: para onde o cenário levou um lugar, e quanto o ampliou, de um quadro a outro.

Quem é seguido não teleporta nem troca de tamanho. Descontado o que a câmera fez, a pessoa que some
de vista reaparece perto de onde estava e do mesmo tamanho; outra pessoa da plateia, não.
"""
import cv2
import numpy as np

FUNDO = 0


class Way:
    def __init__(self, tracks, cls, size, cuts=(), scale=1., frames=None):
        """tracks (P, quadros, 2) em pixels do vídeo; as respostas saem na escala dada. frames(f): imagem, para os trancos."""
        n = tracks.shape[1]
        self.scale, self.shot = scale, np.searchsorted(cuts, np.arange(n), side="right")
        bg = tracks[cls == FUNDO] if (cls == FUNDO).any() else tracks
        self.at = np.tile(np.eye(3), (n, 1, 1))        # do primeiro quadro da tomada até cada quadro
        cv2.setRNGSeed(0)
        last = np.eye(3)
        for i in range(1, n):
            if self.shot[i] != self.shot[i - 1]:
                last = np.eye(3)
                continue
            k = np.isfinite(bg[:, i - 1, 0]) & np.isfinite(bg[:, i, 0])
            A, ok = cv2.estimateAffinePartial2D(bg[k, i - 1], bg[k, i], ransacReprojThreshold=2.) if k.sum() >= 8 else (None, None)
            good = A is not None and ok.sum() >= max(8, .35 * len(ok))
            if not good and frames is not None:
                A = self.leap(frames, i, scale)
                good = A is not None
            if good and .8 < np.hypot(A[0, 0], A[1, 0]) < 1.25:
                last = np.r_[A, [[0, 0, 1]]]
            else:               # sem leitura, a câmera segue o embalo e vai parando
                last = np.eye(3) + .7 * (last - np.eye(3))
            self.at[i] = last @ self.at[i - 1]

    @staticmethod
    def leap(frames, i, scale):
        from areas_link import features, pair
        p, q = features(frames(i - 1)), features(frames(i))
        m = pair(p, q)
        if len(m) < 20:
            return None
        A, ok = cv2.estimateAffinePartial2D(p[0][m[:, 0]], q[0][m[:, 1]], ransacReprojThreshold=3.)
        if A is None or ok.sum() < 15:
            return None
        A[:, 2] /= scale
        return A

    def go(self, a, b, p):
        """Lugar p do quadro a, visto no quadro b, e a ampliação. None entre tomadas diferentes."""
        if self.shot[a] != self.shot[b]:
            return None
        M = self.at[b] @ np.linalg.inv(self.at[a])
        return (M[:2, :2] @ (np.asarray(p) / self.scale) + M[:2, 2]) * self.scale, float(np.hypot(M[0, 0], M[1, 0]))


class Same:
    """Lembra por onde o alvo andou e diz se um recorte ainda pode ser ele."""

    def __init__(self, way, steady=False, speed=1.2, grow=2.2, small=.3):
        """steady: vai no embalo de um corpo inteiro (cabeça, pessoa). Mão e objeto na mão arrancam sem aviso."""
        self.way, self.steady, self.speed, self.grow, self.small = way, steady, speed, grow, small
        self.seen = {}

    @staticmethod
    def spot(m):
        # Momentos binários na caixa exata, sem duas listas de coordenadas.
        if m.dtype not in (np.bool_, np.uint8):
            m = (m != 0)
        mask = m.view(np.uint8)
        x, y, w, h = cv2.boundingRect(mask)
        if not w:
            return np.full(2, np.nan), 0.
        moments = cv2.moments(mask[y:y+h, x:x+w], binaryImage=True)
        n = moments["m00"]
        return np.array([(moments["m10"] + n*x)/n, (moments["m01"] + n*y)/n]), float(np.sqrt(n))

    def add(self, f, m):
        self.seen[f] = self.spot(m)

    def fits(self, f, m):
        if self.way is None or not self.seen or not m.any():
            return True
        c, s = self.spot(m)
        q = self.guess(f)
        if q is None:
            return True
        at, size, reach = q
        far = np.linalg.norm(c - at) / size
        return self.small < s / size < self.grow and far < reach

    def guess(self, f):
        """Onde ele deve estar em f, de que tamanho, e a folga (em tamanhos). None quando não dá para dizer."""
        near = sorted(self.seen, key=lambda g: abs(g - f))[:30]
        sizes = []
        for g in near:
            q = self.way.go(g, f, self.seen[g][0])
            if q is not None:
                sizes.append(self.seen[g][1] * q[1])
        if not sizes:
            return None
        size = max(float(np.percentile(sizes, 75)), 3.)
        g = near[0]
        q = self.way.go(g, f, self.seen[g][0])
        if q is None:
            return None
        gap, at = abs(f - g), q[0]
        reach = 1.5 + self.speed * gap
        if self.steady:
            old = [(h, self.way.go(h, f, self.seen[h][0])) for h in near if 4 <= abs(h - g) <= 12 and (h < g) == (g < f)]
            old = [(h, p[0]) for h, p in old if p is not None]
            if old:         # continua andando como vinha
                h, p = old[-1]
                at = at + (at - p) / abs(g - h) * min(gap, 15)
                reach = min(reach, 1.5 + .2 * gap + .011 * gap**2)
        return at, size, reach


class Trace:
    """Segue pela aparência quem ficou pequeno demais para o recorte: a cabeça junto com os ombros.

    Compara com as últimas vezes em que foi visto com certeza, só onde ele poderia estar.
    """
    NEAR = .2       # quanto a nota cai por se afastar do lugar previsto
    SIDE, WIDE, UP, DOWN = 8., 1.5, 1., 2.8     # pixels da cabeça na comparação; quanto se olha em volta dela, em cabeças

    def __init__(self, way, frames):
        self.way, self.frames, self.kept = way, frames, []

    def _look(self, f, c, k, reach=0.):
        w, h = round((2 * self.WIDE + 2 * reach) * self.SIDE), round((self.UP + self.DOWN + 2 * reach) * self.SIDE)
        M = np.float32([[k, 0, (self.WIDE + reach) * self.SIDE - k * c[0]], [0, k, (self.UP + reach) * self.SIDE - k * c[1]]])
        return cv2.warpAffine(self.frames[f], M, (w, h), flags=cv2.INTER_LINEAR if k > .7 else cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)

    def keep(self, f, m):
        """Guarda como ele é visto agora: a vista mais nova e outras 4, a pelo menos 8 quadros uma da outra."""
        c, s = Same.spot(m)
        s = max(s, 3.)
        if len(self.kept) > 1 and abs(self.kept[-2][0] - f) < 8:
            self.kept.pop()
        self.kept = [*self.kept[-4:], (f, c, s, self._look(f, c, self.SIDE / s))]

    def find(self, f, at, size, reach):
        """(centro, nota) em f perto de `at`, ou None se não há ali quem se pareça ou se há dois iguais."""
        k, S = self.SIDE / max(size, 3.), self.SIDE
        im = self._look(f, at, k, reach).astype(np.float32)
        best = None
        for _, _, _, T in self.kept:
            Q = cv2.matchTemplate(im, T.astype(np.float32), cv2.TM_CCOEFF_NORMED, mask=self._shape(*T.shape[:2]))
            Q = np.nan_to_num(Q, nan=-1., posinf=-1., neginf=-1.)
            y, x = np.mgrid[:Q.shape[0], :Q.shape[1]]
            # entre dois parecidos, vale o mais perto de onde ele deveria estar
            R = (Q - self.NEAR * ((y - reach * S)**2 + (x - reach * S)**2) / S**2 / max(reach, 1.)).astype(np.float32)
            _, v, _, p = cv2.minMaxLoc(R)
            if best is None or v > best[0]:
                far = np.hypot(y - p[1], x - p[0]) > S
                best = v, p, R[far].max() if far.any() else -1., Q[p[1], p[0]], Q
        if best is None or best[3] < .6 or best[2] > best[0] - .08:
            return None
        peak = self._peak(best[4], best[1])
        return np.asarray(at) + (peak - reach * S) / k, float(best[3])

    @staticmethod
    def _peak(q, point):
        """Refina só o pico já aceito, com máximo local estável a até meio pixel."""
        x, y = point
        base = np.asarray(point, float)
        if not (0 < x < q.shape[1]-1 and 0 < y < q.shape[0]-1):
            return base
        a = q[y-1:y+2, x-1:x+2].astype(float)
        v = a[1, 1]
        if not np.isfinite(a).all() or a.min() <= -1 or v < a.max():
            return base
        xx, yy = 2*v-a[1, 0]-a[1, 2], 2*v-a[0, 1]-a[2, 1]
        xy = (a[0, 2]+a[2, 0]-a[0, 0]-a[2, 2]) / 4
        det = xx*yy - xy*xy
        if min(xx, yy) < 1e-5 or det < 1e-4*(xx+yy)**2:
            return base
        gx, gy = (a[1, 2]-a[1, 0])/2, (a[2, 1]-a[0, 1])/2
        delta = np.array([yy*gx-xy*gy, xx*gy-xy*gx]) / det
        return base + delta if np.max(np.abs(delta)) <= .5 else base

    def _shape(self, h, w):
        """Peso da comparação: a cabeça e os ombros, sem o fundo em volta, que muda quando a pessoa anda."""
        y, x = np.mgrid[:h, :w]
        u, v = (x - w / 2 + .5) / self.SIDE, (y - self.UP * self.SIDE + .5) / self.SIDE
        m = 1 / (1 + np.exp((abs(u) - np.where(v < .6, .75, 1.25)) * 8)) / (1 + np.exp((-v - .8) * 8))
        return np.repeat(m.astype(np.float32)[..., None], 3, 2)


def one_person(body, world, score, way):
    """Só as leituras de corpo que são da mesma pessoa. O leitor pega outra quando a principal some ou fica longe."""
    P, W, S = (np.array(x, float) for x in (body, world, score))
    n = len(P)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ok = np.where(S > .3, 1., np.nan)[..., None]
            spread = lambda a: np.sqrt(np.nanvar(a * ok, 1).sum(-1))
            size = spread(P) / spread(W[..., :2])           # pixels por metro
            mid = np.nanmean(P[:, [11, 12, 23, 24]], 1)
    good = np.flatnonzero(np.isfinite(size) & np.isfinite(mid[:, 0]) & (size > 0))

    def linked(a, b):
        q = way.go(a, b, mid[a])
        if q is None:
            return False
        r = size[b] / (size[a] * q[1])
        gap = b - a
        return .55 < r < 1.8 and np.linalg.norm(mid[b] - q[0]) < size[b] * min(.5 + .3 * gap, 6.)
    chains = []
    for f in good:              # cada leitura entra na corrente mais recente que a aceita
        for c in sorted(chains, key=lambda c: -c[-1]):
            if linked(c[-1], f):
                c.append(f)
                break
        else:
            chains.append([f])
    keep = np.zeros(n, bool)
    for s in np.unique(way.shot):
        mine = [c for c in chains if way.shot[c[0]] == s]
        if mine:
            # a pessoa principal é a que mais tempo aparece grande
            keep[max(mine, key=lambda c: size[c].sum())] = True
    out = ~keep & np.isfinite(P[:, 0, 0])
    P[out], W[out], S[out] = np.nan, np.nan, 0
    return P, W, S, out

"""Cena 4D de uma tomada inteira: cenário fixo e tudo o que se move, em gaussians aprendidos.

1. profundidade a cada 5 quadros (Depth Anything 3), na escala da câmera já resolvida;
2. pessoa e objetos seguidos em todos os quadros (areas_dense), a partir de poucas buscas por nome;
3. distância da pessoa fundida com a mudança de tamanho na imagem, para não pular entre as chaves;
4. gaussians de vida curta nascem onde há movimento, com a velocidade medida pelo fluxo;
5. areas_learn ajusta tudo aos quadros reais.
"""
import json
from pathlib import Path
import subprocess
import tempfile
import time

import cv2
import numpy as np

import areas_host
import areas_gaussians as G
import areas_mesh
import areas_layers as layers
from areas_clip import seek

EVERY = 5            # quadros entre mapas de profundidade
PIXELS = 4.          # movimento, em pixels de trabalho, entre dois instantes de nascimento
ROUNDS = 10          # voltas de aprendizado por quadro
FRESH = 150          # gaussians novos por quadro do trecho em cada uma das três revisões
LIGHT, SPARE = 6, .5  # modo leve: voltas por quadro e parte dos gaussians que fica, os que mais mudam a imagem
LONGEST = 12.        # duração máxima, em quadros, de um gaussian de vida curta


def read(video, first, n):
    """Quadros na largura de trabalho, limitada também pelo volume de pixels do trecho."""
    cap = cv2.VideoCapture(str(video))
    seek(cap, first, video)
    frames = []
    try:
        while len(frames) < n:
            ok, f = cap.read()
            if not ok:
                raise ValueError("O vídeo tem menos quadros que o resultado")
            h, w = f.shape[:2]
            frames.append(cv2.resize(f, layers.work_size(w,h,G.WIDTH), interpolation=cv2.INTER_AREA))
    finally:
        cap.release()
    return frames


def look(frames, cache, names=("person",), log=print):
    """Profundidade a cada EVERY quadros e máscaras por nome em alguns deles."""
    from areas_sensor import MODELS, digest, load_part, save_part
    here, n = Path(__file__).resolve(), len(frames)
    keys = np.unique(np.linspace(0, n - 1, max(2, (n - 1) // EVERY + 1)).round().astype(int))
    ask = np.unique(np.linspace(0, len(keys) - 1, min(len(keys), max(3, n // 60 + 1))).round().astype(int))
    images = np.stack([frames[i] for i in keys])
    path = Path(cache) / f"film-{digest(images, keys.tolist(), ask.tolist(), list(names))}.npz"
    z = load_part(path) if path.is_file() else None
    if z is None:
        python = str(areas_host.vision_python())
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            np.save(tmp / "k.npy", images)
            (tmp / "j.json").write_text(json.dumps(dict(frames=str(tmp / "k.npy"), out=str(tmp / "o.npz"), names=list(names), look=ask.tolist(),
                                                        depth=str(MODELS / "da3-small"), sam=str(MODELS / "sam31-mlx"), score=.4)))
            r = subprocess.run([python, str(here.with_name("areas_world.py")), str(tmp / "j.json")], capture_output=True, text=True, timeout=None, env=areas_host.vision_env())
            if r.returncode:
                raise RuntimeError(r.stderr.strip()[-400:])
            with np.load(tmp / "o.npz") as o:
                z = {k: o[k] for k in o.files}
        log(f"Profundidade e máscaras: {z.pop('times')}")
        Path(cache).mkdir(parents=True, exist_ok=True)
        save_part(path, z)
    h, w = images.shape[1:3]
    depth = np.stack([cv2.resize(d.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) for d in z["depth"]])
    found = {}
    for i in ask:
        rows = np.flatnonzero(z["obj"][:, 0] == i)
        masks = [np.unpackbits(z["obj_masks"][j], count=h * w).reshape(h, w) > 0 for j in rows]
        top = max((m.sum() for m in masks), default=0)
        masks = [m for m in masks if m.sum() >= max(12, .3 * top)]      # plateia ao fundo não conta
        if masks:
            found[int(keys[i])] = np.any(masks, axis=0)
    return keys, depth, found


def halfway(a, b, part):
    """Contorno entre dois recortes, pela distância à borda. Onde só um existe, vale o mais próximo."""
    if not a.any() or not b.any():
        return a if part < .5 else b
    side = lambda m: cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    return (side(a) * (1 - part) + side(b) * part > 0).astype(np.uint8)


def moving(frames, found, cache, more=None, tick=lambda: None, step=1):
    """Máscara do que se move em todos os quadros. `more`: máscaras que o rastreio já guardou.
    `step`: segue um quadro a cada tantos; o contorno do meio fica entre os dois vizinhos."""
    h, w = frames[0].shape[:2]
    out = np.zeros((len(frames), h, w), np.uint8)
    if found:
        import areas_dense as D
        from areas_sensor import MODELS, digest, load_part, save_part
        path = Path(cache) / f"pessoa-{digest(Path(D.__file__).read_text(), np.stack(frames[::7]), {k: int(v.sum()) for k, v in found.items()}, *([step] if step > 1 else []))}.npz"
        z = load_part(path) if path.is_file() else None
        if z is None:
            k = max(1, round(D.SIDE / max(h, w)))
            grow = lambda a, how: cv2.resize(a, (w * k, h * k), interpolation=how)
            use = sorted({*range(0, len(frames), step), len(frames) - 1, *found})
            big = [grow(frames[t], cv2.INTER_LINEAR) for t in use]
            masks, _ = D.follow(D.predictor(MODELS), big, {use.index(t): grow(m.astype(np.uint8), cv2.INTER_NEAREST) > 0 for t, m in found.items()}, 0, len(use), tick)
            for i, m in masks.items():
                out[use[i]] = cv2.resize(m.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_AREA) > 40
            for a, b in zip(use, use[1:]):
                for t in range(a + 1, b):
                    out[t] = halfway(out[a], out[b], (t - a) / (b - a))
            save_part(path, dict(m=np.packbits(out.reshape(len(out), -1), 1)))
        else:
            out = np.unpackbits(z["m"], axis=1, count=h * w).reshape(out.shape)
    if more is not None:
        out |= more.astype(np.uint8)
    return out


def doubt(a, b, size, area):
    """Quanto desconfiar da mudança de tamanho `size` entre os pontos a e b: a distância até a régua mais
    próxima, entre a média dos pares de pontos e a silhueta. Diferença de até 10% é normal."""
    i, j = np.random.default_rng(0).integers(0, len(a), (2, 2000))
    da, db = (np.linalg.norm(p[i] - p[j], axis=1) for p in (a, b))
    far = da >= max(1e-6, np.median(da))
    pairs = np.median(db[far] / da[far]) if far.any() else size
    return max(0., min(abs(np.log(size / max(r, 1e-6))) for r in (pairs, area)) - .1)


def middle(stack):
    """Mediana da pilha sem contar os NaN, e quantos valores havia em cada lugar. É o np.nanmedian, dezenas de vezes mais rápido."""
    import torch
    x = torch.from_numpy(np.stack(stack))
    x = x.cuda() if torch.cuda.is_available() else x
    many = (~x.isnan()).sum(0)
    x = torch.where(x.isnan(), torch.inf, x).sort(0).values
    low, high = (x.gather(0, k.clamp_min(0)[None])[0] for k in ((many - 1) // 2, many // 2))
    return torch.where(many > 0, (low + high) / 2, torch.nan).cpu().numpy(), many.cpu().numpy()


class Motion:
    """Liga pixels, distâncias e velocidades entre quadros vizinhos."""

    def __init__(self, cam, frames, keys, depth, mask, owners=None):
        self.owners = owners
        self.coverage = {"sem_par":0, "mesmo_alvo":0}
        if owners is not None:
            if owners.dtype != np.uint8 or owners.shape != mask.shape or not np.array_equal(owners>0, mask>0):
                raise ValueError("Camadas incompatíveis com a máscara de movimento")
        self.cam, self.n, self.keys, self.mask = cam, len(frames), keys, mask
        self.go, self.back = G.flows(frames)
        self.grid = [a.astype(np.float32) for a in np.mgrid[:cam.h, :cam.w][::-1]]
        self.depth = self.settle(depth)
        self.memo, self.veil = {}, {}
        self.soft = [cv2.blur(f, (5, 5)) for f in frames]

    def chain(self, t, to, start=None):
        """Onde cada pixel do quadro t cai no quadro `to`. `start`: posições de partida, se não a grade."""
        x, y = (a.copy() for a in start or self.grid)
        while t != to:
            d = np.asarray(self.go[t] if t < to else self.back[t - 1], np.float32)
            x, y = (a + cv2.remap(d[..., i], x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for i, a in enumerate((x, y)))
            t += 1 if t < to else -1
        return x, y

    def settle(self, depth):
        """A distância do que se move acompanha a mudança de tamanho na imagem, sem pulos entre chaves."""
        if self.owners is not None:
            return layers.settle(self,depth,doubt)
        K, X, Y = self.keys, *self.grid
        seen = np.array([(self.mask[k] > 0).sum() > 50 for k in K])
        if seen.sum() < 2:
            return depth
        first = np.array([np.log(np.median(d[self.mask[k] > 0])) if s else 0. for d, k, s in zip(depth, K, seen)])
        rows, goal = [np.eye(len(K))[i] / .1 for i in np.flatnonzero(seen)], list(first[seen] / .1)
        for i in np.flatnonzero(seen[:-1] & seen[1:]):
            x, y = self.chain(K[i], K[i+1])
            q = (self.mask[K[i]] > 0) & (cv2.remap(self.mask[K[i+1]], x, y, cv2.INTER_NEAREST) > 0)
            if q.sum() < 50:
                continue
            a, b = np.column_stack((X[q], Y[q]))[::7].copy(), np.column_stack((x[q], y[q]))[::7].copy()
            M, _ = cv2.estimateAffinePartial2D(a, b)
            if M is None:
                continue
            slack = .02 + doubt(a, b, np.hypot(M[0, 0], M[0, 1]), np.sqrt((self.mask[K[i+1]] > 0).sum() / (self.mask[K[i]] > 0).sum()))
            row = np.zeros(len(K))
            row[[i, i + 1]] = -1 / slack, 1 / slack
            rows.append(row)
            goal.append((np.log(self.cam.f[K[i+1]] / self.cam.f[K[i]]) - np.log(np.hypot(M[0, 0], M[0, 1]))) / slack)     # zoom não é aproximação
        A, b, w = np.array(rows), np.array(goal), np.ones(len(rows))
        for _ in range(15):
            x = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)[0]
            w[:seen.sum()] = 1 / np.sqrt(1 + ((A @ x - b)[:seen.sum()] / 1.5)**2)     # a profundidade salta de um lote para outro; o tamanho na imagem, não
        return np.stack([np.where(cv2.dilate(self.mask[k], np.ones((5, 5))) > 0, d * np.exp(a - c), d) if s else d
                         for d, k, a, c, s in zip(depth, K, x, first, seen)]).astype(np.float32)

    def at(self, t):
        """Distância no quadro t, levada das duas chaves vizinhas pelo fluxo."""
        if t in self.memo:
            return self.memo[t]
        K = self.keys
        i = int(np.searchsorted(K, t, "right")) - 1
        if K[i] == t:
            return self.depth[i]
        if self.owners is not None:
            self.memo[t] = layers.interpolate(self,t,i)
            return self.memo[t]
        a, out, total, on = (t - K[i]) / (K[i+1] - K[i]), 0., 0., self.mask[t] > 0
        for j, w in ((i, 1 - a), (i + 1, a)):
            x, y = self.chain(t, K[j])
            # em corrida o fluxo escorrega: pessoa só pega distância de pessoa e fundo só de fundo
            fair = cv2.remap((self.mask[K[j]] > 0).astype(np.uint8), x, y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
            fair = np.where(on, fair == 1, fair == 0)
            w = np.where(fair, w, 1e-4 * w).astype(np.float32)
            out = out + w * np.log(cv2.remap(self.depth[j], x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
            total = total + w
        out = out / total
        for side in (on, ~on):                  # sem par em nenhuma das duas chaves: a distância do vizinho do mesmo lado
            good = side & (total > .01)
            lost = side & ~good
            if lost.any() and good.sum() > 50:
                _, near = cv2.distanceTransformWithLabels((~good).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
                table = np.zeros(near.max() + 1, np.float32)
                table[near[good]] = out[good]
                out[lost] = table[near[lost]]
        self.memo[t] = np.exp(out).astype(np.float32)
        return self.memo[t]

    def still(self, t, reach=(5, 10), far=(60, 120, 240)):
        """O que a máscara pegou mas está parado no mundo: quem posa sem se mexer, paciente deitado, pano.

        O ponto, levado só pela câmera, cai onde a imagem o levou. A régua é o erro do próprio cenário
        naquele instante, para um trecho tremido não virar movimento. Quem posa e depois anda não é
        cenário: longe no tempo, o ponto não pode ter saído do lugar muito mais do que o próprio cenário."""
        cam, on = self.cam, self.mask[t] > 0
        if not on.any() or on.all():
            return np.zeros_like(on)
        P = cam.lift(np.column_stack([a.ravel() for a in self.grid]).astype(float), self.at(t).ravel(), t)
        off = []
        for k in (t + s * r for s in (-1, 1) for r in reach):
            if 0 <= k < self.n:
                uv, _ = cam.project(P, k)
                x, y = self.chain(t, k)
                off.append(np.hypot(uv[:, 0] - x.ravel(), uv[:, 1] - y.ravel()))
        if not off:
            return np.zeros_like(on)
        off = np.nan_to_num(np.median(off, 0), nan=1e3).reshape(on.shape).astype(np.float32)
        ruler = min(3., max(1.5, 2.5 * float(np.median(off[~on]))))
        calm = (on & (off < ruler)).astype(np.uint8)
        for s in (-1, 1):
            k, walk = t, self.grid
            for r in far:
                if not calm.any() or not 0 <= t + s * r < self.n:
                    break
                walk, k = self.chain(k, t + s * r, walk), t + s * r
                (x, y), (u, v) = walk, cam.project(P, k)[0].T.reshape(2, *on.shape)
                e = np.hypot(u - x, v - y)
                here = (u > 2) & (u < cam.w - 3) & (v > 2) & (v < cam.h - 3) & np.isfinite(e)
                if (here & ~on).sum() > 100:
                    calm[here & (e > 4 + 4 * np.median(e[here & ~on]))] = 0
        return cv2.morphologyEx(calm, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0

    def passing(self, t, reach=(5, 10, 20, 30, 45, 60, 90, 120, 180, 240)):
        """O que passa na frente do cenário e nenhum nome achou: mão da plateia, galho, carro ao fundo.

        A cor do cenário em cada ponto é a mais comum dele em toda a tomada, levado só pela câmera; quem tem
        outra cor está passando. Se a cor engana pouco, o fluxo desempata. A régua é o próprio quadro, para
        luz mudando ou câmera um pouco errada não virar movimento."""
        cam, on = self.cam, self.mask[t] > 0
        if t in self.veil:
            return self.veil[t]
        P = cam.lift(np.column_stack([a.ravel() for a in self.grid]).astype(float), self.at(t).ravel(), t)
        here = self.soft[t].astype(np.float32)
        tint, slip = [np.where(on[..., None], np.nan, here)], []
        for k in (t + s * r for r in reach for s in (-1, 1)):
            if not 0 <= k < self.n:
                continue
            uv, z = cam.project(P, k)
            u, v = np.nan_to_num(uv, nan=-99).T.reshape(2, *on.shape).astype(np.float32)
            ok = (u > 1) & (u < cam.w - 2) & (v > 1) & (v < cam.h - 2) & (cv2.remap(self.mask[k].astype(np.uint8), u, v, cv2.INTER_NEAREST) == 0)
            if (ok & ~on).sum() < 100:
                continue
            c = cv2.remap(self.soft[k], u, v, cv2.INTER_LINEAR).astype(np.float32)
            c = c - np.median((c - here)[ok & ~on], 0)
            tint.append(np.where(ok[..., None], c, np.nan))
            if abs(k - t) == reach[0]:
                x, y = self.chain(t, k)
                slip.append(np.where(ok, np.hypot(u - x, v - y), np.nan))
        if len(tint) < 4:
            return np.zeros_like(on)
        color, many = middle(tint)
        tint = np.where(many[..., 0] >= 4, np.abs(here - color).max(2), 0.)
        slip = np.nan_to_num(middle(slip)[0]) if slip else np.zeros(on.shape)
        far = max(14., 5 * float(np.median(tint[~on])))
        out = (tint > far) | (tint > far / 2) & (slip > max(3., 5 * float(np.median(slip[~on]))))
        out = cv2.morphologyEx((out & ~on).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        self.veil[t] = (cv2.dilate(out, np.ones((5, 5), np.uint8)) > 0) & ~on
        return self.veil[t]

    def births(self, hold=()):
        """Instantes em que nascem gaussians: mais juntos onde o movimento é rápido."""
        out, run, hold = [0], 0., set(hold)
        for t in range(1, self.n):
            q = self.mask[t-1] > 0
            run += np.percentile(np.linalg.norm(self.go[t-1][q].astype(np.float32), axis=1), 70) if q.any() else 0
            if run > PIXELS or t - out[-1] >= EVERY:
                out.append(t)
                run = 0.
        free = [t for t in range(self.n) if t not in hold]
        return sorted({free[max(0, int(np.searchsorted(free, t, "right")) - 1)] for t in out})

    def speed(self, t):
        """Velocidade no mundo dos pixels do que se move; o resto fica parado."""
        a, b, cam = max(0, t - 1), min(self.n - 1, t + 1), self.cam
        ends = [(k, self.chain(t, k), self.at(k)) for k in (a, b)]

        def move(uv, P):
            if not len(uv):
                return np.zeros_like(P)         # tudo parado neste instante
            u, v = uv.T
            where = []
            if self.owners is not None:
                ids = self.owners[t][v,u]
                trusted = ids != layers.UNKNOWN
            for k, (x, y), z in ends:
                q = np.column_stack((x[v, u], y[v, u])).astype(np.float32)
                if self.owners is None:
                    distance = cv2.remap(z,q[:,0],q[:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).ravel()
                else:
                    distance,ok = layers.sample(z,self.owners[k],ids,q[:,0],q[:,1])
                    trusted &= ok
                where.append(cam.lift(q,distance,k))
            V, on, loose = (where[1] - where[0]) / (b - a), self.mask[t][v, u] > 0, self.passing(t)[v, u]
            good = (on | loose) & (np.linalg.norm(V, axis=1) < .08 * self.at(t)[v, u])
            if self.owners is None:
                V[on & ~good] = np.median(V[good & on], 0) if (good & on).any() else 0
            else:
                good &= trusted
                for tag in np.unique(ids[on & ~good]):
                    keep = good & (ids == tag)
                    V[(ids==tag) & ~good] = np.median(V[keep],0) if keep.any() else 0
                ambiguous = ids == layers.UNKNOWN
                if ambiguous.any():
                    V[ambiguous] = layers.tangent(self,t,ends,uv[ambiguous],P[ambiguous])
            V[~on & ~(loose & good)] = 0
            return V
        return move


def held(n, width):
    """Quadros de conferência: blocos de `width` seguidos, um décimo do trecho. Sempre sobra vizinho dos dois lados."""
    return [t for a in range(3, n - width, 10 * width) for t in range(a, a + width)] if width else []


def between(frames, hold):
    """Controle: média, pesada pela distância, dos dois quadros treinados mais próximos. Sem 3D nenhum.
    Se a cena aprendida não ganha disto, a nota alta só diz que o vídeo muda pouco."""
    out, free = {}, np.setdiff1d(np.arange(len(frames)), hold)
    for t in hold:
        i = int(np.searchsorted(free, t))
        a, b = free[max(0, i - 1)], free[min(i, len(free) - 1)]
        k = (t - a) / (b - a) if b > a else 0.
        mix = frames[a] * (1 - k) + frames[b] * k
        out[t] = round(float(-10 * np.log10(np.mean(((mix - frames[t]) / 255.)**2) + 1e-12)), 2)
    return out


def motion_seeds(L, cam, frames, M, mask, move, B, gap, light, hold, *, fill_gaps=True):
    """Leave the original birth schedule intact. Add only resolvable detail."""
    seed = []
    fine = 0
    for t, g in zip(B, gap):
        life = max(1.2, .8*g)
        active = move(t)
        velocity = M.speed(t)
        base = L.seeds(cam, frames, t, M.at(t), active, 4 if light else 3, life, mask[t], velocity)
        if not light and M.owners is not None:
            extra = layers.fine_edges(M.owners[t], active, frames[t])
            if extra.any():
                detail = L.seeds(cam, frames, t, M.at(t), extra, 1, min(life, 2.1), mask[t], velocity)
                detail["opacity"] *= .83
                base = L.merge([base, detail])
                fine += int(extra.sum())
        seed.append(base)
    if fill_gaps and not light and M.owners is not None:
        included = set(B) | set(hold)
        for t in range(1, len(frames)-1):
            if t in included:
                continue
            extra = layers.fine_edges(M.owners[t], mask[t]>0, frames[t], skipped=True, flow=M.go[t])
            if not extra.any():
                continue
            extra &= move(t)
            if extra.any():
                detail = L.seeds(cam, frames, t, M.at(t), extra, 1, 1.2, mask[t], M.speed(t))
                detail["opacity"] *= .83
                seed.append(detail)
                fine += int(extra.sum())
    return seed, fine


def learn(video, result, cache, log=print, tick=lambda part: None, hold_width=0, more=None, rounds=None, light=False):
    """Devolve a cena aprendida de uma tomada, em arrays numpy, e as medidas."""
    import areas_learn as L
    if "Camera" not in result["areas"]:
        raise ValueError("Rastreie a câmera antes de gerar gaussians")
    if result["cortes"]:
        raise ValueError("Uma tomada por vez")
    n, start = result["quadros"], time.time()
    frames = read(video, result["primeiro_quadro"], n)
    h, w = frames[0].shape[:2]
    cam = G.Camera(result, w, h)
    keys, depth, found = look(frames, cache, log=log)
    tick(.15)
    done = [0]

    def seen():
        done[0] += 2 if light else 1
        tick(.15 + .3 * min(1, done[0] / n))
    # Human depth must only consume the person detector. Other moving
    # silhouettes still contribute to motion, seeds and background exclusion.
    human = moving(frames, found, cache, None, seen, 2 if light else 1)
    mask, owners = layers.combine(human, more)
    tick(.45)
    hold = held(n, hold_width)
    free = ~np.isin(keys, hold)             # quadro de conferência não empresta cor nem profundidade
    keys, depth = keys[free], depth[free]
    depth, spread = G.fit_depth(result, cam, keys, depth, mask[keys])
    M = Motion(cam, frames, keys, depth, mask, owners=owners)
    if light:
        flesh = {"modo": "leve"}
        sculpted = areas_mesh.stand(result, keys, M.depth, human[keys], result["tamanho"][0] / cam.w)
    else:
        sculpted, flesh = areas_mesh.sculpt(video, result, cam, keys, M.depth, human[keys], cache, log)
    M.depth = layers.protect(M.depth,sculpted,owners,keys)
    j = np.arange(0, len(keys), 3 if len(keys) >= 9 else 1)
    from functools import lru_cache
    @lru_cache(maxsize=64)
    def move(t):
        return (mask[t] > 0) & ~M.still(t) | M.passing(t)
    blocked = [cv2.dilate(move(k).astype(np.uint8), np.ones((9, 9))) > 0 for k in keys[j]]
    static = G.static_set(cam, frames, keys[j], M.depth[j], blocked, 3 if light else 2)
    B = M.births(hold)
    gap = np.gradient(np.array(B, float)) if len(B) > 1 else np.ones(1)
    seed, fine = motion_seeds(L, cam, frames, M, mask, move, B, gap, light, hold)
    tick(.5)
    log(f"Preparo {time.time()-start:.1f} s, {len(B)} nascimentos")
    start, rounds = time.time(), rounds or (max(400, LIGHT * n) if light else max(1500, ROUNDS * n))
    learner = L.Learner(cam, frames, static, L.merge(seed), hold, rounds, longest=LONGEST)
    rng = np.random.default_rng(0)
    if "_anchors" in result and not hold:
        from areas_consensus import bind
        flesh["quadros_ancorados"] = bind(learner,result["_anchors"],cam)
    fresh = [t for t in map(int, keys) if t not in set(hold)]
    for i in range(rounds):
        learner.step()
        if i % 50 == 0:
            tick(.5 + .45 * i / rounds)
        if light and i == rounds * 2 // 3:
            learner.spare(SPARE)
        if i in (rounds // 6, rounds // 3, rounds // 2):
            learner.prune()
            new = []
            for t in fresh:
                e, cover = learner.errors(t)
                e = (e + .3 * (cover < .5))**1.5
                new.append(L.seeds(cam, frames, t, M.at(t), rng.random(e.shape) < np.minimum(1, e / e.sum() * (60 if light else FRESH) * n / len(fresh)), 1, 4, mask[t], M.speed(t)))
            learner.add(L.merge(new))
    learner.prune()
    info = dict(treino_s=round(time.time() - start, 1), fixos=learner.count()[0], moveis=learner.count()[1], nascimentos=len(B),
                desvio_da_profundidade=round(float(np.median(spread)), 4), ajuda=dict(quadros_com_pessoa=int((human.sum((1, 2)) > 0).sum()), **flesh))
    if owners is not None:
        counts = np.bincount(owners.ravel(),minlength=256)
        info["camadas_4d"] = dict(M.coverage, detalhes=fine, instancias=int(np.count_nonzero(counts[1:-1])),
                                  ambiguos=int(counts[-1]), cobertos=int(counts[1:].sum()))
    if hold:
        learner.aim(hold, 0)                # câmera só pelos vizinhos: nada do quadro escondido foi visto
        blind = L.score(learner.scene, learner.view, frames, hold)
        learner.aim(hold)
        rows, plain = L.score(learner.scene, learner.view, frames, hold), between(frames, hold)
        info["medidas"] = [dict(quadro=t, quadro_db=a, vazio=b, sem_ajuste_db=c[1], controle_db=plain[t]) for (t, a, b), c in zip(rows, blind)]
    # O que ninguém viu é continuado pela vizinhança. Se piorar o que foi visto, não entra.
    import areas_fill
    extra, check = areas_fill.complete(cam, frames, keys, M.depth, mask), hold or fresh[::4]
    many = 0 if extra is None else len(extra["xyz"])
    if many:
        note = lambda: float(np.median([r[1] for r in L.score(learner.scene, learner.view, frames, check)]))  # noqa: F821
        before = note()
        learner.fill(extra)
        after = note()
        info["inventados"] = dict(gaussians=many, antes_db=round(before, 2), depois_db=round(after, 2), entrou=after > before - .05)
        if not info["inventados"]["entrou"]:
            learner.drop(many)
            many = 0
    tick(.97)
    out = learner.scene.arrays(cam)
    out["fixed"]["label"] = np.where(np.arange(len(out["fixed"]["xyz"])) >= len(out["fixed"]["xyz"]) - many, areas_fill.INVENTED, 0)
    del learner
    areas_host.tidy()
    return dict(out, info=info, frames=frames, cam=cam, mask=mask,
                visibility=owners, person_mask=human, z_keys=keys, z_maps=M.depth)

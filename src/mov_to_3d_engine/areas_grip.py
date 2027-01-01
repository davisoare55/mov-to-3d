"""Mão de tamanho fixo ajustada ao vídeo e à lata que ela segura, a sequência inteira de uma vez.

A pose dos dedos vem de areas_fingers. Aqui ela vira um esqueleto de ossos constantes, com cada junta dentro
da faixa de uma mão humana, e a sequência é resolvida com: as juntas e o recorte na imagem, a pele fora da lata,
os dedos próximos encostados nela, o ponto de contato sem escorregar e o movimento sem tremor.
As ideias de contato são do CHOIR (arXiv 2605.20992) e do HOLD (arXiv 2311.18448); o código é próprio.
"""
import json
import os
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation

import areas_host

HANDS = ("hand", "left hand", "right hand")
LOST = ("ausente", "perdida", "incerta")
POINTS = [42, 61, 62, 63, 64, 56, 57, 58, 59, 52, 53, 54, 55, 48, 49, 50, 51, 44, 45, 46, 47]  # ordem do MediaPipe
PARENT = np.array([-1, 0, 1, 2, 3, 4, 0, 6, 7, 8, 0, 10, 11, 12, 0, 14, 15, 16, 0, 18, 19, 20, 21])
ORDER = list(range(1, 23))
FINGERS = [(19, 20, 21, 22), (14, 15, 16, 17), (10, 11, 12, 13), (6, 7, 8, 9), (2, 3, 4, 5)]
# Faixa de cada junta em graus, no eixo do osso anterior: torção, abertura e dobra.
KNUCKLE, HINGE, TIP = ((-15, -30, -40), (12, 14, 92)), ((-3, -2, -8), (2, 7, 108)), ((-3, -2, -10), (3, 5, 82))
RANGE = {**{a: KNUCKLE for a in (2, 6, 10, 14)}, **{a: HINGE for a in (3, 7, 11, 15)}, **{a: TIP for a in (4, 8, 12, 16)},
         18: ((-5, -20, -5), (28, 15, 25)), 19: ((-25, -32, -28), (22, 14, 25)), 20: ((-8, -2, -15), (2, 9, 60)), 21: ((-5, -11, -15), (8, 4, 82))}
FREE = sorted(RANGE)


def read(video, first, rows, guide, cache, log=print):
    """areas_fingers no ambiente da placa de vídeo, guardado no cache. rows: [quadro, cx, cy, lado, focal]; guide: juntas vistas ou None."""
    from areas_sensor import MODELS, digest, load_part, save_part
    here, folder = Path(__file__).resolve(), MODELS / "sam3d-body-6bit"
    if not len(rows) or not (folder / "model.safetensors").is_file():
        return None
    rows = np.array([[round(float(v), 1) for v in r] for r in rows], np.float32)
    guide = [None if g is None else np.asarray(g, float).round(1).tolist() for g in guide]
    stat, code = os.stat(video), here.with_name("areas_fingers.py")
    path = Path(cache) / f"mao3d-{digest(rows, str(Path(video).resolve()), stat.st_size, stat.st_mtime_ns, first, code.read_text(), json.dumps(guide))}.npz"
    z = load_part(path) if path.is_file() else None
    if z is None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "j.json").write_text(json.dumps(dict(video=str(video), primeiro=int(first), pesos=str(folder), saida=str(tmp / "o.npz"),
                                                        guia=guide if any(g is not None for g in guide) else None,
                                                        linhas=[[int(r[0]), *map(float, r[1:5]), 0] for r in rows])))
            r = subprocess.run([str(areas_host.vision_python()), str(code), str(tmp / "j.json")], stderr=subprocess.PIPE, text=True,
                               stdout=None if os.getenv("TRACK_STUDIO_PROGRESS") == "1" else subprocess.PIPE, env=areas_host.vision_env())
            if r.returncode:
                raise RuntimeError(r.stderr.strip()[-400:])
            with np.load(tmp / "o.npz") as o:
                z = {k: o[k] for k in o.files}
        log(f"Dedos: {len(rows)} leituras em {float(z['segundos']):.1f} s, {float(z['memoria_gb']):.2f} GB")
        Path(cache).mkdir(parents=True, exist_ok=True)
        save_part(path, z)
    return z


class Mould:
    """A mão desta pessoa em repouso: ossos, pele e a ligação entre os dois."""

    def __init__(self, z, parts, left=False):
        ids = parts["_hand_ids"]
        flip = np.array([-1., 1, 1]) if left else np.ones(3)
        self.weights = parts["hand"][2]
        self.faces = [f[::-1] for f in parts["hand"][1]] if left else parts["hand"][1]
        joints, turn = z["molde_juntas"][42:65].astype(float), z["molde_giros"][42:65].astype(float)
        self.bones = np.array([np.zeros(3) if p < 0 else turn[p].T @ (joints[k] - joints[p]) for k, p in enumerate(PARENT)])
        self.rest = np.array([np.eye(3) if p < 0 else turn[p].T @ turn[k] for k, p in enumerate(PARENT)])
        self.skin = np.einsum("jba,vjb->vja", turn, z["molde"][ids].astype(float)[:, None] - joints[None])
        self.flip = flip
        self.size = float(np.linalg.norm(joints[13] - joints[0]))
        self.owner = self.weights.argmax(1)


def angles(z, mould):
    """Rotações lidas -> giro do punho e ângulo de cada junta em relação ao osso anterior."""
    # A mão esquerda foi lida no espelho; o esqueleto é sempre o da direita e o espelho volta no fim.
    turn = mould.flip[:, None] * z["giros"].astype(float)
    local = np.einsum("nkji,nkjl->nkil", turn[:, np.maximum(PARENT, 0)], turn)
    n = len(turn)
    v = np.zeros((n, 23, 3))
    for k in FREE:
        v[:, k] = Rotation.from_matrix(local[:, k] @ mould.rest[k].T).as_rotvec()
    return turn[:, 0], v


def _robust(x):
    """Tira leituras isoladas que saltam e voltam no quadro seguinte."""
    m = median_filter(x, size=(5,) + (1,) * (x.ndim - 1), mode="nearest")
    far = abs(x - m)
    limit = 3 * np.maximum(np.median(far, axis=0), 1e-3)
    return np.where(far > limit, m, x)


def _distance(q, radius, half, torch):
    """Distância com sinal até um cilindro fechado, no referencial dele."""
    a = torch.sqrt(q[..., 0] ** 2 + q[..., 2] ** 2 + 1e-12) - radius
    b = q[..., 1].abs() - half
    return torch.maximum(a, b).clamp(max=0) + torch.sqrt(a.clamp(min=0) ** 2 + b.clamp(min=0) ** 2 + 1e-12)


def _turns(v, torch):
    a = torch.sqrt((v * v).sum(-1) + 1e-12)[..., None, None]
    o = torch.zeros_like(v[..., 0])
    x, y, z = v.unbind(-1)
    K = torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(*v.shape[:-1], 3, 3) / a
    return torch.eye(3, dtype=v.dtype) + torch.sin(a) * K + (1 - torch.cos(a)) * (K @ K)


class Solver:
    """Uma mão em n quadros seguidos. Tudo na câmera verdadeira de cada quadro (metros da cena)."""

    def __init__(self, mould, wrist, pose, at, cam, regions, can, scale=1., threads=6):
        import torch
        self.t, self.mould, self.n = torch, mould, len(at)
        torch.set_num_threads(min(threads, max(1, (os.cpu_count() or 2) - 2)))
        self.T = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)
        T = self.T
        self.cam = {k: T(v) for k, v in cam.items()}                 # C, R, f, c
        self.regions, self.can = regions, can
        self.scale = scale
        self.bones, self.rest = T(mould.bones * scale), T(mould.rest)
        self.skin, self.weights, self.flip = T(mould.skin * scale), T(mould.weights), T(mould.flip)
        self.base, self.pose0, self.at0 = T(wrist), T(pose), T(at * scale)
        low, high = (T(np.radians([RANGE[k][s] for k in FREE])) for s in (0, 1))
        self.low, self.high = low, high
        self.dw, self.dv, self.da = (torch.zeros(s, requires_grad=True) for s in ((self.n, 3), (self.n, len(FREE), 3), (self.n, 3)))

    def pose(self):
        t = self.t
        turn = _turns(self.dw * .2, t) @ self.base
        v = self.pose0[:, FREE] + self.dv * .2
        local = {k: _turns(v[:, a], t) @ self.rest[k] for a, k in enumerate(FREE)}
        R, p = [turn], [self.at0 + self.da * .02]
        for k in ORDER:
            q = PARENT[k]
            R.append(R[q] @ local[k] if k in local else R[q] @ self.rest[k])
            p.append(p[q] + (R[q] @ self.bones[k]) * self.flip)
        return v, t.stack(R, 1), t.stack(p, 1)

    def surface(self, R, p, pick=slice(None)):
        # v = soma dos ossos w_j (R_j s_j + p_j), numa só multiplicação de matrizes por quadro
        w, s = self.weights[pick], self.skin[pick]
        local = (w[..., None] * s).reshape(len(w), -1)
        return self.t.einsum("nja,vj->nva", p, w) + (local @ R.transpose(2, 3).reshape(self.n, -1, 3)) * self.flip

    def world(self, x):
        return self.t.einsum("nab,n...b->n...a", self.cam["R"], x) + self.cam["C"].reshape(self.n, *(1,) * (x.dim() - 2), 3)

    def image(self, x):
        f = self.cam["f"].reshape(self.n, *(1,) * (x.dim() - 1))
        return x[..., :2] / x[..., 2:].clamp(min=.02) * f + self.cam["c"]

    def inside(self, x):
        """Pontos da câmera no referencial da lata."""
        return self.t.einsum("nba,n...b->n...a", self.can["B"], self.world(x) - self.can["O"].reshape(self.n, *(1,) * (x.dim() - 2), 3))

    def energy(self, stage):
        t, S = self.t, self.span
        v, R, p = self.pose()
        skin = self.surface(R, p, self.pick)
        e = {}
        # Juntas na imagem: as que aparecem mandam; as escondidas só orientam.
        d = (self.image(p) - self.uv0) / S[:, None, None] * 40
        trust = self.trust
        e["juntas"] = (trust[:, None] * self.seen * (t.sqrt(1 + (d * d).sum(-1)) - 1)).mean() * 2
        if self.can is not None and self.can.get("rod"):e["juntas"] *= 2
        e["leitura"] = (trust[:, None] * ((self.dv * .2 / .20) ** 2).sum(-1)).mean() + (trust * ((self.dw * .2 / .15) ** 2).sum(-1)).mean() * 1.5
        e["fundo"] = ((p[:, 0, 2] - self.at0[:, 2]) / (.10 * self.mould.size * self.scale * 2)).pow(2).mul(trust).mean() * .2
        e["faixa"] = (((self.low - v).clamp(min=0) + (v - self.high).clamp(min=0)) / .05).pow(2).sum(-1).mean()
        # Tremor: aceleração no mundo quando a mão está livre, na lata enquanto ela segura.
        size = self.mould.size * self.scale
        w = self.world(p) / size
        acc = (w[2:] - 2 * w[1:-1] + w[:-2]) / .012
        free = 1.
        if self.can is not None:
            q = self.inside(p) / size
            hold = self.hold[2:] * self.hold[1:-1] * self.hold[:-2]
            rel = (q[2:] - 2 * q[1:-1] + q[:-2]) / .012
            e["preso"] = (hold[:, None] * (t.sqrt(1 + (rel * rel).sum(-1)) - 1)).mean()
            free = 1 - .8 * hold[:, None]
        e["tremor"] = (free * (t.sqrt(1 + (acc * acc).sum(-1)) - 1)).mean()
        a = (v[2:] - 2 * v[1:-1] + v[:-2]) / .06
        e["dobras"] = (t.sqrt(1 + (a * a).sum(-1)) - 1).mean() * .6
        # Recorte: a pele não passa do que a imagem permite, e o recorte não fica descoberto.
        uv = self.image(skin)
        if self.regions is not None:
            g = uv / self.regions["size"] * 2 - 1
            out = t.nn.functional.grid_sample(self.regions["away"], g[:, None], align_corners=False, padding_mode="border")[:, 0, 0]
            out = (out / S[:, None] * 40).clamp(max=12)
            e["sobra"] = (t.sqrt(1 + out * out) - 1).mean() * 2
            if stage:
                px, on = self.regions["pixels"], self.regions["on"]
                near = t.cdist(px, uv[:, ::2]).min(-1).values / S[:, None] * 40
                near = (near - 1).clamp(min=0, max=8)
                e["falta"] = (on * (t.sqrt(1 + near * near) - 1)).sum() / on.sum().clamp(min=1) * .6
        if self.can is not None:
            q = self.inside(skin)
            unit = size / .19 * .001                                  # um milímetro de mão real, na escala da cena
            d = _distance(q, self.can["radius"], self.can["half"], t) / unit
            deep = (-d - .8).clamp(min=0)
            e["dentro"] = (deep ** 2).sum(-1).mean() * (.003 if stage else .0006)
            if self.can.get('rod'):
                deep=(-d-.18).clamp(min=0)
                e["dentro"]=(deep.square().sum(-1)*self.hold).mean()*(.065 if stage else .004)
            close = t.stack([d[:, g].topk(min(4, len(g)), 1, largest=False).values.mean(1) for g in self.groups], 1)
            pull = close.clamp(min=0) ** 2
            reach = 14. if stage else 25.
            tip = self.tips
            e["contato"] = (self.hold[:, None] * tip * (pull / (pull + reach ** 2))).sum(-1).mean() * 1.2
            if self.can.get('rod'):
                e['contato']=(self.hold[:,None]*self.tips*(pull/(pull+64))).sum(-1).mean()*2.5
            # Encostado, o dedo acompanha a lata.
            touch = t.exp(-(close.detach().clamp(min=0) / 6) ** 2) * self.hold[:, None]
            at = t.stack([q[:, g].mean(1) for g in self.groups], 1) / unit
            slip = (at[1:] - at[:-1]).norm(dim=-1)
            e["escorrega"] = (t.minimum(touch[1:], touch[:-1]) * (t.sqrt(1 + (slip / 1.5) ** 2) - 1)).mean() * .8
            # O que a imagem mostra como lata não pode ter dedo na frente.
            if self.regions is not None:
                shown = t.nn.functional.grid_sample(self.regions["object"], g[:, None], align_corners=False)[:, 0, 0]
                eye = self.inside(t.zeros(self.n, 1, 3))
                ray = q - eye
                aa = (ray[..., [0, 2]] ** 2).sum(-1).clamp(min=1e-9)
                bb = (ray[..., [0, 2]] * eye[..., [0, 2]]).sum(-1)
                disc = bb * bb - aa * ((eye[..., [0, 2]] ** 2).sum(-1) - self.can["radius"] ** 2)
                enter = (-bb - t.sqrt(disc.clamp(min=1e-12))) / aa
                front = ((enter.detach() - 1) * skin[..., 2] / unit).clamp(min=0, max=30) * (disc > 0) * (shown > .6)
                e["frente"] = front.mean() * .25
        return e

    def resize(self, grow):
        self.scale *= grow
        self.bones, self.skin, self.at0 = self.bones * grow, self.skin * grow, self.at0 * grow

    def _grip_cost(self, factor, grow):
        """Quanto falta para a pegada fechar com a mão inteira a outra distância (e, se grow, também maior)."""
        t = self.t
        _, _, p, skin = self._start
        root = p[:, :1]
        moved = (skin * factor if grow else skin + root * (factor - 1))
        d = _distance(self.inside(moved), self.can["radius"], self.can["half"], t) / (self.mould.size * self.scale / .19 * .001)
        close = t.stack([t.stack([d[:, g].min(1).values for g in self.groups[2 * k:2 * k + 2]]).min(0).values for k in range(len(FINGERS))], 1).clamp(min=0)
        thumb, others = close[:, 0] ** 2, close[:, 1:].sort(1).values[:, :3] ** 2
        gap = thumb / (thumb + 400) + (others / (others + 400)).mean(1)
        deep = (-d).clamp(min=0).topk(20, 1).values.mean(1) / 12
        return gap + deep

    def approach(self):
        """Tamanho da mão e distância de partida: os que deixam polegar e dedos dos dois lados da lata."""
        t = self.t
        held = self.hold > .5
        if not held.any():
            return 1.
        with t.no_grad():
            self._start = (*self.pose(), None)
            self._start = (*self._start[:3], self.surface(self._start[1], self._start[2], self.pick))
            grid = np.geomspace(.6, 1.7, 61)
            cost = np.array([float(self._grip_cost(k, True)[held].mean()) for k in grid]) + 15 * np.log(grid) ** 2
            grow = float(grid[cost.argmin()])
            self.resize(grow)
            self._start = (*self.pose(), None)
            self._start = (*self._start[:3], self.surface(self._start[1], self._start[2], self.pick))
            grid = np.linspace(.84, 1.2, 37)
            cost = t.stack([self._grip_cost(k, False) for k in grid], 1).numpy() + 6 * (grid - 1) ** 2
            cost = gaussian_filter1d(cost, 2.5, axis=0, mode="nearest") * held.numpy()[:, None] + 3 * (grid - 1) ** 2 * (~held).numpy()[:, None]
            # Um caminho só no tempo: a distância muda pouco de um quadro para o outro.
            step = 60 * (grid[:, None] - grid[None]) ** 2
            best, back = cost[0].copy(), []
            for row in cost[1:]:
                total = best[:, None] + step
                back.append(total.argmin(0))
                best = total.min(0) + row
            k = [int(best.argmin())]
            for b in back[::-1]:
                k.append(int(b[k[-1]]))
            path = gaussian_filter1d(grid[k[::-1]], 2., mode="nearest")
            self.at0 = self.at0 * self.T(path)[:, None]
        return grow

    def run(self, rounds=(110, 150), log=None):
        t = self.t
        # Metade da pele basta para o ajuste; a malha gravada é a inteira.
        self.pick = slice(None, None, 1 if self.can is not None and self.can.get("rod") else 2)
        v, R, p = self.pose()
        with t.no_grad():
            self.uv0 = self.image(self.points0)
            box = self.uv0.amax(1) - self.uv0.amin(1)
            self.span = box.amax(-1).clamp(min=8)
        if self.can is not None:
            own = self.mould.owner[self.pick]
            self.groups = [t.tensor(np.flatnonzero(own == k)) for f in FINGERS for k in f[1:-1]]
            tips = [1. if k == f[-2] else .5 for f in FINGERS for k in f[1:-1]]
            self.tips = self.T(tips)
            grow = self.approach()
            if log:
                log("tamanho", grow)
        for stage, steps in enumerate(rounds):
            opt = t.optim.Adam([self.dw, self.dv, self.da], lr=.06 if not stage else .035)
            plan = t.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.004)
            for k in range(steps):
                opt.zero_grad()
                e = self.energy(stage)
                loss = sum(e.values())
                loss.backward()
                opt.step()
                plan.step()
                if log and (k in (0, steps - 1)):
                    log(stage, k, round(loss.item(), 3), {a: round(b.item(), 3) for a, b in e.items()})
        with t.no_grad():
            v, R, p = self.pose()
            return v.numpy(), R.numpy(), p.numpy(), self.surface(R, p).numpy()




def _palm(mask, scale):
    """Centro e raio do maior círculo do recorte: a palma, mesmo quando o recorte inclui o antebraço."""
    d = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(d.argmax(), d.shape)
    return np.array([x + .5, y + .5]) / scale, max(float(d[y, x]) / scale, 1.)


def _sound(points, masks, scale):
    """Sem as detecções pequenas ou grandes demais para a palma vista: um esqueleto errado desvia a sequência."""
    known = sorted(points)
    ratio = np.array([np.ptp(points[i], axis=0).max() / _palm(masks[i], scale)[1] for i in known])
    usual = np.array([np.median(ratio[max(0, k - 12):k + 13]) for k in range(len(known))])
    return {i: points[i] for i, r, u in zip(known, ratio, usual) if .62 < r / u < 1.6}


def _boxes(points, masks, scale, frames, size):
    """Quadro a quadro, onde ler a mão. Sem juntas, o recorte leva a última caixa conhecida."""
    known = sorted(points)
    side = {i: float(np.ptp(points[i], axis=0).max()) * 1.9 for i in known}
    middle = {i: (points[i].min(0) + points[i].max(0)) / 2 for i in known}
    palm = {i: _palm(m, scale) for i, m in masks.items()}
    # Tamanho e lugar da mão em relação à palma vêm da sequência: um recorte ruim no quadro vizinho não manda sozinho.
    pairs = [k for k in known if k in palm]
    ratio = np.median([side[k] / palm[k][1] for k in pairs]) if pairs else 0
    out = []
    for i in frames:
        j = min(known, key=lambda k: abs(k - i))
        at, wide = middle[j], side[j]
        if i != j and i in palm and j in palm:
            grow = float(np.clip(palm[i][1] * ratio / wide, .67, 1.5))
            at, wide = palm[i][0] + (middle[j] - palm[j][0]) * grow, wide * grow
        out.append([*at, wide])
    out = gaussian_filter1d(_robust(np.array(out)), 1.5, axis=0, mode="nearest")
    return out if np.isfinite(out).all() and out[:, 2].min() > 16 else None


def _regions(masks, others, objects, frames, scale, size, torch, box=None):
    """Recortes em imagens pequenas para a otimização: distância até a área permitida, pixels da mão, lata à vista."""
    away, seen, pixels, on = [], [], [], []
    shape = next(iter(masks.values())).shape
    rng = np.random.default_rng(0)
    for n, i in enumerate(frames):
        m = masks.get(i, np.zeros(shape, np.uint8))
        free = m | others(i, shape)
        away.append(cv2.distanceTransform((free == 0).astype(np.uint8), cv2.DIST_L2, 5) / scale if m.any() else np.zeros(shape, np.float32))
        seen.append((objects.get(i, np.zeros(shape, np.uint8)) & (cv2.dilate(m, np.ones((3, 3), np.uint8)) == 0)).astype(np.float32))
        y, x = np.nonzero(m)
        if box is not None:
            # O que passa do alcance da mão é antebraço e não puxa os dedos.
            near = np.hypot(x / scale - box[n][0], y / scale - box[n][1]) < .36 * box[n][2]
            x, y = x[near], y[near]
        if len(x):
            k = rng.integers(0, len(x), 160)
            pixels.append((np.c_[x[k], y[k]] + .5) / scale)
            on.append(np.ones(160))
        else:
            pixels.append(np.zeros((160, 2)))
            on.append(np.zeros(160))
    T = lambda x: torch.tensor(np.array(x), dtype=torch.float32)
    return dict(away=T(away)[:, None], object=T(seen)[:, None], pixels=T(pixels), on=T(on), size=T(size))


def _path(area, world, focal):
    """A lata no mundo, quadro a quadro: eixo, centro, raio e meia altura; e quando ela sai do lugar."""
    geometry = area.get("geometria") or {}
    points = np.asarray(geometry.get("vertices"), float)
    if geometry.get("metodo") == "haste_cilindrica":
        return _rod_path(area, world, focal, points)
    if geometry.get("metodo") != "cilindro" or points.ndim != 2 or len(points) % 4 or area.get("inicio"):
        return None
    C, R, f = (np.asarray(world[k], float) for k in ("origem_camera", "rotacao_camera", "focal_px"))
    n = len(C)
    turns, moves = geometry.get("R") or area.get("R"), geometry.get("t") or area.get("t")
    if not turns or not moves or len(turns) < n:
        return None
    rings = np.full((n, 2, 3), np.nan)
    size = len(points) // 4
    fixed = {r["tomada"]: r for r in area.get("fixo") or [] if np.shape(r.get("vertices")) == points.shape}
    for i in range(n):
        r = fixed.get(world["tomada"][i])
        if r is not None and (r.get("movel_desde") is None or i < r["movel_desde"]):
            p = np.asarray(r["vertices"], float)
        elif turns[i] is not None and moves[i] is not None:
            p = (points @ np.asarray(turns[i], float).T + moves[i]) * [1, 1, f[i] / focal] @ R[i].T + C[i]
        else:
            continue
        rings[i] = p[:size].mean(0), p[-size:].mean(0)
    known = np.flatnonzero(np.isfinite(rings).all((1, 2)))
    if len(known) < 3:
        return None
    for a in range(2):
        for b in range(3):
            rings[:, a, b] = np.interp(np.arange(n), known, rings[known, a, b])
    axis = rings[:, 1] - rings[:, 0]
    tall = np.linalg.norm(axis, axis=1)
    y = axis / tall[:, None]
    side = np.cross(y, np.eye(3)[np.argmin(abs(y).mean(0))])
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    # Com o giro próprio da lata, um dedo encostado fica parado nela mesmo quando ela roda.
    world_turn = np.array([R[i] @ np.asarray(turns[i], float) if turns[i] is not None else np.eye(3) for i in range(n)])
    x = world_turn[:, :, 0] - y * np.einsum("ij,ij->i", world_turn[:, :, 0], y)[:, None]
    good = np.linalg.norm(x, axis=1) > .3
    x = np.where(good[:, None], x, side)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    radius = float(np.hypot(*(points[:size] - points[:size].mean(0))[:, [0, 2]].T).max())
    centre = rings.mean(1)
    carried = geometry.get("transporte")
    if carried:
        k = np.arange(n)
        hold = np.clip(np.minimum(k - carried["sai"] + 3, carried["volta"] + 3 - k) / 4, 0, 1)
    else:
        far = np.array([np.linalg.norm(centre[max(0, i - 5):i + 6] - centre[i], axis=1).max() for i in range(n)])
        hold = gaussian_filter1d((far > .5 * radius).astype(float), 1.5)
    return dict(B=np.stack([x, y, np.cross(x, y)], 2), O=centre, radius=radius, half=float(np.median(tall)) / 2, hold=hold)


def _spread(ids, known, wrist, pose, joints, world, at):
    """Quadros não lidos entre dois lidos: giro pelo arco, dobra e posição em linha reta no mundo."""
    from scipy.spatial.transform import Slerp
    if len(known) == len(ids):
        return wrist, pose, joints
    C, R = (np.asarray(world[k], float) for k in ("origem_camera", "rotacao_camera"))
    t = np.clip(ids, known[0], known[-1])
    turn = np.einsum("nij,njk->nik", R[known], wrist)
    turn = np.einsum("nji,njk->nik", R[ids], Slerp(known, Rotation.from_matrix(turn))(t).as_matrix())
    place = np.einsum("nij,nkj->nki", R[known], joints) + C[known][:, None]
    line = lambda x: np.stack([np.interp(t, known, c) for c in x.reshape(len(known), -1).T], 1).reshape(len(ids), *x.shape[1:])
    place = np.einsum("nji,nkj->nki", R[ids], line(place) - C[ids][:, None])
    return turn, line(pose), place


def _tracks(data, key, masks, scale):
    """As juntas 2D que caem neste recorte: {quadro: (rastreio, posição, 21 x 2)}."""
    out = {}
    for name, a in data["areas"].items():
        if a.get("tipo") != "mao" or np.ndim(a.get("pontos2d")) != 3:
            continue
        for j, (p, state) in enumerate(zip(a["pontos2d"], a["estado"])):
            i = j + (a.get("inicio") or 0)
            p = np.asarray(p, float)
            if state in LOST or i not in masks or p.shape != (21, 2) or not np.isfinite(p).all():
                continue
            m = masks[i]
            x, y = np.clip((p * scale).astype(int), 0, [m.shape[1] - 1, m.shape[0] - 1]).T
            share = float((cv2.dilate(m, np.ones((5, 5), np.uint8))[y, x] > 0).mean())
            if share >= .4 and (i not in out or share > out[i][3]):
                out[i] = name, j, p, share
    return out


def _runs(ids, shots):
    start = 0
    for k in range(1, len(ids) + 1):
        if k == len(ids) or ids[k] - ids[k - 1] > 4 or shots[ids[k]] != shots[ids[k - 1]]:
            yield ids[start:k]
            start = k


def _needed(ids, seen, size, step):
    """Um quadro a cada step, e todos onde a mão não vai em linha reta de um lido ao outro."""
    pick = set(range(0, len(ids), step)) | {len(ids) - 1}
    for k in range(1, len(ids) - 1):
        a, b = max(j for j in pick if j <= k), min(j for j in pick if j >= k)
        i, a, b = (seen.get(int(ids[j])) for j in (k, a, b))
        if i is None or (a is None or b is None or np.median(np.linalg.norm((a + b) / 2 - i, axis=1)) > .07 * size[k]):
            pick.add(k)
    return np.array(sorted(pick))


def prepare(data, cache, video, step=2, log=print):
    """Leitura dos dedos de cada mão recortada. Não altera o resultado; pode rodar enquanto a lata é resolvida."""
    from areas_rest import _area, _Views
    world = data.get("mundo") or {}
    if not cache or not video or not world.get("rotacao_camera"):
        return []
    try:
        views = _Views(data, cache)
    except (OSError, ValueError, KeyError):
        return []
    n, shots, jobs = len(world["origem_camera"]), world["tomada"], []
    for key, a in data["areas"].items():
        if a.get("nome") not in HANDS or key not in views.bits or not a.get("malha_parcial"):
            continue
        bits = views.bits[key][0]
        masks = {int(i): views.mask(key, int(i)) for i in np.flatnonzero(bits.any(1)) if i < n and i < len(a["malha_parcial"])}
        masks = {i: m for i, m in masks.items() if _area(m) > 40}
        if len(masks) < 8:
            continue
        scale = next(iter(masks.values())).shape[1] / data["tamanho"][0]
        tracks = _tracks(data, key, masks, scale)
        for ids in _runs(sorted(masks), shots):
            ids = np.arange(ids[0], ids[-1] + 1)
            seen = _sound({i: tracks[i][2] for i in ids if i in tracks}, masks, scale)
            if len(seen) < 6:
                continue
            # Longe das juntas vistas não há o que ler com segurança; o mínimo vale para o trecho que será lido.
            ids = np.array([i for i in ids if min(seen) - 10 <= i <= max(seen) + 10])
            if len(seen) < .4 * len(ids):
                continue
            box = _boxes(seen, masks, scale, ids, data["tamanho"])
            if box is None:
                continue
            pick = _needed(ids, seen, box[:, 2] / 1.9, step)
            rows = [[int(ids[k]), *box[k], float(world["focal_px"][ids[k]])] for k in pick]
            try:
                z = read(video, int(data.get("primeiro_quadro") or 0), rows, [seen.get(int(ids[k])) for k in pick], cache, log)
            except (OSError, RuntimeError, ValueError, KeyError) as error:
                data.setdefault("avisos", []).append("Pose dos dedos indisponível · " + type(error).__name__)
                return jobs
            if z is not None:
                jobs.append(dict(area=key, ids=ids, box=box, z=z, masks=masks, scale=scale, tracks=tracks, seen=set(seen), views=views))
    return jobs


def _ends(ids, seen, masks, uv, faces):
    """Trecho que vale: nas pontas sem juntas vistas, sai o quadro em que a mão estimada não cobre metade do recorte."""
    def loose(k):
        i = int(ids[k])
        if i in seen or i not in masks:
            return i not in seen
        drawn = np.zeros(masks[i].shape, np.uint8)
        for tri in uv[k][np.array(faces)].round().astype(np.int32):
            cv2.fillConvexPoly(drawn, tri, 1)
        return (drawn & (masks[i] > 0)).sum() < .5 * (masks[i] > 0).sum()
    a, b = 0, len(ids)
    while a < b and loose(a):
        a += 1
    while b > a and loose(b - 1):
        b -= 1
    return a, b


def _forearms(data, job, skin, faces, cuff, f, centre):
    """Onde o braço ficou sem superfície, ela é o recorte dele menos a mão ajustada, na profundidade do punho."""
    from areas import partial_sheet
    from areas_skin import scale as preview
    views, shots, native = job["views"], data["mundo"]["tomada"], data["focal_px"]
    for key, area in data["areas"].items():
        if area.get("nome") != "arm" or not area.get("malha_parcial") or key not in views.bits:
            continue
        for k, i in enumerate(map(int, job["ids"])):
            if i >= len(area["malha_parcial"]) or i not in job["masks"] or not views.bits[key][0][i].any():
                continue
            arm, hand = views.mask(key, i).astype(np.uint8), np.zeros_like(job["masks"][i], np.uint8)
            if arm.shape != hand.shape:
                continue
            uv = (skin[k][:, :2] / skin[k][:, 2:] * f[i] + centre) * job["scale"]
            for tri in uv[np.array(faces)].round().astype(np.int32):
                cv2.fillConvexPoly(hand, tri, 1)
            if (arm & hand).sum() < .3 * hand.sum():
                continue
            rest = cv2.morphologyEx(arm & (cv2.dilate(hand, np.ones((5, 5), np.uint8)) == 0).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
            count, label, stats, _ = cv2.connectedComponentsWithStats(rest)
            wrist = uv[cuff].mean(0)
            reach = np.ptp(uv, axis=0).max()
            gaps = {}
            for c in range(1, count):
                y, x = np.nonzero(label == c)
                if len(x) > .02 * reach ** 2:
                    gaps[c] = np.hypot(x - wrist[0], y - wrist[1]).min()
            edge = (np.minimum(wrist, np.array(arm.shape[::-1]) - wrist) < .04 * np.array(arm.shape[::-1])).any()
            if area["malha_parcial"][i] and not edge:
                continue
            if edge:
                region = arm  # punho na borda: a direção vem dos quadros vizinhos (areas_forearm)
            elif gaps and min(gaps.values()) <= .35 * reach:
                region = label == min(gaps, key=gaps.get)
            else:
                continue
            depth = float(skin[k][cuff, 2].mean()) * native / f[i] / preview(area, i, shots[i])
            sheet = partial_sheet(region, data["tamanho"], native, depth, centre)
            if sheet:
                area["malha_parcial"][i] = sheet


def refine_hands(data, jobs, path, log=print, *, rods=False):
    """Resolve cada sequência e grava a malha da mão e as 21 juntas; o que foi medido fica em pontos3d_lidos."""
    from areas_skin import reject_duplicate_feet, scale as preview, template
    if not jobs:
        return
    import torch
    world, native = data["mundo"], data["focal_px"]
    size, centre = np.asarray(data["tamanho"], float), np.asarray(data["tamanho"], float) / 2
    _, parts = template(Path(path))
    if not rods:reject_duplicate_feet(list(data["areas"].values()), native, centre)
    C, R, f = (np.asarray(world[k], float) for k in ("origem_camera", "rotacao_camera", "focal_px"))
    cans = {k: c for k, a in data["areas"].items() if a.get("tipo") == "objeto" and ((a.get("geometria") or {}).get("metodo")=="haste_cilindrica")==rods and (c := _path(a, world, native))}
    for job in jobs:
        ids, z, masks, scale, tracks = (job[k] for k in ("ids", "z", "masks", "scale", "tracks"))
        views, area = job["views"], data["areas"][job["area"]]
        if rods and (area.get("mao_ajustada") or {}).get("objeto"):continue
        left = bool(z["linhas"][0, 5])
        mould = Mould(z, parts, left)
        wrist, pose = angles(z, mould)
        wrist, pose, joints = _spread(ids, z["linhas"][:, 0].astype(int), wrist, pose, z["juntas"].astype(float), world, None)
        shape = next(iter(masks.values())).shape
        # A lata da mão é a que mais encosta no recorte dela enquanto se move.
        wide = {i: cv2.dilate(masks[i], np.ones((9, 9), np.uint8)) for i in ids if i in masks}
        meet = {}
        for k in cans:
            if k in views.bits:
                bits = views.bits[k][0]
                meet[k] = np.array([i in wide and i < len(bits) and bits[i].any() and int((views.mask(k, i) & wide[i]).sum()) > 25 for i in ids])
        if rods:
            meet={k:v for k,v in meet.items() if np.count_nonzero(v & (cans[k]["hold"][ids]>.5))>=5}
        best = max(meet, key=lambda k: (meet[k] * cans[k]["hold"][ids]).sum() + .01 * meet[k].sum(), default=None)
        can, objects = None, {}
        if best is not None and meet[best].any():
            c = cans[best]
            # Pequenas falhas do recorte não soltam a lata.
            touch = np.clip(gaussian_filter1d(meet[best].astype(float), 3, mode="nearest") * 2, 0, 1)
            touch[touch < .3] = 0
            if rods:
                touch*=np.array([i in masks and i<len(views.bits[best][0]) and views.bits[best][0][i].any() for i in ids])
            can = dict(B=torch.tensor(c["B"][ids], dtype=torch.float32), O=torch.tensor(c["O"][ids], dtype=torch.float32),
                       radius=c["radius"], half=c["half"])
            if rods:can["rod"]=True
            objects = {i: views.mask(best, i) for i in ids if i < len(views.bits[best][0]) and views.bits[best][0][i].any()}
        if rods and (can is None or np.count_nonzero(c["hold"][ids]*touch>.5)<5):continue
        uv = joints[..., :2] / joints[..., 2:] * f[ids][:, None, None] + centre
        seen = np.full((len(ids), 23), .12)
        for k, i in enumerate(ids):
            if i in masks:
                q = np.clip((uv[k] * scale).astype(int), 0, [shape[1] - 1, shape[0] - 1])
                seen[k] = np.where(cv2.dilate(masks[i], np.ones((5, 5), np.uint8))[q[:, 1], q[:, 0]] > 0, 1, .12)
        solver = Solver(mould, wrist, pose, joints[:, 0], dict(C=C[ids], R=R[ids], f=f[ids], c=centre),
                        _regions(masks, lambda i, s: views.front(job["area"], i, s), objects, ids, scale, size, torch, job["box"]), can)
        solver.points0, solver.seen = solver.T(joints), solver.T(seen)
        solver.hold = solver.T(c["hold"][ids] * touch if can else np.zeros(len(ids)))
        solver.trust = solver.T([1. if i in job["seen"] else .5 if (seen[k] == 1).mean() > .85 else .12 for k, i in enumerate(ids)])
        if can is None or not bool((solver.hold > .5).any()):
            # Sem objeto na mão, a distância da cena vem da superfície medida.
            surface = [np.median(np.asarray(s["vertices"], float)[:, 2]) * preview(area, int(i), world["tomada"][i]) * f[i] / native / np.median(joints[k][:, 2])
                       for k, i in enumerate(ids) if (s := area["malha_parcial"][i]) and not s.get("mhr")]
            solver.resize(float(np.clip(np.median(surface), .5, 2.)) if surface else 1.)
        _, _, p, skin = solver.run()

        uv2 = p[..., :2] / p[..., 2:] * f[ids][:, None, None] + centre
        known = np.array([i in tracks for i in ids])
        guide = np.array([tracks[i][2] for i in ids if i in tracks])
        miss = np.median(np.linalg.norm(uv2[known][:, np.array(POINTS) - 42] - guide, axis=2), axis=1) / np.ptp(guide, axis=1).max(1)
        if not np.isfinite(skin).all() or skin[..., 2].min() <= 0 or np.median(miss) > .2:
            continue
        a, b = _ends(ids, job["seen"], masks, (skin[..., :2] / skin[..., 2:] * f[ids][:, None, None] + centre) * scale, mould.faces)
        if rods:
            held=np.flatnonzero(solver.hold.numpy()>.5)
            if b<=a or not np.any((held>=a)&(held<b)):continue
            # Keep the original mesh and skeleton away from the grip.
            blend=np.clip(1-np.min(abs(np.arange(len(ids))[:,None]-held),axis=1)/12,0,1)
            blend=blend**2*(3-2*blend)
        for k, i in enumerate(ids):
            if rods and blend[k]<=0:continue
            if not a <= k < b:
                continue
            sample = area["malha_parcial"][i]
            stretch = np.array([1, 1, native / f[i]])
            if not sample and i in masks and area["estado"][i] not in LOST:
                sample = area["malha_parcial"][i] = {}
            if sample is not None:
                if rods and blend[k]<1:
                    prior=np.asarray(sample.get("vertices"),float)
                    if prior.shape!=skin[k].shape:continue
                    skin[k]=skin[k]*blend[k]+prior*preview(area,int(i),world["tomada"][i])/stretch*(1-blend[k])
                sample.update(vertices=(skin[k] * stretch / preview(area, int(i), world["tomada"][i])).round(7).tolist(),
                              faces=mould.faces, mhr="ajustada", origem="sequencia_ajustada",
                              contato_estimado=int(can is not None and bool(solver.hold[k] > .5)))
                sample.pop("vertices_previstos", None)
            if i in tracks:
                track, j = data["areas"][tracks[i][0]], tracks[i][1]
                fixed = next((r["fator"] for r in track.get("ajuste_cenario") or [] if r["tomada"] == world["tomada"][i] and r["aplicado"]), 1.)
                if "pontos3d_lidos" not in track:
                    track["pontos3d_lidos"] = [q for q in track["pontos3d"]]
                    track["ajustada"] = [False] * len(track["pontos3d"])
                chain = p[k][np.array(POINTS) - 42]
                if rods and blend[k]<1:
                    chain=chain*blend[k]+np.asarray(track["pontos3d"][j])*fixed/stretch*(1-blend[k])
                track["pontos3d"][j] = (chain * stretch / fixed).round(6).tolist()
                track["ajustada"][j] = True
                track.pop("escala_juntas", None)
                if j < len(track.get("escala_previa") or []):
                    track["escala_previa"][j] = 1.
                live = (track.get("mundo") or {}).get("pontos3d")
                if live and j < len(live):
                    live[j] = (chain @ R[i].T + C[i]).round(6).tolist()
        area["mao_ajustada"] = dict(lado="esquerda" if left else "direita", tamanho=round(solver.scale * mould.size, 4), objeto=best if can else None,
                                    juntas_na_imagem=round(float(np.median(miss)), 4), quadros=[int(ids[a]), int(ids[b - 1])])
        if rods:
            area["mao_ajustada"]["contato_haste"]=[int(ids[k]) for k in held if a<=k<b]
            a=max(a,int(held[0]));b=min(b,int(held[-1])+1)
        _forearms(data, {**job, "ids": ids[a:b]}, skin[a:b], mould.faces, parts["_seam"][0], f, centre)
        log(f"Mão {job['area']}: {b - a} quadros, {area['mao_ajustada']}")


def together(data, cache, video, log=print):
    """Primeiro a lata, depois a mão que a segura. A leitura dos dedos (placa de vídeo) corre junto com a lata (processador)."""
    from concurrent.futures import ThreadPoolExecutor
    from areas_carry import refine_carried_cans
    from areas_sensor import MODELS
    with ThreadPoolExecutor(1) as pool:
        reading = pool.submit(prepare, data, cache, video, 2, log)
        refine_carried_cans(data, cache, video)
        try:
            jobs = reading.result()
        except Exception as error:  # a mão nunca derruba o resto do rastreio
            data.setdefault("avisos", []).append("Pose dos dedos indisponível · " + type(error).__name__)
            jobs = []
    try:
        refine_hands(data, jobs, MODELS / "sam3d-body-6bit" / "model.safetensors", log)
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, np.linalg.LinAlgError) as error:
        data.setdefault("avisos", []).append("Ajuste da mão indisponível · " + type(error).__name__)

    return jobs

def finish_rods(data,jobs):
    if not jobs or not any((a.get("geometria") or {}).get("metodo")=="haste_cilindrica" for a in data["areas"].values()):return
    from areas_sensor import MODELS
    from copy import deepcopy
    try:
        stage=dict(data,areas={k:deepcopy(a) if a.get("nome") in HANDS+("arm",) or a.get("tipo")=="mao" else a for k,a in data["areas"].items()})
        refine_hands(stage,jobs,MODELS/"sam3d-body-6bit"/"model.safetensors",rods=True)
        if any((v.get("mao_ajustada") or {}).get("contato_haste") for v in stage["areas"].values()):
            data["areas"].update(stage["areas"])
    except (OSError,RuntimeError,ValueError,KeyError,IndexError,TypeError,np.linalg.LinAlgError) as exc:
        data.setdefault("avisos",[]).append("Contato com haste indisponível · "+type(exc).__name__)

def _rod_path(area, world, focal, points):
    from areas_skin import scale
    n=len(world['tomada'])
    if (area.get('movimento')!='rigido' or area.get('manual') or area.get('travada') or area.get('inicio')
            or points.shape!=(96,3) or len(area.get('fases_movimento',[]))!=n
            or any(len(area.get(k,[]))!=n for k in ('R','t','estado'))):return None
    r=np.asarray(area['R'],float);t=np.asarray(area['t'],float)
    if r.shape!=(n,3,3) or t.shape!=(n,3) or not np.isfinite(t).all() or not np.isfinite(r).all():return None
    factor=np.array([scale(area,i,shot) for i,shot in enumerate(world['tomada'])])
    valid=(t[:,2]>0)&np.isin(area['estado'],['detectada','medida','estimada'])
    moving=valid & (np.array(area['fases_movimento'])=='movel')
    if moving.sum()<5 or not np.isfinite(points).all() or np.min(factor)<=0:return None
    if np.ptp(factor[moving])>1e-4:return None
    basis=np.asarray(world['rotacao_camera'])
    centre=t*factor[:,None];centre[:,2]*=np.asarray(world['focal_px'])/focal
    centre=np.einsum('nij,nj->ni',basis,centre)+world['origem_camera']
    half=np.ptp(points[:,1])*.5*factor[moving][0]
    radius=np.max(np.linalg.norm(points[:,[0,2]],axis=1))*factor[moving][0]
    if not half>2*radius>0:return None
    hold=np.zeros(n)
    for ids in _runs(np.flatnonzero(valid).tolist(),world['tomada']):
        ids=np.asarray(ids);hold[ids]=np.clip(gaussian_filter1d(moving[ids].astype(float),2)*1.6,0,1)
    hold[np.asarray(area['fases_movimento'])=='fixo']=0
    return dict(B=basis@r,O=centre,radius=radius,half=half,hold=hold,rod=True)

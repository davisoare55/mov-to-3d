"""Aprende a cena 4D com os próprios quadros do vídeo, na placa de vídeo.

Parte de gaussians postos sobre a profundidade e corrige posição, tamanho, giro, cor e
opacidade comparando cada imagem gerada com o quadro real. O cenário tem uma posição só.
O que se move ou muda (pessoa, objeto, folhas ao vento) usa gaussians de vida curta: cada
um tem um instante central, uma velocidade e uma duração, como em FreeTimeGS. Assim não é
preciso ligar o mesmo ponto do corpo do começo ao fim da tomada.
Quadros de conferência nunca entram na conta: são eles que medem a qualidade.
"""

import numpy as np

LAYERS = 40          # camadas por pixel que chegam a contar
STEP = .06         # passo de aprendizado da posição, em pixels de trabalho: vale igual com lente aberta ou com zoom longo
FAINT = .02          # abaixo disso o gaussian de vida curta não é desenhado


def device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


def tidy():
    """O PyTorch guarda cada tamanho de bloco já usado; aqui os tamanhos mudam a cada volta."""
    import torch
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def even(k, size=16384):
    """Completa a lista até um tamanho redondo: o MPS recompila a conta a cada tamanho novo.

    Devolve a lista e um peso, zero nas posições de enchimento."""
    import torch
    n = max(1, -(-len(k) // size)) * size
    out = torch.zeros(n, dtype=torch.long, device=k.device)
    out[:len(k)] = k
    return out, (torch.arange(n, device=k.device) < len(k)).float()


def turn(q):
    import torch
    q = torch.nn.functional.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y), 2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                        2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], -1).reshape(*q.shape[:-1], 3, 3)


class Views:
    def __init__(self, cam, dev):
        import torch
        put = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev)
        self.R, self.C, self.f, self.c, self.w, self.h = put(cam.R), put(cam.C), put(cam.f), put(cam.c), cam.w, cam.h
        self.w_, self.u = torch.zeros(len(self.R), 3, device=dev), torch.zeros(len(self.R), 3, device=dev)

    def pose(self, t):
        """Câmera do quadro t já com a correção aprendida (giro pequeno à direita, deslocamento no mundo)."""
        import torch
        half = self.w_[t] / 2
        return self.R[t] @ turn(torch.cat([torch.ones_like(half[:1]), half])), self.C[t] + self.u[t]


def draw(view, t, xyz, M, scale, color, alpha, weight=False):
    """Imagem e cobertura diferenciáveis, com os mesmos cortes do visor do Studio."""
    import torch
    if xyz.device.type != "mps":
        return draw_slow(view, t, xyz, M, scale, color, alpha)
    from areas_raster import paint, tiles_of
    W, H = view.w, view.h
    R, C = view.pose(t)
    q = (xyz - C) @ R
    with torch.no_grad():
        z = q[:, 2]
        uv = q[:, :2] / z.clamp_min(1e-4)[:, None] * view.f[t] + view.c
        k = torch.nonzero((z > .02) & (alpha > .005) & (uv > -32).all(1) & (uv[:, 0] < W + 32) & (uv[:, 1] < H + 32)).ravel()
        k = k[torch.argsort(z[k])]          # da frente para o fundo
        real = len(k)
        k, on = even(k)
    q, M, scale, color, alpha = (x.index_select(0, k) for x in (q, M, scale, color, alpha))   # index_select: volta muito mais rápida que x[k]
    z = q[:, 2] * on + (1 - on)
    uv = q[:, :2] / z[:, None] * view.f[t] + view.c
    A = (R.T @ M) * scale[:, None]
    A = (view.f[t] / z)[:, None, None] * (A[:, :2] - (q[:, :2] / z[:, None])[:, :, None] * A[:, 2:])
    a, b, d = (A[:, 0]**2).sum(1) + .12, (A[:, 0]*A[:, 1]).sum(1), (A[:, 1]**2).sum(1) + .12
    det = a*d - b*b
    with torch.no_grad():
        tiles = tiles_of(uv[:real], a[:real], d[:real], W, H)
    G = torch.stack([uv[:, 0], uv[:, 1], d/det, -b/det, a/det, alpha], 1)
    if weight:
        from areas_raster import weigh
        return torch.zeros(len(xyz), device=xyz.device).index_add(0, k[:real], weigh(G, color, tiles, W, H)[:real])
    out = paint(G, color, tiles, W, H)
    return out[..., :3], out[..., 3]


def draw_slow(view, t, xyz, M, scale, color, alpha):
    """Imagem e cobertura diferenciáveis. Mesma conta de areas_gaussians.render."""
    import torch
    dev, W, H = xyz.device, view.w, view.h
    R, C = view.pose(t)
    q = (xyz - C) @ R
    z = q[:, 2]
    uv = q[:, :2] / z.clamp_min(1e-4)[:, None] * view.f[t] + view.c
    with torch.no_grad():
        k = torch.nonzero((z > 1e-3) & (uv > -8).all(1) & (uv[:, 0] < W + 8) & (uv[:, 1] < H + 8)).ravel()
        k = k[torch.argsort(z[k])]          # da frente para o fundo
    q, z, uv = q[k], z[k], uv[k]
    g = view.f[t] / z
    A = (R.T @ M[k]) * scale[k][:, None]
    A = g[:, None, None] * (A[:, :2] - (q[:, :2] / z[:, None])[:, :, None] * A[:, 2:])
    a, b, d = (A[:, 0]**2).sum(1) + .12, (A[:, 0]*A[:, 1]).sum(1), (A[:, 1]**2).sum(1) + .12
    det = a*d - b*b
    with torch.no_grad():
        reach = torch.ceil(2.6 * torch.sqrt(torch.maximum(a, d))).clamp(1, 16)
        who, px, py = [], [], []
        base = torch.round(uv)
        lo = 0
        for r in (1, 2, 3, 4, 6, 9, 16):
            g = torch.nonzero((reach > lo) & (reach <= r)).ravel()
            lo = r
            if not len(g):
                continue
            s = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
            y, x = torch.meshgrid(s, s, indexing="ij")
            X, Y = base[g, 0, None] + x.ravel(), base[g, 1, None] + y.ravel()
            dx, dy = X - uv[g, 0, None], Y - uv[g, 1, None]
            e = (d[g, None]*dx*dx - 2*b[g, None]*dx*dy + a[g, None]*dy*dy) / det[g, None]
            keep = (alpha[k[g], None] * torch.exp(-.5*e) > .01) & (X >= 0) & (X < W) & (Y >= 0) & (Y < H)
            i, j = torch.nonzero(keep, as_tuple=True)
            who.append(g[i]); px.append(X[i, j]); py.append(Y[i, j])
        who, px, py = torch.cat(who), torch.cat(px), torch.cat(py)
        pix = (py*W + px).long()
        o = torch.argsort(pix * len(k) + who)
        who, px, py, pix = who[o], px[o], py[o], pix[o]
        count = torch.bincount(pix, minlength=W*H)
        rank = torch.arange(len(pix), device=dev) - (torch.cumsum(count, 0) - count)[pix]
        keep = rank < LAYERS
        who, px, py, pix, rank = who[keep], px[keep], py[keep], pix[keep], rank[keep]
    dx, dy = px - uv[who, 0], py - uv[who, 1]
    e = (d[who]*dx*dx - 2*b[who]*dx*dy + a[who]*dy*dy) / det[who]
    o = (alpha[k][who] * torch.exp(-.5*e)).clamp_max(.995)
    logs = torch.zeros(W*H*LAYERS, device=dev).index_put((pix*LAYERS + rank,), torch.log1p(-o)).reshape(-1, LAYERS)
    before = torch.cumsum(logs, 1) - logs
    weight = o * torch.exp(before.reshape(-1)[pix*LAYERS + rank])
    image = torch.zeros(W*H, 3, device=dev).index_add(0, pix, weight[:, None] * color[k][who])
    cover = torch.zeros(W*H, device=dev).index_add(0, pix, weight)
    return image.reshape(H, W, 3), cover.reshape(H, W)


def box(x):
    """Média 7x7 por soma acumulada (avg_pool2d dá gradiente errado no MPS do PyTorch 2.15; conv2d é 20 vezes mais lento)."""
    import torch
    for d in (2, 3):
        c = torch.cat([torch.zeros_like(x.narrow(d, 0, 1)), x.cumsum(d)], d)
        x = (c.narrow(d, 7, c.shape[d] - 7) - c.narrow(d, 0, c.shape[d] - 7)) / 7
    return x


def dssim(a, b):
    """1 - SSIM, com janela 7x7."""
    a, b = (x.permute(2, 0, 1)[:, None].contiguous() for x in (a, b))
    m = box
    ma, mb = m(a), m(b)
    va, vb, ab = m(a*a) - ma*ma, m(b*b) - mb*mb, m(a*b) - ma*mb
    return (1 - ((2*ma*mb + 1e-4)*(2*ab + 9e-4)) / ((ma*ma + mb*mb + 1e-4)*(va + vb + 9e-4))).mean() / 2


FIXED = ("xyz", "q", "s", "c", "o")
BRIEF = ("bxyz", "bv", "bq", "bs", "bc", "bo", "bl")


class Scene:
    """Cenário fixo e gaussians de vida curta, como parâmetros."""

    def __init__(self, static, brief, dev):
        import torch
        self.dev = dev
        self.p, self.born, self.label = {}, None, None
        rows = self.raw(static)
        self.p = {k: rows[k].requires_grad_() for k in FIXED}
        if brief is not None and len(brief["xyz"]):
            rows = self.raw(brief)
            self.p.update({"b" + k: rows[k].requires_grad_() for k in FIXED})
            self.p["bv"] = self.put(brief["v"]).requires_grad_()
            self.p["bl"] = self.put(np.log(brief["life"])).requires_grad_()
            self.born = self.put(brief["born"])
            self.label = torch.tensor(np.asarray(brief["label"]), device=dev)

    def put(self, a):
        import torch
        return torch.tensor(np.asarray(a), dtype=torch.float32, device=self.dev)

    def raw(self, a):
        import torch
        from areas_gaussians import quaternion
        logit = lambda v: torch.logit(self.put(np.clip(v, .02, .98)))
        return dict(xyz=self.put(a["xyz"]), q=self.put(quaternion(a["R"])), s=self.put(np.clip(a["scale"], 1e-6, None)).log(),
                    c=logit(a["color"]), o=logit(a["opacity"]))

    def fade(self, t):
        import torch
        return torch.exp(-.5 * ((t - self.born) / self.p["bl"].exp())**2)

    def at(self, t):
        import torch
        p = self.p
        out = [p["xyz"], turn(p["q"]), p["s"].exp(), torch.sigmoid(p["c"]), torch.sigmoid(p["o"])]
        if self.born is not None:
            with torch.no_grad():
                k = torch.nonzero(self.fade(t) * torch.sigmoid(p["bo"]) > FAINT).ravel()
                k, on = even(k)
            dt = t - self.born[k]
            xyz, v, q, s, c, o, life = (p[n].index_select(0, k) for n in BRIEF)
            fade = torch.exp(-.5 * (dt / life.exp())**2)
            more = [xyz + v * dt[:, None], turn(q), s.exp(), torch.sigmoid(c), torch.sigmoid(o) * fade * on]
            out = [torch.cat(v) for v in zip(out, more)]
        return out

    def arrays(self, cam):
        """Cena pronta para gravar. A folga de meio pixel do treino vira tamanho no mundo, para não abrir
        frestas quando o visor desenha em resolução maior."""
        import torch
        get = lambda x: x.detach().cpu().numpy().astype(np.float64)
        M, p, out = lambda q: get(turn(q)), self.p, {}
        pixel = np.full(len(p["xyz"]), np.inf)
        x = get(p["xyz"])
        for t in range(0, len(cam.R), 5):
            z = cam.to_camera(x, t)
            uv = z[:, :2] / np.maximum(z[:, 2:], 1e-6) * cam.f[t] + cam.c
            ok = (z[:, 2] > .02) & (uv > -8).all(1) & (uv < [cam.w + 8, cam.h + 8]).all(1)
            pixel[ok] = np.minimum(pixel[ok], z[ok, 2] / cam.f[t])
        pixel[np.isinf(pixel)] = 0
        out["fixed"] = dict(xyz=x, R=M(p["q"]), scale=np.exp(get(p["s"])), color=get(torch.sigmoid(p["c"])), opacity=get(torch.sigmoid(p["o"])), pixel=pixel)
        if self.born is not None:
            o = torch.argsort(self.born)
            r = {k: p["b" + k][o] for k in (*FIXED, "v", "l")}
            born, x = get(self.born[o]), get(r["xyz"])
            t = born.astype(int)
            z = np.einsum("ij,ij->i", x - cam.C[t], cam.R[t][:, :, 2])
            out["brief"] = dict(xyz=x, R=M(r["q"]), scale=np.exp(get(r["s"])), color=get(torch.sigmoid(r["c"])), opacity=get(torch.sigmoid(r["o"])),
                                pixel=np.maximum(z, 0) / cam.f[t], v=get(r["v"]), born=born, life=np.exp(get(r["l"])), label=get(self.label[o]))
        return out


class Learner:
    def __init__(self, cam, frames, static, brief, hold=(), rounds=1500, seed=3, longest=12.):
        import torch
        self.dev, self.cam, self.frames = device(), cam, frames
        self.view, self.scene = Views(cam, self.dev), Scene(static, brief, self.dev)
        self.near = float(np.median(np.linalg.norm(static["xyz"][:, None][::50] - cam.C[None, ::25], axis=2)))
        r = self.near
        self.rate = dict(xyz=STEP, q=2e-3, s=6e-3, c=2.5e-2, o=2.5e-2, bxyz=STEP, bv=STEP/10, bq=2e-3, bs=6e-3, bc=2.5e-2, bo=2.5e-2, bl=1e-2)
        self.opt = torch.optim.Adam([dict(params=[v], lr=self.rate[k], name=k) for k, v in self.scene.p.items()], eps=1e-15)
        wide = min(1., 200 / float(np.median(cam.f)))
        self.rate.update(cw=1e-4*wide, cu=4e-5*r*wide)
        self.view.w_.requires_grad_(), self.view.u.requires_grad_()
        self.eye = torch.optim.Adam([dict(params=[self.view.w_], lr=0, name="cw"), dict(params=[self.view.u], lr=0, name="cu")], eps=1e-15)
        self.real = torch.tensor(np.stack(frames), device=self.dev)
        self.ids = np.array([t for t in range(len(frames)) if t not in set(hold)])
        self.rng, self.order, self.it, self.rounds = np.random.default_rng(seed), [], 0, rounds
        self.top = {k: self.scene.p[k].detach().max() + .7 for k in ("s", "bs") if k in self.scene.p}
        self.longest = float(np.log(longest))
        if "bl" in self.scene.p:
            self.top["bl"] = self.longest
        self.grain()

    def grain(self):
        """Tamanho de um pixel no mundo, na distância de cada gaussian. O cenário usa a vista mais próxima dele."""
        import torch
        v, p = self.view, self.scene.p
        with torch.no_grad():
            x = p["xyz"]
            size = torch.full((len(x),), torch.inf, device=self.dev)
            for t in range(0, len(v.C), 5):
                q = (x - v.C[t]) @ v.R[t]
                uv = q[:, :2] / q[:, 2:].clamp_min(1e-6) * v.f[t] + v.c
                ok = (q[:, 2] > .02) & (uv > -8).all(1) & (uv[:, 0] < v.w + 8) & (uv[:, 1] < v.h + 8)
                size = torch.where(ok, torch.minimum(size, q[:, 2] / v.f[t]), size)
            some = torch.isfinite(size)
            size = torch.where(some, size, size[some].median() if some.any() else self.near / v.f.median())
            self.pixel = dict(xyz=size[:, None])
            if self.scene.born is not None:
                t = self.scene.born.long()
                z = ((p["bxyz"] - v.C[t]) * v.R[t][:, :, 2]).sum(1).clamp_min(.02)
                self.pixel["bxyz"] = self.pixel["bv"] = (z / v.f[t])[:, None]

    def step(self):
        import torch
        if not self.order:
            self.order = list(self.rng.permutation(self.ids))
        t, p = int(self.order.pop()), self.scene.p
        for g in self.opt.param_groups + self.eye.param_groups:
            g["lr"] = self.rate[g["name"]] * .05 ** (self.it / self.rounds)
        goal = self.real[t].float() / 255
        image, cover = draw(self.view, t, *self.scene.at(t))
        loss = .8 * (image - goal).abs().mean() + .2 * dssim(image, goal) + .02 * (1 - cover).mean() + self.steady(t)
        if hasattr(self,"anchors"):
            ref = self.anchors[t]
            R,C = self.view.pose(t)
            q = (ref[:,:3]-C)@R
            drift = q[:,:2]/q[:,2:].clamp_min(.02)*self.view.f[t]+self.view.c-ref[:,3:5]
            loss = loss + .002*((torch.sqrt(1+drift.square().sum(1))-1)*ref[:,5]).mean()
        self.opt.zero_grad(set_to_none=True)
        self.eye.zero_grad(set_to_none=True)
        loss.backward()
        old = {k: p[k].detach().clone() for k in self.pixel}
        self.opt.step()
        self.eye.step()
        with torch.no_grad():
            for k, v in old.items():
                p[k].copy_(v + (p[k] - v) * self.pixel[k])
            for k, v in self.top.items():
                p[k].clamp_(max=v)
        self.it += 1
        if self.it % 20 == 0:
            tidy()
        return loss

    def steady(self, t):
        """Câmera de mão não dá tranco de um quadro só: puxa de leve para a média dos vizinhos."""
        v = self.view
        if not 0 < t < len(v.C) - 1:
            return 0.
        C = v.C[t-1:t+2] + v.u[t-1:t+2]
        return .3 * (C[1] - (C[0] + C[2]) / 2).abs().mean() / self.near + 1e-3 * v.w_[t].abs().mean()

    def aim(self, ids, rounds=30):
        """Câmera dos quadros fora do treino; a cena não muda. rounds=0 usa só os vizinhos, sem olhar o quadro;
        depois disso, rounds>0 refina olhando para ele (tira da nota o erro de câmera, mas já é uma espiada)."""
        import torch
        v = self.view
        with torch.no_grad():
            for t in ids if not rounds else ():
                free = self.ids
                i = int(np.searchsorted(free, t))
                a, b = int(free[max(0, i - 1)]), int(free[min(i, len(free) - 1)])
                k = (t - a) / (b - a) if b > a else 0.
                v.u[t] = v.u[a] * (1 - k) + v.u[b] * k      # só a correção aprendida é emprestada dos vizinhos
                v.w_[t] = v.w_[a] * (1 - k) + v.w_[b] * k
        keep = v.w_, v.u
        for t in ids:
            w, u = keep[0][t].detach().clone().requires_grad_(), keep[1][t].detach().clone().requires_grad_()
            opt = torch.optim.Adam([dict(params=[w], lr=1e-3), dict(params=[u], lr=5e-4*self.near)])
            goal = self.real[t].float() / 255
            with torch.no_grad():
                still = [x.detach() for x in self.scene.at(t)]
            for i in range(rounds):
                v.w_, v.u = {t: w}, {t: u}
                image, _ = draw(v, t, *still)
                opt.zero_grad()
                (image - goal).abs().mean().backward()
                opt.step()
            v.w_, v.u = keep
            with torch.no_grad():
                v.w_[t], v.u[t] = w, u
            tidy()          # a cada quadro: sem isto a conferência gastava mais memória que o treino

    def swap(self, change):
        """Troca as linhas dos parâmetros e do Adam: change(nome, tensor, é_parâmetro) -> tensor novo."""
        p = self.scene.p
        for g in self.opt.param_groups:
            old, k = g["params"][0], g["name"]
            state = self.opt.state.pop(old, None)
            new = change(k, old.detach(), True).clone().requires_grad_()
            if state:
                for m in ("exp_avg", "exp_avg_sq"):
                    state[m] = change(k, state[m], False)
                self.opt.state[new] = state
            g["params"][0] = p[k] = new

    def spare(self, part):
        """Fica só com a parte dos gaussians que mais muda a imagem nos quadros de treino."""
        import torch
        if self.dev != "mps":
            return
        s, fixed = self.scene, len(self.scene.p["o"])
        total = torch.zeros(sum(self.count()), device=self.dev)
        with torch.no_grad():
            for t in map(int, self.ids):
                got = draw(self.view, t, *s.at(t), weight=True)
                total[:fixed] += got[:fixed]
                if s.born is not None:
                    k = torch.nonzero(s.fade(t) * torch.sigmoid(s.p["bo"]) > FAINT).ravel()
                    total[fixed + k] += got[fixed:fixed + len(k)]
        keep = torch.zeros(len(total), dtype=torch.bool, device=self.dev)
        keep[torch.argsort(total, descending=True)[:max(1, round(part * len(total)))]] = True
        self.prune(keep[:fixed], keep[fixed:])
        tidy()

    def prune(self, *chosen):
        import torch
        p = self.scene.p
        keep, live = torch.sigmoid(p["o"]) > .03, None
        if self.scene.born is not None:
            live = torch.sigmoid(p["bo"]) > .03
        if chosen:
            keep, live = chosen
        if self.scene.born is not None:
            self.scene.born, self.scene.label = self.scene.born[live], self.scene.label[live]
        self.swap(lambda k, v, _: v[live if k in BRIEF else keep])
        self.grain()

    def add(self, brief):
        """Acrescenta gaussians de vida curta."""
        import torch
        s = self.scene
        if not len(brief["born"]):
            return
        if s.born is None:                      # nada se movia no começo: a cena ainda não tinha vida curta
            fresh = Scene(brief, brief, self.dev)
            for k in BRIEF:
                s.p[k] = fresh.p[k]
                self.opt.add_param_group(dict(params=[s.p[k]], lr=self.rate[k], name=k))
            s.born, s.label = fresh.born, fresh.label
            self.top.update(bs=s.p["bs"].detach().max() + .7, bl=self.longest)
            self.grain()
            return
        rows = s.raw(brief)
        rows.update(v=s.put(brief["v"]), l=s.put(np.log(brief["life"])))
        self.swap(lambda k, v, real: v if k not in BRIEF else torch.cat([v, rows[k[1:]] if real else torch.zeros_like(rows[k[1:]])]))
        s.born = torch.cat([s.born, s.put(brief["born"])])
        s.label = torch.cat([s.label, torch.tensor(np.asarray(brief["label"]), device=self.dev)])
        self.grain()

    def fill(self, rows):
        """Soma gaussians fixos no fim da lista, já prontos, sem aprendizado."""
        import torch
        new = self.scene.raw(rows)
        self.swap(lambda k, v, real: v if k in BRIEF else torch.cat([v, new[k] if real else torch.zeros_like(new[k])]))

    def drop(self, many):
        """Tira os últimos `many` fixos."""
        self.swap(lambda k, v, _: v if k in BRIEF else v[:-many])

    def count(self):
        return len(self.scene.p["o"]), 0 if self.scene.born is None else len(self.scene.born)

    def errors(self, t):
        """Erro por pixel (média 5x5) e cobertura do quadro t."""
        import cv2
        import torch
        with torch.no_grad():
            image, cover = draw(self.view, t, *self.scene.at(t))
        tidy()
        e = np.abs(image.clamp(0, 1).cpu().numpy() - self.frames[t] / 255.).mean(2)
        return cv2.blur(e.astype(np.float32), (5, 5)), cover.cpu().numpy()


def seeds(cam, frames, t, depth, where, step, life, label, move=None):
    """Gaussians de vida curta sobre os pixels `where` (grade `step`) do quadro t."""
    from areas_gaussians import patches
    v, u = np.nonzero(where)
    ok = (v % step == step // 2) & (u % step == step // 2)
    uv = np.column_stack((u[ok], v[ok]))
    P, R, S, _ = patches(cam, t, uv.astype(float), depth, max(2, step))
    x, y = uv.T
    speed = np.zeros_like(P) if move is None else move(uv, P)
    n = len(P)
    return dict(xyz=P, R=R, scale=S, color=frames[t][y, x] / 255., opacity=np.full(n, .7), v=speed,
                born=np.full(n, float(t)), life=np.full(n, float(life)), label=label[y, x].astype(np.int64))


def merge(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def score(scene, view, frames, ids):
    import torch
    rows = []
    with torch.no_grad():
        for t in ids:
            image, cover = draw(view, t, *scene.at(t))
            goal = torch.tensor(frames[t], device=image.device).float() / 255
            rows.append((t, round(float(-10*torch.log10(((image.clamp(0, 1) - goal)**2).mean())), 2), round(float((cover < .5).float().mean()), 4)))
    return rows

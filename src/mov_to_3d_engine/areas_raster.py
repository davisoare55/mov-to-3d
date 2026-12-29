"""Desenho rápido de gaussians, com gradiente.

A projeção fica no autograd do PyTorch; só a mistura das camadas em cada pixel é feita à mão:
em Metal na placa da Apple, em CUDA na NVIDIA (`areas_cuda`) e, em qualquer outra ou no
processador, pela mesma conta em blocos de ladrilhos com quantidade parecida de camadas. Cada pixel percorre a lista do seu ladrilho, da frente para o fundo. O caminho
de volta usa a soma já conhecida do pixel, por isso também é uma passada só.
Os cortes (potência até 4,6 e parada em 0,5% de transparência) são os do visor do Studio.
"""
import functools

TILE = 8

SOURCE = """
#include <metal_stdlib>
using namespace metal;

struct Hit { float o; float g; float2 d; };

static inline bool touch(device const float* G, uint i, float2 p, thread Hit& h) {
    device const float* k = G + 6*i;
    h.d = p - float2(k[0], k[1]);
    float e = k[2]*h.d.x*h.d.x + 2*k[3]*h.d.x*h.d.y + k[4]*h.d.y*h.d.y;
    if (!(e < 9.2f)) return false;
    h.g = exp(-0.5f*max(e, 0.0f));
    h.o = min(k[5]*h.g, 0.995f);
    return true;
}

kernel void paint(device const float* G [[buffer(0)]], device const float* color [[buffer(1)]],
                  device const int* first [[buffer(2)]], device const int* list [[buffer(3)]],
                  device float* out [[buffer(4)]], constant int& width [[buffer(5)]], constant int& tiles [[buffer(6)]],
                  uint id [[thread_position_in_grid]]) {
    int x = id % width, y = id / width, tile = (y/TILE)*tiles + x/TILE;
    float T = 1; float3 c = 0; Hit h;
    for (int j = first[tile]; j < first[tile+1] && T > 0.005f; j++) {
        uint i = list[j];
        if (!touch(G, i, float2(x, y), h)) continue;
        float w = h.o*T;
        c += w*float3(color[3*i], color[3*i+1], color[3*i+2]);
        T -= w;
    }
    out[4*id] = c.x; out[4*id+1] = c.y; out[4*id+2] = c.z; out[4*id+3] = 1 - T;
}

static inline void add(device atomic_float* a, uint k, float v) { atomic_fetch_add_explicit(a + k, v, memory_order_relaxed); }

kernel void learn(device const float* G [[buffer(0)]], device const float* color [[buffer(1)]],
                  device const int* first [[buffer(2)]], device const int* list [[buffer(3)]],
                  device const float* out [[buffer(4)]], device const float* pull [[buffer(5)]],
                  device atomic_float* dG [[buffer(6)]], device atomic_float* dcolor [[buffer(7)]],
                  constant int& width [[buffer(8)]], constant int& tiles [[buffer(9)]],
                  uint id [[thread_position_in_grid]]) {
    int x = id % width, y = id / width, tile = (y/TILE)*tiles + x/TILE;
    float4 g = float4(pull[4*id], pull[4*id+1], pull[4*id+2], pull[4*id+3]);
    float rest = dot(g, float4(out[4*id], out[4*id+1], out[4*id+2], out[4*id+3]));
    float T = 1; Hit h;
    for (int j = first[tile]; j < first[tile+1] && T > 0.005f; j++) {
        uint i = list[j];
        if (!touch(G, i, float2(x, y), h)) continue;
        float w = h.o*T, s = dot(g, float4(color[3*i], color[3*i+1], color[3*i+2], 1));
        rest -= w*s;
        float d = T*s - rest/(1 - h.o);
        add(dcolor, 3*i, w*g.x); add(dcolor, 3*i+1, w*g.y); add(dcolor, 3*i+2, w*g.z);
        if (h.o < 0.995f) {
            float e = -0.5f*h.o*d;
            device const float* k = G + 6*i;
            add(dG, 6*i, -2*e*(k[2]*h.d.x + k[3]*h.d.y));
            add(dG, 6*i+1, -2*e*(k[3]*h.d.x + k[4]*h.d.y));
            add(dG, 6*i+2, e*h.d.x*h.d.x);
            add(dG, 6*i+3, 2*e*h.d.x*h.d.y);
            add(dG, 6*i+4, e*h.d.y*h.d.y);
            add(dG, 6*i+5, h.g*d);
        }
        T -= w;
    }
}

// Adaptado de LichtFeld Studio (GPL-3.0-or-later), pop_scores.cu, commit 8912b3d: quanto a imagem muda sem cada gaussian.
kernel void weigh(device const float* G [[buffer(0)]], device const float* color [[buffer(1)]],
                  device const int* first [[buffer(2)]], device const int* list [[buffer(3)]],
                  device const float* out [[buffer(4)]], device atomic_float* score [[buffer(5)]],
                  constant int& width [[buffer(6)]], constant int& tiles [[buffer(7)]],
                  uint id [[thread_position_in_grid]]) {
    int x = id % width, y = id / width, tile = (y/TILE)*tiles + x/TILE;
    float3 rest = float3(out[4*id], out[4*id+1], out[4*id+2]);
    float T = 1; Hit h;
    for (int j = first[tile]; j < first[tile+1] && T > 0.005f; j++) {
        uint i = list[j];
        if (!touch(G, i, float2(x, y), h)) continue;
        float w = h.o*T;
        float3 c = float3(color[3*i], color[3*i+1], color[3*i+2]);
        rest -= w*c;
        T -= w;
        float3 d = w*(c - max(rest, 0.0f)/max(T, 0.005f));
        float hole = w*(1 - out[4*id+3])/max(T, 0.005f);     // o que abriria um buraco também conta, mesmo da cor do fundo
        add(score, i, dot(d, d) + hole*hole);
    }
}
"""


@functools.lru_cache(1)
def library():
    import torch
    return torch.mps.compile_shader(SOURCE.replace("TILE", str(TILE)))


def tiles_of(uv, a, d, w, h):
    """Lista de gaussians de cada ladrilho, na ordem em que chegaram (frente para o fundo)."""
    import torch
    dev, W, H = uv.device, -(-w // TILE), -(-h // TILE)
    rx, ry = (9.2*a).sqrt(), (9.2*d).sqrt()
    x0, x1 = ((uv[:, 0]-rx).ceil().clamp(0, w-1)/TILE).long(), ((uv[:, 0]+rx).floor().clamp(0, w-1)/TILE).long()
    y0, y1 = ((uv[:, 1]-ry).ceil().clamp(0, h-1)/TILE).long(), ((uv[:, 1]+ry).floor().clamp(0, h-1)/TILE).long()
    nx, n = x1-x0+1, (x1-x0+1)*(y1-y0+1)
    who = torch.repeat_interleave(torch.arange(len(n), device=dev), n)
    at = torch.arange(len(who), device=dev) - (torch.cumsum(n, 0) - n)[who]
    tile = (y0[who] + at // nx[who])*W + x0[who] + at % nx[who]
    order = torch.argsort(tile*len(n) + who)
    first = torch.zeros(W*H + 1, dtype=torch.long, device=dev)
    first[1:] = torch.cumsum(torch.bincount(tile, minlength=W*H), 0)
    return first.int(), who[order].int().contiguous(), W


BLOCK = 6_000_000     # contas por bloco fora do Metal


def layers(G, tiles, w, h):
    """Blocos de ladrilhos: (pixels, quais, usados, o, g, dx, dy, T), camadas da frente para o fundo no eixo 1."""
    import torch
    first, who, W = tiles[0].long(), tiles[1].long(), tiles[2]
    count = first[1:] - first[:-1]
    order = torch.argsort(count, descending=True)
    size = count[order].tolist()
    s = torch.arange(TILE, device=G.device)
    ty, tx = (v.ravel() for v in torch.meshgrid(s, s, indexing="ij"))
    lo = 0
    while lo < len(size) and size[lo]:
        many = min(max(1, BLOCK // (size[lo] * TILE * TILE)), len(size) - lo)
        while not size[lo + many - 1]:
            many -= 1
        t = order[lo:lo + many]
        lo += many
        row = torch.arange(int(count[t[0]]), device=G.device)
        real = row < count[t, None]
        k = who[(first[t, None] + row).clamp_max(len(who) - 1)]
        x, y = (t % W)[:, None] * TILE + tx, (t // W)[:, None] * TILE + ty
        inside = (x < w) & (y < h)
        g = G[k]
        dx, dy = x[:, None] - g[..., 0, None], y[:, None] - g[..., 1, None]
        e = g[..., 2, None]*dx*dx + 2*g[..., 3, None]*dx*dy + g[..., 4, None]*dy*dy
        bell = torch.exp(-.5 * e.clamp_min(0))
        o = torch.where((e < 9.2) & real[..., None], (g[..., 5, None] * bell).clamp_max(.995), 0.)
        T = torch.cumprod(1 - o, 1)
        T = torch.cat([torch.ones_like(T[:, :1]), T[:, :-1]], 1)
        on = (T > .005) & (o != 0)
        yield (y * w + x)[inside], inside, k, on, torch.where(on, o, 0.), bell, dx, dy, T


def paint_any(G, color, tiles, w, h):
    import torch
    out = torch.zeros(h * w, 4, device=G.device)
    for at, inside, k, on, o, bell, dx, dy, T in layers(G, tiles, w, h):
        a = o * T
        rgb = torch.einsum("nlp,nlc->npc", a, color[k])
        out[at] = torch.cat([rgb, a.sum(1)[..., None]], -1)[inside]
    return out.reshape(h, w, 4)


def learn_any(G, color, tiles, out, pull, w, h):
    """Volta do desenho: a mesma passada única do Metal, com somas acumuladas no lugar do laço."""
    import torch
    dG, dc = torch.zeros_like(G), torch.zeros_like(color)
    out, pull = out.reshape(-1, 4), pull.reshape(-1, 4)
    for at, inside, k, on, o, bell, dx, dy, T in layers(G, tiles, w, h):
        g, total = torch.zeros(*inside.shape, 4, device=G.device), torch.zeros(inside.shape, device=G.device)
        g[inside] = pull[at]
        total[inside] = (pull[at] * out[at]).sum(-1)
        a = o * T * inside[:, None]
        s = torch.einsum("npc,nlc->nlp", g[..., :3], color[k]) + g[:, None, :, 3]
        rest = total[:, None] - torch.cumsum(a * s, 1)
        d = torch.where(on & inside[:, None], T * s - rest / (1 - o), 0.)
        dc.index_add_(0, k.ravel(), torch.einsum("nlp,npc->nlc", a, g[..., :3]).reshape(-1, 3))
        d = torch.where(o < .995, d, 0.)
        e = -.5 * o * d
        q = G[k]
        parts = [-2*e*(q[..., 2, None]*dx + q[..., 3, None]*dy), -2*e*(q[..., 3, None]*dx + q[..., 4, None]*dy),
                 e*dx*dx, 2*e*dx*dy, e*dy*dy, bell*d]
        dG.index_add_(0, k.ravel(), torch.stack([p.sum(-1) for p in parts], -1).reshape(-1, 6))
    return dG, dc


def weigh_any(G, color, tiles, out, w, h):
    import torch
    score, out = torch.zeros(len(G), device=G.device), out.reshape(-1, 4)
    for at, inside, k, on, o, bell, dx, dy, T in layers(G, tiles, w, h):
        total = torch.zeros(*inside.shape, 4, device=G.device)
        total[inside] = out[at]
        a, c = o * T, color[k][:, :, None]
        rest = total[:, None, :, :3] - torch.cumsum(a[..., None] * c, 1)
        after = (T - a).clamp_min(.005)
        diff = a[..., None] * (c - rest.clamp_min(0) / after[..., None])
        hole = a * (1 - total[:, None, :, 3]) / after
        add = ((diff**2).sum(-1) + hole**2) * (on & inside[:, None])
        score.index_add_(0, k.ravel(), add.sum(-1).ravel())
    return score


def quick(G):
    """O programa próprio da NVIDIA, quando a placa é dela e ele passou na prova."""
    if G.device.type != "cuda":
        return None
    import areas_cuda
    return areas_cuda if areas_cuda.ready() else None


def paint(G, color, tiles, w, h):
    """G: x, y, inversa da covariância (xx, xy, yy), opacidade. Devolve (h, w, 4): BGR e cobertura."""
    import torch

    class Paint(torch.autograd.Function):
        @staticmethod
        def forward(ctx, G, color):
            if G.device.type == "mps":
                out = torch.empty(h, w, 4, device=G.device)
                library().paint(G, color, tiles[0], tiles[1], out, w, tiles[2], threads=(w*h,))
            else:
                fast = quick(G)
                out = fast.paint(G, color, tiles, w, h) if fast else paint_any(G, color, tiles, w, h)
            ctx.save_for_backward(G, color, out)
            return out

        @staticmethod
        def backward(ctx, pull):
            G, color, out = ctx.saved_tensors
            if G.device.type != "mps":
                fast = quick(G)
                return (fast.learn if fast else learn_any)(G, color, tiles, out, pull, w, h)
            dG, dc = torch.zeros_like(G), torch.zeros_like(color)
            library().learn(G, color, tiles[0], tiles[1], out, pull.contiguous(), dG, dc, w, tiles[2], threads=(w*h,))
            return dG, dc
    return Paint.apply(G.contiguous(), color.contiguous())


def weigh(G, color, tiles, w, h):
    """Soma, em todos os pixels, do quadrado da mudança que a retirada de cada gaussian causaria."""
    import torch
    with torch.no_grad():
        G, color = G.contiguous(), color.contiguous()
        if G.device.type != "mps":
            fast = quick(G)
            if fast:
                return fast.weigh(G, color, tiles, fast.paint(G, color, tiles, w, h), w, h)
            return weigh_any(G, color, tiles, paint_any(G, color, tiles, w, h), w, h)
        out, score = torch.empty(h, w, 4, device=G.device), torch.zeros(len(G), device=G.device)
        library().paint(G, color, tiles[0], tiles[1], out, w, tiles[2], threads=(w*h,))
        library().weigh(G, color, tiles[0], tiles[1], out, score, w, tiles[2], threads=(w*h,))
    return score

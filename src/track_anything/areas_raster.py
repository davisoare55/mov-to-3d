"""Desenho rápido de gaussians na placa de vídeo da Apple, com gradiente.

A projeção fica no autograd do PyTorch; só a mistura das camadas em cada pixel é feita
em Metal. Cada pixel percorre a lista do seu ladrilho, da frente para o fundo. O caminho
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


def paint(G, color, tiles, w, h):
    """G: x, y, inversa da covariância (xx, xy, yy), opacidade. Devolve (h, w, 4): BGR e cobertura."""
    import torch

    class Paint(torch.autograd.Function):
        @staticmethod
        def forward(ctx, G, color):
            out = torch.empty(h, w, 4, device=G.device)
            library().paint(G, color, tiles[0], tiles[1], out, w, tiles[2], threads=(w*h,))
            ctx.save_for_backward(G, color, out)
            return out

        @staticmethod
        def backward(ctx, pull):
            G, color, out = ctx.saved_tensors
            dG, dc = torch.zeros_like(G), torch.zeros_like(color)
            library().learn(G, color, tiles[0], tiles[1], out, pull.contiguous(), dG, dc, w, tiles[2], threads=(w*h,))
            return dG, dc
    return Paint.apply(G.contiguous(), color.contiguous())


def weigh(G, color, tiles, w, h):
    """Soma, em todos os pixels, do quadrado da mudança que a retirada de cada gaussian causaria."""
    import torch
    with torch.no_grad():
        G, color = G.contiguous(), color.contiguous()
        out, score = torch.empty(h, w, 4, device=G.device), torch.zeros(len(G), device=G.device)
        library().paint(G, color, tiles[0], tiles[1], out, w, tiles[2], threads=(w*h,))
        library().weigh(G, color, tiles[0], tiles[1], out, score, w, tiles[2], threads=(w*h,))
    return score

"""O desenho de `areas_raster` escrito para placas NVIDIA: a mesma conta do Metal, ladrilho por ladrilho.

Nada a instalar: o compilador (NVRTC) já vem com o PyTorch e o resto é do driver. Se faltar alguma peça,
ou se a placa não aceitar o programa, `ready` devolve falso e o desenho segue pelo caminho geral, em PyTorch.
"""
import ctypes
import functools
import sys
from pathlib import Path

SOURCE = """
struct Hit { float o, g, x, y; };

static __device__ __forceinline__ bool touch(const float* G, int i, float x, float y, Hit& h) {
    const float* k = G + 6*i;
    h.x = x - k[0]; h.y = y - k[1];
    float e = k[2]*h.x*h.x + 2*k[3]*h.x*h.y + k[4]*h.y*h.y;
    if (!(e < 9.2f)) return false;
    h.g = expf(-0.5f*fmaxf(e, 0.0f));
    h.o = fminf(k[5]*h.g, 0.995f);
    return true;
}

// um grupo de threads por ladrilho: todas leem a mesma lista
#define PIXEL \\
    int tile = blockIdx.x, x = (tile % tiles)*TILE + threadIdx.x % TILE, y = (tile / tiles)*TILE + threadIdx.x / TILE; \\
    if (x >= width || y >= height) return; \\
    int id = y*width + x; float T = 1; Hit h;
#define LAYERS \\
    for (int j = first[tile], end = first[tile+1]; j < end && T > 0.005f; j++) { \\
        int i = list[j]; \\
        if (!touch(G, i, x, y, h)) continue; \\
        const float* c = color + 3*i; float w = h.o*T;

extern "C" __global__ void paint(const float* G, const float* color, const int* first, const int* list,
                                 float* out, int width, int height, int tiles) {
    PIXEL
    float r = 0, g = 0, b = 0;
    LAYERS
        r += w*c[0]; g += w*c[1]; b += w*c[2];
        T -= w;
    }
    out[4*id] = r; out[4*id+1] = g; out[4*id+2] = b; out[4*id+3] = 1 - T;
}

extern "C" __global__ void learn(const float* G, const float* color, const int* first, const int* list,
                                 const float* out, const float* pull, float* dG, float* dcolor, int width, int height, int tiles) {
    PIXEL
    const float *g = pull + 4*id, *o = out + 4*id;
    float rest = g[0]*o[0] + g[1]*o[1] + g[2]*o[2] + g[3]*o[3];
    LAYERS
        float s = g[0]*c[0] + g[1]*c[1] + g[2]*c[2] + g[3];
        rest -= w*s;
        float d = T*s - rest/(1 - h.o);
        for (int n = 0; n < 3; n++) atomicAdd(dcolor + 3*i + n, w*g[n]);
        if (h.o < 0.995f) {
            float e = -0.5f*h.o*d;
            const float* k = G + 6*i; float* a = dG + 6*i;
            atomicAdd(a, -2*e*(k[2]*h.x + k[3]*h.y));
            atomicAdd(a + 1, -2*e*(k[3]*h.x + k[4]*h.y));
            atomicAdd(a + 2, e*h.x*h.x);
            atomicAdd(a + 3, 2*e*h.x*h.y);
            atomicAdd(a + 4, e*h.y*h.y);
            atomicAdd(a + 5, h.g*d);
        }
        T -= w;
    }
}

// Adaptado de LichtFeld Studio (GPL-3.0-or-later), pop_scores.cu, commit 8912b3d.
extern "C" __global__ void weigh(const float* G, const float* color, const int* first, const int* list,
                                 const float* out, float* score, int width, int height, int tiles) {
    PIXEL
    const float* o = out + 4*id;
    float r = o[0], g = o[1], b = o[2];
    LAYERS
        r -= w*c[0]; g -= w*c[1]; b -= w*c[2];
        T -= w;
        float under = fmaxf(T, 0.005f);
        float x0 = w*(c[0] - fmaxf(r, 0.0f)/under), x1 = w*(c[1] - fmaxf(g, 0.0f)/under), x2 = w*(c[2] - fmaxf(b, 0.0f)/under);
        float hole = w*(1 - o[3])/under;
        atomicAdd(score + i, x0*x0 + x1*x1 + x2*x2 + hole*hole);
    }
}
"""


def compiler():
    """A biblioteca NVRTC da mesma versão do PyTorch."""
    import torch
    major = torch.version.cuda.split(".")[0]
    name = f"nvrtc64_{major}0_0.dll" if sys.platform == "win32" else f"libnvrtc.so.{major}"
    own = Path(torch.__file__).parent
    for folder in (own / "lib", own.parent / "nvidia"):
        for file in folder.rglob(name):
            return ctypes.CDLL(str(file))
    return ctypes.CDLL(name)


def check(code, what):
    if code:
        raise RuntimeError(f"{what}: erro {code}")


@functools.lru_cache(1)
def library():
    """Os três programas, compilados para a placa em uso."""
    import torch
    from areas_raster import TILE
    torch.cuda.init()
    torch.zeros(1, device="cuda")           # garante o contexto da placa nesta thread
    rtc, driver = compiler(), ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
    p, size = ctypes.c_void_p(), ctypes.c_size_t()
    check(rtc.nvrtcCreateProgram(ctypes.byref(p), SOURCE.encode(), b"areas.cu", 0, None, None), "nvrtcCreateProgram")
    try:
        # direto para o chip desta placa: o formato intermediário (PTX) só abre em driver tão novo quanto o PyTorch
        chip = "--gpu-architecture=sm_%d%d" % torch.cuda.get_device_capability()
        options = (ctypes.c_char_p * 2)(f"-DTILE={TILE}".encode(), chip.encode())
        if rtc.nvrtcCompileProgram(p, len(options), options):
            rtc.nvrtcGetProgramLogSize(p, ctypes.byref(size))
            text = ctypes.create_string_buffer(size.value)
            rtc.nvrtcGetProgramLog(p, text)
            raise RuntimeError(text.value.decode(errors="replace"))
        check(rtc.nvrtcGetCUBINSize(p, ctypes.byref(size)), "nvrtcGetCUBINSize")
        code = ctypes.create_string_buffer(size.value)
        check(rtc.nvrtcGetCUBIN(p, code), "nvrtcGetCUBIN")
    finally:
        rtc.nvrtcDestroyProgram(ctypes.byref(p))
    module, found = ctypes.c_void_p(), {}
    check(driver.cuModuleLoadData(ctypes.byref(module), code), "cuModuleLoadData")
    for name in ("paint", "learn", "weigh"):
        found[name] = ctypes.c_void_p()
        check(driver.cuModuleGetFunction(ctypes.byref(found[name]), module, name.encode()), "cuModuleGetFunction")
    driver.cuLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 7 + [ctypes.c_void_p] * 3
    return driver, found


def run(name, tiles, *args):
    """Um grupo de threads por ladrilho. Tensores viram ponteiros; o resto, inteiros."""
    import torch
    from areas_raster import TILE
    driver, found = library()
    held = [ctypes.c_void_p(a.data_ptr()) if hasattr(a, "data_ptr") else ctypes.c_int(a) for a in args]
    pack = (ctypes.c_void_p * len(held))(*[ctypes.addressof(a) for a in held])
    check(driver.cuLaunchKernel(found[name], tiles, 1, 1, TILE * TILE, 1, 1, 0, torch.cuda.current_stream().cuda_stream, pack, None), name)


def paint(G, color, tiles, w, h):
    import torch
    out = torch.empty(h, w, 4, device=G.device)
    run("paint", len(tiles[0]) - 1, G, color, tiles[0], tiles[1], out, w, h, tiles[2])
    return out


def learn(G, color, tiles, out, pull, w, h):
    import torch
    dG, dc = torch.zeros_like(G), torch.zeros_like(color)
    run("learn", len(tiles[0]) - 1, G, color, tiles[0], tiles[1], out, pull.contiguous(), dG, dc, w, h, tiles[2])
    return dG, dc


def weigh(G, color, tiles, out, w, h):
    import torch
    score = torch.zeros(len(G), device=G.device)
    run("weigh", len(tiles[0]) - 1, G, color, tiles[0], tiles[1], out, score, w, h, tiles[2])
    return score


@functools.lru_cache(1)
def ready():
    """Só vale se compilar aqui e der a mesma imagem do caminho geral num desenho pequeno."""
    import torch
    if not torch.cuda.is_available() or not torch.version.cuda:         # AMD também responde como "cuda", mas sem estas peças
        return False
    try:
        from areas_raster import learn_any, paint_any, tiles_of
        rng = torch.Generator().manual_seed(0)
        u = torch.rand(300, 9, generator=rng).cuda()
        a, d = u[:, 2] * 30 + 1, u[:, 3] * 30 + 1
        b = (u[:, 4] - .5) * (a * d).sqrt()
        det = a * d - b * b
        G = torch.stack([u[:, 0] * 60, u[:, 1] * 44, d / det, -b / det, a / det, u[:, 5]], 1)
        color, tiles = u[:, 6:].contiguous(), tiles_of(G[:, :2], a, d, 60, 44)
        out = paint(G, color, tiles, 60, 44)
        good = [(out, paint_any(G, color, tiles, 60, 44))]
        good += zip(learn(G, color, tiles, out, out - .5, 60, 44), learn_any(G, color, tiles, out, out - .5, 60, 44))
        return all(float((x - y).abs().max()) <= 1e-3 * (1 + float(y.abs().max())) for x, y in good)
    except Exception as e:                  # qualquer falha aqui só tira a pressa, nunca o resultado
        print(f"Desenho rápido da placa indisponível, seguindo pelo caminho geral ({type(e).__name__}: {e})", file=sys.stderr, flush=True)
        return False

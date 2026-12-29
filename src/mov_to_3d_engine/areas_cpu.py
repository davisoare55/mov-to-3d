"""As redes MLX sem placa de vídeo. Pesos de 4 e 16 bits são rápidos na placa e muito lentos no processador comum:
aqui eles voltam a 32 bits, e a convolução vira multiplicação de matrizes, que usa todos os núcleos.
O resultado é o mesmo; na placa de vídeo nada muda.

Fora do Mac, o MLX também calcula exponencial, máximo e erf um número por vez, umas 300 vezes mais devagar do que
soma e multiplicação. `quick` refaz essas funções só com contas que ele faz em bloco."""
from concurrent.futures import ThreadPoolExecutor
import os
import sys

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map, tree_unflatten
import numpy as np

_conv, _spread = mx.conv2d, mx.conv_transpose2d


def active():
    return mx.default_device() == mx.Device(mx.cpu)


def conv2d(x, w, stride=1, padding=0, dilation=1, groups=1, **k):
    pair = lambda v: (v, v) if isinstance(v, int) else tuple(v)
    (sy, sx), (py, px) = pair(stride), pair(padding)
    if pair(dilation) != (1, 1) or groups != 1 or k:
        return _conv(x, w, stride, padding, dilation, groups, **k)
    if py or px:
        x = mx.pad(x, ((0, 0), (py, py), (px, px), (0, 0)))
    n, H, W, C = x.shape
    out, h, v, _ = w.shape
    rows, cols = (H - h) // sy + 1, (W - v) // sx + 1
    if h == v == sy == sx == 1:
        return (x.reshape(-1, C) @ w.reshape(out, C).T).reshape(n, H, W, out)
    x = mx.contiguous(x)
    steps = n, rows, cols, h, v, C
    patches = mx.as_strided(x, steps, (H * W * C, sy * W * C, sx * C, W * C, C, 1))
    return (patches.reshape(-1, h * v * C) @ w.reshape(out, -1).T).reshape(n, rows, cols, out)


def spread2d(x, w, stride=1, padding=0, *rest, **k):
    """Ampliação em que cada ponto pinta o seu próprio bloco, sem sobrepor o vizinho: é só uma multiplicação."""
    pair = lambda v: (v, v) if isinstance(v, int) else tuple(v)
    out, h, v, C = w.shape
    if pair(stride) != (h, v) or pair(padding) != (0, 0) or any(r not in (0, 1, (0, 0), (1, 1)) for r in (*rest, *k.values())) or x.shape[-1] != C:
        return _spread(x, w, stride, padding, *rest, **k)
    n, H, W, _ = x.shape
    y = (x.reshape(-1, C) @ w.reshape(-1, C).T).reshape(n, H, W, out, h, v)
    return y.transpose(0, 1, 4, 2, 5, 3).reshape(n, H * h, W * v, out)


def maximum(a, b, **k):
    return mx.where(mx.greater(a, b), a, b)


def minimum(a, b, **k):
    return mx.where(mx.less(a, b), a, b)


def clip(a, low=None, high=None, **k):
    a = a if low is None else maximum(a, low)
    return a if high is None else minimum(a, high)


def exp(x, **k):
    """2^inteiro direto nos bits e a parte que sobra por polinômio: erro relativo perto de 1e-7."""
    x = mx.array(x) if not isinstance(x, mx.array) else x
    if x.dtype != mx.float32:
        x = x.astype(mx.float32)
    x = mx.where(x > -87., mx.where(x < 88., x, 88.), -87.) * 1.4426950408889634
    n = mx.floor(x + .5)
    r = (x - n) * 0.6931471805599453
    y = (((((r / 720 + 1 / 120) * r + 1 / 24) * r + 1 / 6) * r + .5) * r + 1.) * r + 1.
    return y * mx.view((n.astype(mx.int32) + 127) << 23, mx.float32)


def top(x):
    """Maior valor da última dimensão, por metades."""
    while (n := x.shape[-1]) > 1:
        a, b = x[..., :n // 2], x[..., n // 2:2 * (n // 2)]
        y = mx.where(a > b, a, b)
        x = mx.concatenate([y, x[..., -1:]], -1) if n % 2 else y
    return x


def softmax(x, axis=None, **k):
    axes = tuple(range(x.ndim)) if axis is None else (axis,) if isinstance(axis, int) else tuple(axis)
    if len(axes) > 1:
        shape = x.shape
        if sorted(a % x.ndim for a in axes) != list(range(x.ndim)):
            return _softmax(x, axis, **k)
        return softmax(x.reshape(-1), -1).reshape(shape)
    y = mx.moveaxis(x, axes[0], -1)
    if y.size > 1 << 20:
        a = plain(y)
        out, rows = np.empty(a.shape, np.float32), a.reshape(-1, a.shape[-1])
        to, band = out.reshape(rows.shape), max(1, (1 << 20) // a.shape[-1])

        def piece(i):
            w = np.subtract(rows[i:i + band], rows[i:i + band].max(1, keepdims=True), out=to[i:i + band])
            np.exp(w, out=w)
            w /= w.sum(1, keepdims=True)
        share(piece, range(0, len(rows), band))
        return mx.moveaxis(mx.array(out), -1, axes[0]).astype(x.dtype)
    y = exp(y - top(y))
    return mx.moveaxis(y / mx.sum(y, -1, keepdims=True), -1, axes[0]).astype(x.dtype)


def sigmoid(x, **k):
    return 1 / (1 + exp(-x))


def erf(x, **k):
    """Aproximação 7.1.26 de Abramowitz e Stegun: erro absoluto até 1,5e-7."""
    a = mx.abs(x)
    t = 1 / (1 + .3275911 * a)
    y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - .284496736) * t + .254829592) * t * exp(-a * a)
    return mx.where(x < 0, -y, y)


def share(work, jobs):
    """Um núcleo por pedaço. As contas do numpy e do MLX soltam o Python enquanto trabalham."""
    with ThreadPoolExecutor(os.cpu_count() or 1) as pool:
        list(pool.map(work, jobs))


def plain(x):
    return np.array(mx.contiguous(x.astype(mx.float32)), copy=False)


def attention(q, k, v, *, scale, mask=None, **rest):
    """Em faixas, na mesma memória. Inteira, ela pede vários gigabytes de uma vez, e no Windows isso custa mais do que a conta."""
    if isinstance(mask, str) or rest or q.ndim != 4:
        return _attention(q, k, v, scale=scale, mask=mask, **rest)
    kind, times = q.dtype, q.shape[1] // k.shape[1]
    q, k, v = map(plain, (q, k, v))
    (B, H, N, _), M = q.shape, k.shape[2]
    if mask is not None:
        mask = np.array(mask if mask.dtype == mx.bool_ else mask.astype(mx.float32))
        mask = np.broadcast_to(mask, (B, H, N, M))
    out, band = np.empty((B, H, N, v.shape[-1]), np.float32), 512

    def head(at):
        b, h = at
        buffer, keys, values = np.empty((min(band, N), M), np.float32), k[b, h // times].T, v[b, h // times]
        for i in range(0, N, band):
            row = q[b, h, i:i + band] * np.float32(scale)
            w = buffer[:len(row)]
            np.matmul(row, keys, out=w)
            if mask is not None:
                m = mask[b, h, i:i + band]
                if m.dtype == bool:
                    w[~m] = -1e30
                else:
                    w += m
                    np.maximum(w, -1e30, out=w)
            w -= w.max(1, keepdims=True)
            np.exp(w, out=w)
            w /= w.sum(1, keepdims=True)
            np.matmul(w, values, out=out[b, h, i:i + band])
    share(head, [(b, h) for b in range(B) for h in range(H)])
    return mx.array(out).astype(kind)


def gelu(x):
    kind, a = x.dtype, plain(x)
    out, band = np.empty(a.size, np.float32), 1 << 16
    a = a.reshape(-1)

    def piece(i):
        z = a[i:i + band]
        u = np.abs(z) * np.float32(.7071067811865476)
        t = 1 / (1 + np.float32(.3275911) * u)
        y = np.full_like(t, 1.061405429)
        for c in (-1.453152027, 1.421413741, -.284496736, .254829592):
            y *= t
            y += np.float32(c)
        y *= t
        np.multiply(u, -u, out=u)
        y *= np.exp(u, out=u) * np.float32(.5)  # Metade do que falta para 1: a cauda da curva.
        out[i:i + band] = z * np.where(z < 0, y, 1 - y)
    share(piece, range(0, a.size, band))
    return mx.array(out.reshape(x.shape)).astype(kind)


def silu(x):
    kind, a = x.dtype, plain(x)
    out, band = np.empty(a.size, np.float32), 1 << 16
    a = a.reshape(-1)

    def piece(i):
        z = a[i:i + band]
        y = np.exp(np.minimum(-z, 80, out=out[i:i + band]), out=out[i:i + band])
        y += 1
        np.divide(z, y, out=y)
    share(piece, range(0, a.size, band))
    return mx.array(out.reshape(x.shape)).astype(kind)


def look(self, x, turn):
    """A atenção do codificador de imagem do SAM 3.1, que lá é escrita por extenso, pelo caminho em faixas."""
    from mlx_cv.models.sam3.real_vision import apply_rotary_pos_emb_2d
    B, H, W, _ = x.shape
    q, k, v = (f(x).reshape(B, H * W, self.num_attention_heads, self.head_dim).transpose(0, 2, 1, 3) for f in (self.q_proj, self.k_proj, self.v_proj))
    q, k = apply_rotary_pos_emb_2d(q, k, *turn)
    return self.o_proj(attention(q, k, v, scale=self.scaling).transpose(0, 2, 1, 3).reshape(B, H, W, -1))


_softmax, _attention = mx.softmax, mx.fast.scaled_dot_product_attention


def quick():
    for name, f in dict(maximum=maximum, minimum=minimum, clip=clip, exp=exp, softmax=softmax, sigmoid=sigmoid, erf=erf).items():
        setattr(mx, name, f)
    mx.fast.scaled_dot_product_attention = attention
    nn.gelu = sys.modules[nn.GELU.__module__].gelu = gelu
    nn.silu = sys.modules[nn.SiLU.__module__].silu = silu
    if seen := sys.modules.get("mlx_cv.models.sam3.real_vision"):
        seen.Sam3ViTRoPEAttention.__call__ = look


def loose(m):
    """Os pesos compactados de volta a 32 bits, uma faixa de linhas por núcleo."""
    if m.bits not in (4, 6, 8) or getattr(m, "mode", "affine") != "affine" or m.weight.ndim != 2:
        return mx.dequantize(m.weight, m.scales, m.get("biases"), m.group_size, m.bits, getattr(m, "mode", "affine"))
    raw, scale, low = np.array(m.weight).view(np.uint8), plain(m.scales)[..., None], plain(m.biases)[..., None]
    n, wide = len(raw), raw.shape[1] * 8 // m.bits
    out = np.empty((n, wide), np.float32)

    def piece(i):
        r = raw[i:i + 128]
        if m.bits == 8:
            v = r
        elif m.bits == 4:
            v = np.stack((r & 15, r >> 4), -1)
        else:
            a, b, c = (r[:, k::3] for k in range(3))
            v = np.stack((a & 63, a >> 6 | (b & 15) << 2, b >> 4 | (c & 3) << 4, c >> 2), -1)
        y = np.multiply(v.reshape(len(r), -1, m.group_size), scale[i:i + 128], out=out[i:i + 128].reshape(len(r), -1, m.group_size))
        y += low[i:i + 128]
    share(piece, range(0, n, 128))
    return mx.array(out)


def dense(model):
    """Desfaz a compactação e passa tudo para 32 bits."""
    if not active():
        return model
    swap = []
    for name, m in tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module):
        if isinstance(m, nn.QuantizedLinear):
            bias = "bias" in m
            new = nn.Linear(1, 1, bias)
            new.weight = loose(m)
            if bias:
                new.bias = m.bias
            swap.append((name, new))
    if swap:
        model.update_modules(tree_unflatten(swap))
    model.update(tree_map(lambda v: v.astype(mx.float32) if isinstance(v, mx.array) and mx.issubdtype(v.dtype, mx.floating) else v, model.parameters()))
    mx.conv2d, mx.conv_transpose2d = conv2d, spread2d
    if sys.platform != "darwin":
        quick()
    return model

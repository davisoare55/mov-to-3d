"""The Windows path without a graphics card must give the same numbers as the original operations."""
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / (".venv-sam31/Scripts/python.exe" if sys.platform == "win32" else ".venv-sam31/bin/python")
CODE = """
import sys; sys.path.insert(0, sys.argv[1])
import mlx.core as mx, mlx.nn as nn, numpy as np
mx.set_default_device(mx.cpu)
conv, spread = mx.conv2d, mx.conv_transpose2d
import areas_cpu
mx.random.seed(1)
same = lambda a, b: np.testing.assert_allclose(np.array(a), np.array(b), rtol=2e-4, atol=2e-4)
x = mx.random.normal((2, 13, 17, 6))
for h, w, s, p in ((1, 1, 1, 0), (3, 3, 1, 1), (3, 5, 2, (1, 2)), (4, 4, 4, 0), (2, 2, 1, 0)):
    k = mx.random.normal((5, h, w, 6)); same(areas_cpu.conv2d(x, k, s, p), conv(x, k, s, p))
k = mx.random.normal((4, 3, 3, 3)); y = x[..., :6]; k2 = mx.random.normal((6, 3, 3, 1))
same(areas_cpu.conv2d(y, k2, 1, 1, 1, 6), conv(y, k2, 1, 1, 1, 6))
for h, s, p in ((2, 2, 0), (4, 4, 0), (3, 2, 1), (3, 1, 0)):
    k = mx.random.normal((5, h, h, 6)); same(areas_cpu.spread2d(x, k, s, p), spread(x, k, s, p))
e = mx.random.normal((3, 7, 65)) * 8
for name in ("exp", "sigmoid", "erf"): same(getattr(areas_cpu, name)(e / 4), getattr(mx, name)(e / 4))
same(areas_cpu.softmax(e, -1), mx.softmax(e, -1)); same(areas_cpu.softmax(e, 1), mx.softmax(e, 1))
same(areas_cpu.clip(e, -1, 2), mx.clip(e, -1, 2)); same(areas_cpu.maximum(e, 0), mx.maximum(e, 0)); same(areas_cpu.minimum(e, 0), mx.minimum(e, 0))
q, u = mx.random.normal((2, 4, 9, 16)), mx.random.normal((2, 4, 11, 16)); full = mx.fast.scaled_dot_product_attention
for mask in (None, mx.random.normal((9, 11)) > -.5, mx.random.normal((2, 1, 9, 11))):
    same(areas_cpu.attention(q, u, u, scale=.25, mask=mask), full(q, u, u, scale=.25, mask=mask))
big = mx.random.normal((3, 700, 701)) * 5; same(areas_cpu.softmax(big, -1), mx.softmax(big, -1)); same(areas_cpu.softmax(big, 1), mx.softmax(big, 1))
same(areas_cpu.gelu(big), nn.gelu(big)); same(areas_cpu.silu(big * 20), nn.silu(big * 20)); twin = mx.random.normal((2, 2, 11, 16)); same(areas_cpu.attention(q, twin, twin, scale=.25), full(q, twin, twin, scale=.25))
from types import SimpleNamespace as N
from mlx_cv.models.sam3 import real_vision as RV
eye = RV.Sam3ViTRoPEAttention(N(num_attention_heads=4, hidden_size=64)); grid = mx.random.normal((2, 6, 6, 64)); where = RV.Sam3ViTRotaryEmbedding(N(hidden_size=64, num_attention_heads=4, rope_theta=10000.), 6, 6)()
same(areas_cpu.look(eye, grid, where), eye(grid, where))
class Net(nn.Module):
    def __init__(self):
        super().__init__(); self.a = nn.Linear(64, 64); self.b = [nn.Linear(64, 128, bias=False)]; self.c = nn.LayerNorm(128)
    def __call__(self, v): return self.c(self.b[0](self.a(v)))
net = Net(); nn.quantize(net, group_size=64, bits=6); v = mx.random.normal((3, 64)); before = net(v); mx.eval(before)
areas_cpu.dense(net); assert type(net.a) is nn.Linear and type(net.b[0]) is nn.Linear and "bias" not in net.b[0]
same(net(v), before)
for bits in (2, 4, 6, 8):
    tight = nn.QuantizedLinear(192, 300, group_size=64, bits=bits)
    same(areas_cpu.loose(tight), mx.dequantize(tight.weight, tight.scales, tight.biases, 64, bits))
"""


@pytest.mark.skipif(not PYTHON.is_file(), reason="vision environment not installed")
def test_cpu_operations_match_the_originals():
    r = subprocess.run([str(PYTHON), "-c", CODE, str(ROOT / "src/mov_to_3d_engine")], capture_output=True, text=True, timeout=100)
    assert r.returncode == 0, r.stderr[-1500:]


def test_the_graphics_card_path_is_untouched():
    source = (ROOT / "src/mov_to_3d_engine/areas_cpu.py").read_text(encoding="utf-8")
    assert "if not active():\n        return model" in source

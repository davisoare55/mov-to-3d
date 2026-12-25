"""Preenchimento do que a câmera não viu: só entra onde nenhum quadro olhou."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mov_to_3d_engine"))
import areas_fill as F
import areas_gaussians as G


def scene(n=4, w=96, h=64):
    cam = G.Camera(dict(tamanho=[w, h], mundo=dict(rotacao_camera=[np.eye(3).tolist()] * n, origem_camera=[[0, 0, 0]] * n, focal_px=[90.] * n)), w, h)
    mask = [np.zeros((h, w), bool) for _ in range(n)]
    for m in mask:
        m[20:44, 36:60] = True
    return cam, [np.full((h, w, 3), 120, np.uint8)] * n, np.array([0, n - 1]), np.full((2, h, w), 2., np.float32), mask


def test_completa_atras_e_fora_sem_tocar_no_visto():
    cam, frames, keys, depth, mask = scene()
    out = F.complete(cam, frames, keys, depth, mask)
    q, z = cam.project(out["xyz"], 0)
    x, y = q.T
    hidden = (x > 33) & (x < 62) & (y > 17) & (y < 46)
    outside = (x < 0) | (y < 0) | (x > 95) | (y > 63)
    assert hidden.sum() > 10 and outside.sum() > 50 and (hidden | outside).all()
    assert (z[hidden] > 2.).all() and np.allclose(out["color"], 120 / 255, atol=.01)


def test_visto_em_outro_quadro_nao_e_inventado():
    cam, frames, keys, depth, mask = scene()
    mask[2] = np.zeros_like(mask[2])
    q, _ = cam.project(F.complete(cam, frames, keys, depth, mask)["xyz"], 0)
    assert not ((q > [30, 15]).all(1) & (q < [66, 50]).all(1)).any()

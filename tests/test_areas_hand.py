import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src/mov_to_3d_engine"))


def test_faixa_na_borda_entre_quadros_bons_fica():
    from areas_hand import present
    m = np.zeros((40, 200, 100), bool)
    m[:, 50:90, 20:60] = True
    m[10:14] = False
    m[10:14, 50:90, :8] = True          # cortada pela borda por quatro quadros
    m[30:] = False
    m[30:, 50:90, :8] = True            # saiu e só sobrou uma faixa: não volta
    tem = present(m, 1., {0: None})
    assert tem[:30].all() and not tem[30:].any()
    assert not present(m, 1., {0: None, 20: None}, cuts=(12,))[10:14].any()


def test_recorte_na_resolucao_do_video(tmp_path):
    import cv2
    from areas_round import sharp
    path = str(tmp_path / "v.mp4")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (900, 1600))
    for f in range(4):
        out.write(np.full((1600, 900, 3), 40 + 50 * f, np.uint8))
    out.release()
    m = np.zeros((3, 800, 450), bool)
    m[1:, 100:150, 200:260] = True
    fine, = sharp(path, 1, [m], .5)
    assert fine["escala"] == 1 and sorted(fine["recortes"]) == [1, 2]
    x, y, g = fine["recortes"][1]
    assert abs(int(np.median(g)) - 140) < 6                     # quadro 2 do vídeo: o trecho começa no 1
    assert x < 400 and y < 200 and x + g.shape[1] > 520 and y + g.shape[0] > 300
    assert fine["m"][1].sum() == pytest.approx(4 * m[1].sum(), rel=.02)
    assert sharp(path, 1, [m], 1.) is None

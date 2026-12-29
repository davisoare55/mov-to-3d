"""Takes menores que as janelas de presença não podem alongar as listas por quadro."""
import numpy as np
import pytest

from mov_to_3d_engine import areas_arms


@pytest.mark.parametrize("n", [1, 5, 24, 41, 90])
def test_presenca_do_braco_tem_um_valor_por_quadro(n):
    rng = np.random.default_rng(3)
    body, world, score = rng.uniform(40, 200, (n, 33, 2)), rng.uniform(-.5, .5, (n, 33, 3)), np.ones((n, 33))
    missing = np.arange(n) > 60
    body[missing] = np.nan
    arm = areas_arms.Arm("direita", body, world, score, 1., (320, 240))
    assert arm.near.shape == (n,)
    seen = np.flatnonzero(~missing)
    assert np.array_equal(arm.near, [np.abs(seen - f).min() <= areas_arms.LOST for f in range(n)])

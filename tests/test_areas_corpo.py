"""O ajuste do corpo aguenta leituras que pulam sem mexer no que já está certo."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/mov_to_3d_engine"))
import areas_body as B

T = 30


class Still:
    """Imagem parada: o fluxo entre quadros é zero."""
    s, size = 1., np.array([1920, 1080])

    def __init__(self):
        self.f, self.steps = np.full(T, 1500.), {i: None for i in range(T - 1)}

    project = B.Motion.project

    def step(self, i, u, back=False):
        return np.zeros_like(u), np.ones(len(u), bool)


def person():
    r, n = np.random.default_rng(3), 127
    par = np.r_[-1, np.arange(n - 1) // 2]
    p = r.uniform(-40, 40, (n, 3))
    pose = np.tile(np.c_[p, np.tile([0, 0, 0, 1., 1.], (n, 1))], (T, 1, 1))
    j = np.repeat(np.arange(n), 12)
    v = p[j] + r.uniform(-8, 8, (len(j), 3))
    o = np.array([0, 0, 3.])
    mesh = np.tile(v * B.FLIP * .01 + o, (T, 1, 1))
    return dict(joint_parents=par, vert_indices=np.arange(len(j)), skin_indices=j, skin_weights=np.ones(len(j)), pose=pose,
                origin=np.tile(o, (T, 1, 1)), malha=mesh, juntas=mesh[:, ::20].copy())


def bend(z, frames, joint, degrees):
    L, t = B.split(z)
    L[frames, joint] = B.exp(np.radians([0, 0, degrees])) @ L[frames, joint]
    return B.rebuild(z, L, t, z["origin"][:, 0])


class Body(unittest.TestCase):
    def setUp(self):
        self.z, self.m = person(), Still()
        self.ids, self.W, self.reach = B.sample(self.z, 12)
        self.vis, self.link = np.ones((T, len(self.ids)), bool), np.ones(T - 1, bool)

    def off(self, z):
        return np.linalg.norm(z["malha"] - self.z["malha"], axis=-1) * 1e3

    def solve(self, z):
        return B.rebuild(z, *B.solve(z, self.ids, self.W, self.reach, self.vis, self.m, self.link))

    def test_flickering_reading_settles(self):
        bad = bend(self.z, np.r_[4, 7, 8, 12, 15, 16, 21, 25], 42, 45)
        far = self.off(bad).max(0) > 20
        self.assertTrue(far.any())
        self.assertLess(self.off(self.solve(bad))[:, far].mean(), .35 * self.off(bad)[:, far].mean())

    def test_good_reading_stays(self):
        self.assertLess(self.off(self.solve(self.z)).max(), 1e-3)

    def test_something_crossing_in_front_does_not_drag(self):
        # Numa faixa da imagem o fluxo é o de quem passa na frente.
        x = self.z["malha"][0][self.ids]
        low = np.quantile(x[:, 0] / x[:, 2] * 1500, .25) + 960

        class Crossed(Still):
            def step(self, i, u, back=False):
                d = np.zeros_like(u)
                d[(u[:, 0] < low) & (12 <= i < 18)] = 18, 0
                return d, np.ones(len(u), bool)
        self.m = Crossed()
        self.assertLess(self.off(self.solve(self.z)).max(), 25)

    def test_jumps_up_to_four_frames(self):
        for n in 1, 2, 3, 4:
            bad = bend(self.z, np.arange(10, 10 + n), 20, 30)
            L, t, log = B.jumps(bad, self.ids, self.reach, self.vis, self.m, self.link)
            self.assertEqual([(int(a), int(b), int(c)) for a, b, c in log], [(10, n, 20)])
            self.assertLess(self.off(B.rebuild(bad, L, t, bad["origin"][:, 0])).max(), .01)

    def test_real_gesture_is_kept(self):
        # A imagem mostra o gesto: a ponte não pode apagar.
        bad, _clean = bend(self.z, np.arange(10, 13), 20, 30), self.z
        X = [B.Motion.project(self.m, x[self.ids], 1500.) for x in bad["malha"]]

        class Moving(Still):
            def step(self, i, u, back=False):
                a, b = (X[i + 1], X[i]) if back else (X[i], X[i + 1])
                near = np.linalg.norm(u[:, None] - a[None], axis=-1).argmin(1)
                return (b - a)[near], np.ones(len(u), bool)
        self.assertEqual(B.jumps(bad, self.ids, self.reach, self.vis, Moving(), self.link)[2], [])


if __name__ == "__main__":
    unittest.main()

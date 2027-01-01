import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src" / "mov_to_3d_engine"))
import areas_round as rounds


def start(monkeypatch, score):
    """Trecho de 60 quadros com a mão presente em todos, menos no 20."""
    n, tried = 60, []
    marks = SimpleNamespace(uv={f: np.zeros((40 + f, 2)) for f in range(n)}, match=lambda f, g: np.zeros((2, 5)))
    hands = {f: np.ones((4, 4), bool) for f in range(n) if f != 20}

    class Map:
        def __init__(self, *args):
            self.shot = np.zeros(n, int)

        def start(self, f, R, t):
            self.f = f
            tried.append(f)

        def place(self, g):
            return ({"nota": score(self.f)},)

    monkeypatch.setattr(rounds, "Map", Map)
    monkeypatch.setattr(rounds, "begin", lambda E, f, a: [(0, np.eye(3), np.array([0., 0., 1.]))])
    best = rounds.outset(SimpleNamespace(whole=np.ones(n)), None, marks, .5, hands,
                         np.repeat(np.eye(3)[None], n, 0), np.zeros((n, 3)), np.ones(n), ())
    return best, tried


def test_a_weak_free_frame_tries_the_frames_with_a_hand(monkeypatch):
    best, tried = start(monkeypatch, lambda f: 12. if f == 20 else 44.)
    assert best[0] == 44. and best[1] != 20
    assert tried[0] == 20 and len(tried) == 4


def test_a_good_free_frame_is_kept(monkeypatch):
    best, tried = start(monkeypatch, lambda f: 30. if f == 20 else 99.)
    assert best[:2] == (30., 20) and tried == [20]


def test_a_part_nobody_recognises_stays_refused(monkeypatch):
    best, _ = start(monkeypatch, lambda f: 5.)
    assert best[0] < rounds.ENOUGH


def test_one_wrong_distance_does_not_change_the_size_of_the_part():
    units = np.linspace(2, 5, 60)
    z = .12 * units
    z[20] *= 1.9                                  # o quadro inicial leu quase o dobro
    z[30] = np.nan
    ok = np.ones(60, bool)
    ok[40:] = False
    assert np.isclose(rounds.height(z, units, ok, z[20] / units[20]), .12)
    assert rounds.height(z, units, np.zeros(60, bool), .3) == .3

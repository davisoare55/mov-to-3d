"""Faster paths give the same answer as the plain ones, and any failure of the card goes back to the processor."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src/mov_to_3d_engine"))
import areas_second
import areas_solve


def test_gram_matches_the_full_product(monkeypatch):
    rng = np.random.default_rng(0)
    m, n, kinds = 40, 700, 7
    seen = rng.random((n, m)) < .3
    seen[np.arange(n), rng.integers(0, m, n)] = True
    ot, op = np.nonzero(seen.T)
    import areas_host
    monkeypatch.setattr(areas_host, "device", lambda: "cpu")
    gram, full = areas_solve.Gram(seen, kinds, ot, op), np.zeros((m, n, kinds, 3))
    for _ in range(2):
        B = rng.normal(size=(len(ot), kinds, 3))
        full[ot, op] = B
        Y = full.swapaxes(1, 2).reshape(m * kinds, -1)
        assert np.allclose(gram(B), Y @ Y.T, atol=1e-10)


def test_gram_leaves_a_broken_card(monkeypatch):
    seen = np.ones((5, 4), bool)
    ot, op = np.nonzero(seen.T)
    gram = areas_solve.Gram(seen, 6, ot, op)
    gram.card = type("Card", (), {"transpose": lambda *a: (_ for _ in ()).throw(RuntimeError("out of memory"))})()
    B = np.ones((len(ot), 6, 3))
    assert np.allclose(gram(B), 15) and gram.card is None


def test_solver_accepts_any_matrix():
    rng = np.random.default_rng(1)
    A, b = rng.normal(size=(30, 30)), rng.normal(size=30)
    for S in (A @ A.T + np.eye(30), A + A.T):
        assert np.allclose(S @ areas_solve.solve_firm(S, b), b)


class Net:
    """Uma rede aberta. fails: a partir de qual leitura ela quebra."""
    def __init__(self, out, fails=99):
        self.out, self.fails, self.asked = out, fails, 0

    def run(self, names, feed):
        self.asked += 1
        if self.asked >= self.fails:
            raise RuntimeError("device removed")
        return self.out


@pytest.mark.parametrize("case, asked", [("good", (1, 4)), ("wrong", (4, 1)), ("broken", (4, 1)), ("dies", (3, 3)), ("missing", (4, 0))])
def test_card_is_used_only_when_it_agrees(monkeypatch, case, asked):
    right = [np.full((1, 21, 512), .5, np.float32)] * 2
    host, dml = Net(right), Net([r + 1 for r in right] if case == "wrong" else right, {"broken": 1, "dies": 3}.get(case, 99))
    monkeypatch.setattr(areas_second, "_card", {})
    monkeypatch.setattr(areas_second, "card", lambda name, gpu=True: host if not gpu else case != "missing" and dml)
    for _ in range(3):
        assert np.array_equal(areas_second.ask(areas_second.HAND, np.zeros(1), ("a", "b"))[0], right[0])
    assert (host.asked, dml.asked) == asked


def test_without_the_runtime_opencv_reads(monkeypatch):
    def card(name, gpu=True):
        raise ImportError
    host = type("Host", (), {"setInput": lambda *a: None, "forward": lambda *a: "read"})()
    monkeypatch.setattr(areas_second, "_card", {})
    monkeypatch.setattr(areas_second, "card", card)
    monkeypatch.setattr(areas_second, "net", lambda name: host)
    assert areas_second.ask(areas_second.HAND, np.zeros(1), ("a", "b")) == "read"


def test_body_answers_are_compared_by_person():
    box = np.zeros((1, 200, 5), np.float32)
    box[0, 0] = 10, 10, 200, 300, .9
    pts = np.zeros((1, 200, 17, 3), np.float32)
    other = box.copy()
    other[0, 150, 4] = .1        # caixas fracas podem mudar de ordem
    assert areas_second.alike(areas_second.BODY, (box, pts), (other, pts))
    other[0, 0, 0] = 40
    assert not areas_second.alike(areas_second.BODY, (box, pts), (other, pts))


def test_fast_attention_stays_inside_the_follower_and_off_the_cpu():
    import torch
    import torch.nn.functional as F
    from sam2.modeling.backbones import hieradet
    from sam2.modeling.sam import transformer
    import areas_dense
    before = hieradet.F, transformer.F
    try:
        areas_dense.brisk()
        areas_dense.brisk()
        assert hieradet.F.plain is F and transformer.F.plain is F and not isinstance(F, areas_dense.Brisk)
        assert hieradet.F.relu is F.relu
        x = torch.rand(1, 2, 5, 8)
        assert torch.equal(hieradet.F.scaled_dot_product_attention(x, x, x), F.scaled_dot_product_attention(x, x, x))
    finally:
        hieradet.F, transformer.F = before


def test_vacate_closes_only_what_is_open(monkeypatch):
    import sys
    import types
    import areas_host
    closed = []
    monkeypatch.setitem(sys.modules, "areas_second", types.SimpleNamespace(close=lambda: closed.append(1)))
    areas_host.vacate()
    assert closed == [1]
    monkeypatch.delitem(sys.modules, "areas_second")
    areas_host.vacate()
    assert closed == [1] and "areas_second" not in sys.modules

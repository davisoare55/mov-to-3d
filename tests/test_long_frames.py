import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mov_to_3d_engine"))
import areas_solve as S


def test_matches_dense():
    rng = np.random.default_rng(233)
    for n in (1, 2, 9, 55, 150):
        for _ in range(30):
            idx = np.unique(rng.integers(n, size=rng.integers(1, n+1)))
            f = np.arange(n)
            shot = (rng.random(n) < .18).cumsum()
            for shots in (None, shot):
                gap = abs(f[:, None] - idx)
                if shots is not None:
                    gap[shots[:, None] != shots[idx]] = 10**6
                d, side = S.nearest_frame(n, idx, shots, 10**6)
                np.testing.assert_array_equal(d, gap.min(1))
                np.testing.assert_array_equal(side, idx[gap.argmin(1)])
            a, b = S.frame_neighbors(n, idx, shot, strict=True)
            for i in f:
                j = idx[shot[idx] == shot[i]]
                assert a[i] == max(j[j<i], default=-1)
                assert b[i] == min(j[j>i], default=-1)


def test_empty_and_long():
    with pytest.raises(ValueError):
        S.nearest_frame(3, np.array([], int))
    n = 108000
    d, k = S.nearest_frame(n, np.arange(0,n,2))
    assert np.array_equal(d, np.arange(n)%2)
    assert np.array_equal(k, np.arange(n)-d)


def test_jump_stops_reading_and_recovers():
    import areas_ahead as H
    frame = np.zeros((64,64,3), np.uint8)

    def cut():
        yield frame
        yield frame + 18
        raise AssertionError("Continuou depois do corte")

    assert not H.steady(cut())
    assert H.steady([frame, frame + 17, frame])
    assert H.steady([]) and H.steady([frame])

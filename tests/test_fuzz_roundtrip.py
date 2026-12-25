"""Bounded, reproducible property tests for synthetic tracking data. No models or footage."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from hypothesis import given, settings, strategies as st

from areas import save
from areas_sensor import load_part, save_part
from mov_to_3d.engine import FORMAT, load_result

coordinate = st.floats(min_value=-1000, max_value=1000, width=32)
tracks = st.lists(st.tuples(coordinate, coordinate, coordinate), min_size=3, max_size=32)


@settings(max_examples=48, derandomize=True, deadline=None)
@given(tracks, st.sampled_from(["Mão direita", "Câmera", "人物", "Cup 2"]), st.integers(0, 10_000_000))
def test_fuzz_result_roundtrip(points, label, start):
    xyz = np.asarray(points, dtype=np.float32)
    errors = np.arange(len(points), dtype=float)
    errors[::2] = np.nan
    track = {"t": xyz, "erro_px": errors, "obs": xyz, "X": xyz, "d": errors}
    result = {"formato": FORMAT, "primeiro_quadro": np.int64(start), "quadros": len(points), "areas": {label: track}}
    with TemporaryDirectory() as folder:
        path = Path(folder) / "result.json"
        save(result, path)
        data = load_result(path)
    assert data["primeiro_quadro"] == start and data["quadros"] == len(points)
    restored = data["areas"][label]
    assert set(restored) == {"t", "erro_px"}
    assert restored["erro_px"] == [i if i % 2 else None for i in range(len(points))]
    np.testing.assert_allclose(restored["t"], xyz, atol=5.1e-10, rtol=0)
    assert set(track) == {"t", "erro_px", "obs", "X", "d"}


@settings(max_examples=32, derandomize=True, deadline=None)
@given(tracks, st.booleans())
def test_fuzz_cache_roundtrip_and_resume(points, fast):
    xyz = np.asarray(points, dtype=np.float32)[:, ::-1]
    frames = np.arange(len(points), dtype=np.int32)
    with TemporaryDirectory() as folder:
        path = Path(folder) / "part.npz"
        assert load_part(path) is None
        save_part(path, {"xyz": xyz, "frames": frames}, fast=fast)
        partial = load_part(path, skip=("xyz",))
        assert set(partial) == {"frames"}
        np.testing.assert_array_equal(partial["frames"], frames, strict=True)
        path.write_bytes(path.read_bytes()[:16])
        assert load_part(path) is None
        save_part(path, {"xyz": xyz, "frames": frames}, fast=fast)
        restored = load_part(path)
        np.testing.assert_array_equal(restored["xyz"], xyz, strict=True)
        np.testing.assert_array_equal(restored["frames"], frames, strict=True)

"""The compact copies give back exactly the published numbers, and a failed reduction never costs the published file."""
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

import areas_compact as C
from mov_to_3d import models


def test_sparse_and_dense_tensors_survive_the_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    big = np.where(rng.random((40, 60, 3)) < .03, rng.normal(size=(40, 60, 3)), 0).astype(np.float32)
    big[7] = 0
    plain = rng.normal(size=(4, 9)).astype(np.float32)
    C.write(tmp_path / "a", {C.SPARSE[0]: ("F32", big), "x.weight": ("F32", plain), C.BODY_UNUSED[0]: ("F32", plain)})
    C.body(tmp_path / "a", tmp_path / "b")
    C.body(tmp_path / "a", tmp_path / "c")
    assert (tmp_path / "b").read_bytes() == (tmp_path / "c").read_bytes()
    got = {k: v for k, (_, _, v) in C.raw(tmp_path / "b").items()}
    k = C.SPARSE[0]
    full = np.zeros((40, 180), np.float32)
    full[np.repeat(np.arange(40), got[k + ".counts"]), got[k + ".columns"]] = got[k + ".values"]
    assert np.array_equal(full.reshape(got[k + ".shape"]), big) and np.array_equal(got["x.weight"], plain)
    assert C.BODY_UNUSED[0] not in got and C.compact(tmp_path / "b")


def test_four_bits_round_halves_away_from_zero():
    # Range 0 to 15 gives scale -1 from 15: .5 and 14.5 land exactly between two levels.
    row = np.zeros((1, 64), np.float32)
    row[0, :3] = 15, .5, 14.5
    words, scale, bias = C.quantized(row)
    assert list((words[0, 0] >> np.array([0, 4, 8], np.uint32)) & 15) == [0, 15, 1]
    assert scale[0, 0] == 0xBF80 and bias[0, 0] == 0x4170   # -1 and 15 in bfloat16


@pytest.fixture
def one(tmp_path, monkeypatch):
    monkeypatch.setattr(models.sys, "platform", "darwin")
    old, new = b"published" * 9, b"compact"
    m = dict(path="a/model.safetensors", size=len(old), sha256=hashlib.sha256(old).hexdigest(), license="x", url="https://x",
             compact=dict(size=len(new), sha256=hashlib.sha256(new).hexdigest()))
    path = tmp_path / m["path"]
    path.parent.mkdir()
    path.write_bytes(old)
    monkeypatch.setattr(models, "catalog", lambda: [m])
    monkeypatch.setattr(models, "models_dir", lambda: tmp_path)
    return m, path, old, new


def test_compact_copy_replaces_the_file_and_is_accepted(one, tmp_path):
    m, path, old, new = one
    assert models.status(deep=True) == []
    assert models.shrink(m, tmp_path, run=lambda args, **k: Path(args[-1]).write_bytes(new), log=lambda _: None)
    assert path.read_bytes() == new and models.status(deep=True) == [] and list(path.parent.iterdir()) == [path]
    path.write_bytes(new[::-1])
    assert models.status() == [] and models.status(deep=True) == [m["path"]]


@pytest.mark.parametrize("fail", ["wrong", "crash", "missing"])
def test_failure_keeps_the_published_file_and_says_so(one, tmp_path, fail):
    m, path, old, _ = one

    def run(args, **k):
        if fail == "wrong":
            Path(args[-1]).write_bytes(b"other!!")
        elif fail == "crash":
            raise subprocess.CalledProcessError(1, args, stderr="Traceback\nno memory")
        else:
            raise FileNotFoundError("python")
    said = []
    assert not models.shrink(m, tmp_path, run=run, log=said.append)
    assert path.read_bytes() == old and list(path.parent.iterdir()) == [path] and "original size" in said[0]


def test_files_already_here_are_only_touched_on_request(one, monkeypatch):
    calls = []
    monkeypatch.setattr(models, "shrink", lambda m, *a: calls.append(m["path"]))
    models.install(lambda _: None)
    assert not calls
    models.install(lambda _: None, compact=True)
    assert calls


def test_other_systems_keep_the_published_files(one, monkeypatch, tmp_path):
    m, path, _, new = one
    monkeypatch.setattr(models.sys, "platform", "win32")
    assert not models.shrink(m, tmp_path)
    path.write_bytes(new)
    assert models.status() == [m["path"]]


def test_every_reducer_is_pinned():
    rows = json.loads(Path(models.__file__).with_name("models.json").read_text())
    assert {m["path"] for m in rows if "compact" in m} == set(C.MAKERS)
    assert all(m["compact"]["size"] < m["size"] and len(m["compact"]["sha256"]) == 64 for m in rows if "compact" in m)

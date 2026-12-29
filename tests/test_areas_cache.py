"""Cache por partes: só o que mudou é refeito, e um arquivo truncado não derruba a leitura."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mov_to_3d_engine"))
import areas_people  # noqa: E402
import areas_sensor as S  # noqa: E402

N = 24


@pytest.fixture
def lab(tmp_path, monkeypatch):
    video = tmp_path / "v.mp4"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (160, 120))
    rng = np.random.default_rng(1)
    image = cv2.resize(rng.integers(0, 255, (30, 40, 3), np.uint8), (160, 120))
    for i in range(N):
        out.write(np.roll(image, i, 1))
    out.release()
    calls = []
    shift = dict(face=0.)

    def face(frames, *a, **k):
        calls.append("rosto")
        p = np.full((len(frames), 478, 3), np.nan, np.float32)
        p[:, :, :2] = np.random.default_rng(2).uniform(40, 70, (478, 2)) + shift["face"]
        p[:, :, 2] = 0
        return p

    def hand(frames, *a, **k):
        calls.append("maos")
        return np.full((2, len(frames), 21, 2), np.nan, np.float32), np.full((2, len(frames), 21, 3), np.nan, np.float32), np.zeros((2, len(frames)), np.float32)

    def body(frames, *a, **k):
        calls.append("corpo")
        return np.full((len(frames), 33, 2), np.nan, np.float32), np.full((len(frames), 33, 3), np.nan, np.float32), np.zeros((len(frames), 33), np.float32)

    def detect(frames, people, models, kind):
        calls.append(kind + str(people))
        if kind == "face":
            return np.stack([face(frames)] * people), None
        return tuple(np.stack([v] * people) for v in body(frames))
    real = S.point_lens

    def points(*a, **k):
        calls.append("pontos")
        return real(*a, **k)
    monkeypatch.setattr(S, "face_lens", face)
    monkeypatch.setattr(S, "hand_lens", hand)
    monkeypatch.setattr(S, "body_lens", body)
    monkeypatch.setattr(S, "point_lens", points)
    monkeypatch.setattr(areas_people, "detect", detect)

    def read(**k):
        calls.clear()
        out = S.read_once(video, 0, N, cache=tmp_path / "c", log=lambda *_: None, **k)
        return out, sorted(calls)
    return read, tmp_path / "c", shift


def test_repeat_reads_nothing_again(lab):
    read, _, _ = lab
    a, first = read()
    b, again = read()
    assert first == ["corpo", "maos", "pontos", "rosto"] and again == []
    for k in ("tracks", "cls", "face", "size"):
        np.testing.assert_array_equal(a[k], b[k])


def test_two_people_keep_hands(lab):
    read, _, _ = lab
    read()
    _, calls = read(people=2)
    assert "maos" not in calls and {"face2", "body2"} <= set(calls)
    assert read()[1] == []


def test_points_follow_the_face_region(lab):
    read, cache, shift = lab
    a, _ = read()
    for f in [*cache.glob("rosto-*"), *cache.glob("regioes-*")]:
        f.unlink()
    assert read()[1] == ["rosto"]            # mesma região, pontos reaproveitados
    for f in [*cache.glob("rosto-*"), *cache.glob("regioes-*")]:
        f.unlink()
    shift["face"] = 30.
    assert read()[1] == ["pontos", "rosto"]  # região nova, pontos refeitos


def test_truncated_part_is_redone(lab):
    read, cache, _ = lab
    a, _ = read()
    f, = cache.glob("pontos-*")
    f.write_bytes(f.read_bytes()[:200])
    b, calls = read()
    assert calls == ["pontos"]
    np.testing.assert_array_equal(a["tracks"], b["tracks"])
    assert not list(cache.glob("*.tmp*"))


def test_deferred_keys_and_independent_world_cache(lab,monkeypatch):
    import json
    import subprocess
    from types import SimpleNamespace
    read, cache, _ = lab
    full, _ = read(retain_keys=True)
    data, calls = read(retain_keys=True, defer_keys=True)
    assert calls == [] and "frames_bgr" not in data
    jobs = []
    def worker(cmd, **kwargs):
        job = json.loads(Path(cmd[-1]).read_text())
        n = len(np.load(job["frames"]))
        if "names" in job:
            jobs.append("names")
            np.savez(job["out"], times="ok", obj=np.empty((0,7)), obj_masks=np.empty((0,1)))
        else:
            jobs.append("depth")
            np.savez(job["out"], times="ok", depth=np.ones((n,2,2)))
        return SimpleNamespace(returncode=0)
    monkeypatch.setenv("MOV_TO_3D_SAM31_PYTHON",sys.executable)
    monkeypatch.setattr(subprocess,"run",worker)
    monkeypatch.setattr(cv2,"VideoCapture",lambda *a:pytest.fail("decodificação repetida"))
    S.world_once(data,"unused",cache=cache)
    np.testing.assert_array_equal(data["frames_bgr"],full["frames_bgr"])
    lazy,_ = read(retain_keys=True,defer_keys=True)
    S.world_once(lazy,"unused",cache=cache,looks=1)
    assert jobs == ["depth"] and "frames_bgr" not in lazy
    S.world_once(lazy,"unused",cache=cache,names=["dog"],depth=False,depth_samples=32)
    S.world_once(lazy,"unused",cache=cache,names=["dog"])
    assert jobs == ["depth","names"]
    next(cache.glob("prof-*")).write_bytes(b"truncado")
    S.world_once(lazy,"unused",cache=cache,names=["dog"])
    assert jobs == ["depth","names","depth"]


def test_decoder_released_on_failure(tmp_path,monkeypatch):
    released=[]
    class Failed:
        def set(self,*args): pass
        def get(self,*args): return 0
        def read(self): return False,None
        def release(self): released.append(True)
    monkeypatch.setenv("MOV_TO_3D_SAM31_PYTHON",sys.executable)
    monkeypatch.setattr(cv2,"VideoCapture",lambda *args:Failed())
    with pytest.raises(ValueError,match="quadro-chave"):
        S.world_once(dict(n=8,first=0,key="err"),"unused",cache=tmp_path)
    assert released == [True]


def test_cache_format_and_partial_write(tmp_path):
    p = tmp_path / "sensor.npz"
    arrays = dict(label=np.array("posição"), index=np.array(41),
                  flow=np.arange(330).reshape(11, 30).T, empty=np.zeros((0, 2)))
    S.save_part(p, arrays)
    with np.load(p, allow_pickle=False) as stored:
        for k, v in arrays.items():
            np.testing.assert_array_equal(stored[k], v)
    with pytest.raises(ValueError):
        S.save_part(p, dict(bad=np.array([object()])))
    np.testing.assert_array_equal(S.load_part(p)["flow"], arrays["flow"])
    S.save_part(p, dict(recovered=np.array(True)))
    assert S.load_part(p)["recovered"]

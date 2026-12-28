"""Leitura de vídeo, falhas de exposição e passagem do tempo, sem modelos externos."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mov_to_3d_engine"))
import areas_sensor as S


def texture():
    return np.random.default_rng(4).integers(40, 170, (128, 192), dtype=np.uint8)


def test_pts_variable_and_missing():
    ts, ok = S._timeline([2., 2.03, 2.09, np.nan, 2.17, 2.17, 2.26], 60, 30.)
    np.testing.assert_allclose(ts, [2., 2.03, 2.09, 2.13, 2.17, 2.215, 2.26])
    assert ok.tolist() == [True, True, True, False, True, False, True]
    ts, ok = S._timeline([0., 0., 0.], 10, 25.)
    assert not ok.any()
    np.testing.assert_allclose(ts, [.4, .44, .48])
    ts, ok = S._timeline([0., .04, 40., .12, .16], 0, 25.)
    assert not ok[2]
    assert np.all(np.diff(ts) > 0)


def test_dark_white_repeated_and_blur():
    f = texture()
    qa = S._inspect([f, f.copy(), cv2.GaussianBlur(f, (15, 15), 5), f, f*0, f*0+255])
    assert np.flatnonzero(qa["repeated"]).tolist() == [1]
    assert np.flatnonzero(qa["blur"]).tolist() == [2]
    assert np.flatnonzero(qa["black"]).tolist() == [4]
    assert np.flatnonzero(qa["white"]).tolist() == [5]
    assert not qa["flash"].any()


def measure(gray):
    qa = {}
    tracks, _, _ = S.point_lens([cv2.cvtColor(g, cv2.COLOR_GRAY2BGR) for g in gray],
                                np.zeros((len(gray), *gray[0].shape), np.uint8), 12,
                                diagnostics=qa)
    return tracks, qa


def test_flash_and_repeat_keep_texture():
    f = texture()
    t, qa = measure([f, f, f + 60, f, f])
    assert np.flatnonzero(qa["flash"]).tolist() == [2]
    assert np.isfinite(t[:, :, 0]).all(1).sum() > 100
    assert np.nanmax(np.abs(t[:, 0] - t[:, 2])) < .1


def test_no_tracks_bridge_blank_and_recovery():
    f = texture()
    t, qa = measure([f]*5 + [f*0] + [f]*6)
    finite = np.isfinite(t[:, :, 0])
    assert not finite[:, 5].any()
    assert finite[:, 6].any() and finite[:, 4].any()
    assert not (finite[:, 4] & finite[:, 6]).any()


def test_real_decoder_and_cache(tmp_path, monkeypatch):
    video = tmp_path / "test.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25., (192, 128))
    assert writer.isOpened()
    for i in range(10):
        writer.write(cv2.cvtColor(np.roll(texture(), i, axis=1), cv2.COLOR_GRAY2BGR))
    writer.release()
    assert len(S.load_frames(video, 2, 5, 200)) == 4
    with pytest.raises(ValueError):
        S.load_frames(video, 0, -1, 200)
    with pytest.raises(ValueError):
        S.load_frames(video, 0, 2, 200)
    monkeypatch.setattr(S, "face_lens", lambda frames, *_: np.full((5, 468, 3), np.nan))
    monkeypatch.setattr(S, "hand_lens", lambda frames, mk: (np.empty((0, 5, 21, 2)),
                                                             np.empty((0, 5, 21, 3)), np.empty((0, 5))))
    monkeypatch.setattr(S, "body_lens", lambda frames, ts: (np.empty((5, 33, 2)),
                                                            np.empty((5, 33, 3)), np.zeros((5, 33))))
    d = S.read_once(video, 2, 5, cache=tmp_path)
    np.testing.assert_allclose(d["timestamps_s"], np.arange(2, 7) / 25)
    assert d["timestamp_measured"].all()
    monkeypatch.setattr(S, "load_frames", lambda *a, **kw: pytest.fail("Releu o vídeo"))
    cached = S.read_once(video, 2, 5, cache=tmp_path)
    for key in ["timestamps_s", "timestamp_measured", "flash", "blur", "repeated"]:
        np.testing.assert_array_equal(cached[key], d[key])


def test_moving_flash_while_panning():
    f = texture()
    seq = [np.roll(f, i*2, axis=1) + (60 if i == 3 else 0) for i in range(7)]
    t, qa = measure(seq)
    assert qa["flash"][3]
    good = np.isfinite(t[:, :, 0]).all(1)
    assert good.sum() > 100
    assert np.median(np.abs(t[good, 3, 0] - t[good, 0, 0] - 6)) < .2


def test_world_single_decode_interruption_resume_and_block(tmp_path, monkeypatch):
    import subprocess
    import json
    from types import SimpleNamespace
    data = dict(n=5,first=0,key="short",frames_idx=np.arange(5),
                frames_bgr=np.zeros((5,16,16,3),np.uint8))
    monkeypatch.setattr(cv2,"VideoCapture",lambda *a:pytest.fail("segunda decodificação"))
    monkeypatch.setenv("MOV_TO_3D_SAM31_PYTHON",sys.executable)
    def abort(*args, **kwargs):
        raise subprocess.TimeoutExpired("worker",kwargs["timeout"])
    monkeypatch.setattr(subprocess,"run",abort)
    with pytest.raises(subprocess.TimeoutExpired):
        S.world_once(data,"inexistente",cache=tmp_path)
    assert not list(tmp_path.glob("prof*"))
    monkeypatch.setattr(subprocess,"run",lambda *a,**kw:SimpleNamespace(returncode=1,stderr="bloqueado"))
    with pytest.raises(RuntimeError,match="bloqueado"):
        S.world_once(data,"inexistente",cache=tmp_path)
    def worker(cmd,**kwargs):
        request = json.loads(Path(cmd[-1]).read_text())
        np.savez(request["out"],times="ok",depth=np.ones((5,2,2)))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(subprocess,"run",worker)
    r=S.world_once(data,"inexistente",cache=tmp_path)
    monkeypatch.setattr(subprocess,"run",abort)
    np.testing.assert_equal(S.world_once(data,"inexistente",cache=tmp_path)["depth"],r["depth"])


def test_read_full_clip_and_resume_past_600(tmp_path):
    path = str(tmp_path / 'long.avi')
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), 25., (64, 48))
    assert writer.isOpened()
    for i in range(625):
        writer.write(np.full((48, 64, 3), i % 200, np.uint8))
    writer.release()
    for start, count, expected in [(0, 0, 625), (0, 610, 610), (601, 0, 24), (602, 5, 5)]:
        frames = S.load_frames(path, start, count, 64)[0]
        assert len(frames) == expected
        assert abs(frames[-1].mean() - (start + expected - 1) % 200) < 2

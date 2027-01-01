import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import areas_multicam as m
from areas_maps import pack
from test_maps_audit import fixture, scene


def test_delay_rate_and_silence():
    rng = np.random.default_rng(47)
    a = rng.normal(size=80000)
    b = np.interp((np.arange(90000) - 1810) / 1.0005, np.arange(len(a)), a)
    lag, rate, n = m.match(a, b)
    assert lag == pytest.approx(0.4525, abs=0.002) and rate == pytest.approx(1.0005, abs=0.00015)
    assert n >= 3
    for bad in [a * 0, np.full_like(a, np.nan), rng.normal(size=len(a)), a[:15]]:
        assert m.match(a, bad) is None
    periodic = np.tile(rng.normal(size=1000), 30)
    assert m.match(periodic, periodic) is None


def test_variable_rate_and_gaps():
    assert list(m.frame_map([0, 0.04, 0.08, 0.12, 0.16, 0.21, 0.3], [0, 0.039, 0.083, 0.209], dict(offset=0, rate=1), 25)) == [0, 1, 2, -1, -1, 3, -1]
    assert list(m.frame_map([1], [0, 0], dict(offset=0, rate=1), 25)) == [-1]
    assert m.timecode(dict(tc="01:00:00;00", fps=30000 / 1001)) == pytest.approx(3600, abs=0.01)


def test_static_map():
    a, b = scene(), scene()
    a["mundo"]["tomada"] = np.array([0, 0])
    a["mundo"]["referencias_3d"] = pack(fixture())
    b["mundo"]["referencias_3d"] = pack([dict(v, xyz=v["xyz"] * 1.5 + [2, 1, 3]) for v in fixture()])
    info = dict(camera=2, method="independent")
    m.fuse(a, b, info)
    assert info["points"] >= 48 and "controls" not in info
    assert a["mundo"]["mapas_unidos"][0]["camera"] == 2


def test_multiview_and_degenerate_baseline():
    xyz = np.array([[i / 10, 0.03 * i, 3 + i / 5] for i in range(10)])

    def make(x):
        points = xyz - [x, 0, 0]
        xy = points[:, :2] * 600 / points[:, 2:] + [320, 240]
        return dict(
            tamanho=[640, 480],
            areas=dict(Corpo=dict(pontos2d=[xy], visivel=[[1] * 10], estado=["medida"]), Camera=dict(estado=["medida"])),
            mundo=dict(focal_px=[600], rotacao_camera=[np.eye(3)], origem_camera=[[x, 0, 0]]),
        )

    tr = dict(R=np.eye(3), t=np.zeros(3), escala=1.0)
    out = m.triangulate(make(0), make(1), 0, 0, tr)
    np.testing.assert_allclose(np.array(out)[:, 1:], xyz, atol=1e-6)
    assert not m.triangulate(make(0), make(0), 0, 0, tr)


def test_timeout_and_failure():
    with pytest.raises(subprocess.TimeoutExpired):
        m.run_aux([sys.executable, "-c", "import time; time.sleep(20)"], 0.05)
    with pytest.raises(RuntimeError):
        m.run_aux([sys.executable, "-c", "raise SystemExit(2)"])


def test_resume_after_interruption(tmp_path, monkeypatch):
    clip = tmp_path / "a.mov"
    clip.write_bytes(b"clip")
    calls = []

    def fake(cmd):
        calls.append(1)
        if len(calls) == 1:
            raise InterruptedError
        from pathlib import Path

        Path(cmd[4]).write_text(json.dumps(dict(formato="mov-to-3d-areas/1", primeiro_quadro=2, quadros=15)))

    monkeypatch.setattr(m, "run_aux", fake)
    with pytest.raises(InterruptedError):
        m.aux(clip, 2, 15, "leve", tmp_path)
    for _ in range(2):
        assert m.aux(clip, 2, 15, "leve", tmp_path)["quadros"] == 15
    assert len(calls) == 2


def test_duplicate_block_and_missing(tmp_path):
    clip = tmp_path / "x.mov"
    clip.touch()
    result = dict(tempo=dict(segundos=[0, 0.03, 0.06]), fps=30, avisos=[])
    args = SimpleNamespace(video=clip, camera_extra=[clip, tmp_path / "missing"], pessoas=1)
    m.integrate(result, args, tmp_path, lambda *_: None)
    assert result["multicam"][0]["method"] == "duplicate"
    assert result["multicam"][1]["error"] == "FileNotFoundError"


def test_conflicting_tc(monkeypatch):
    a = dict(tc="01:00:00:00", fps=30, duration=20, audio=0.0)
    b = dict(a, tc="01:00:02:00")
    x = np.random.default_rng(4).normal(size=30000)
    monkeypatch.setattr(m, "sound", lambda *_: x)
    assert m.align("a", "b", a, b, 0, 7)["method"] == "conflict"


def test_visual_offset_and_repetition(monkeypatch):
    a = np.random.default_rng(5).integers(0, 255, (120, 240), dtype=np.uint8)
    monkeypatch.setattr(m.subprocess, "check_output", lambda cmd, **kw: (a if "left" in cmd else a[8:]).tobytes())
    offset, rate, hits = m.appearance("left", "right", 0, 0, 4, 4)
    assert offset == pytest.approx(-8 / 30) and rate == 1 and hits >= 5
    a[:] = a[0]
    assert m.appearance("left", "right", 0, 0, 4, 4) is None


def test_separate_takes_never_sync(tmp_path, monkeypatch):
    a, b = tmp_path / "a.mov", tmp_path / "b.mov"
    a.touch()
    b.touch()
    args = SimpleNamespace(video=a, camera_extra=[b], pessoas=1, somente_cenario=True, qualidade="leve")
    monkeypatch.setattr(m, "probe", lambda *_: dict(fps=30, duration=1, codec="h264"))
    monkeypatch.setattr(m, "align", lambda *_: pytest.fail("unexpected sync"))
    result = dict(tempo=dict(segundos=[0, 0.033, 0.067]), fps=30, avisos=[], mundo=dict(tomada=[0] * 3))
    monkeypatch.setattr(m, "aux", lambda *_: result)
    m.integrate(result, args, tmp_path, lambda *_: None)
    row = result["multicam"][0]
    assert row["method"] == "independent" and row["matched"] == 0 and "error" not in row

"""Identificação adiantada no Mac: não muda o resultado, para com cortes e não deixa trabalho para trás."""
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mov_to_3d_engine"))
import areas_ahead as H  # noqa: E402
import areas_sensor as S  # noqa: E402


def frames(n=30, jump=None):
    rng = np.random.default_rng(0)
    a, b = (rng.integers(0, 255, (48, 64, 3), np.uint8) for _ in range(2))
    return [b if jump is not None and i >= jump else a for i in range(n)]


def test_reads_the_same_keyframes_as_the_normal_path(monkeypatch):
    seen = {}
    monkeypatch.setattr(S, "world_once", lambda data, video, cuts, names, **k: seen.update(data=data, cuts=cuts, names=names))
    job = H.Ahead("v", ["can"])
    job("key", 7, frames())
    job.settle(())
    assert list(seen["data"]["frames_idx"]) == S.wanted(30, ())
    assert (seen["data"]["key"], seen["data"]["n"], seen["data"]["first"]) == ("key", 30, 7)


def test_a_scene_cut_does_not_start_it(monkeypatch):
    monkeypatch.setattr(S, "world_once", lambda *a, **k: (_ for _ in ()).throw(AssertionError("não devia ler")))
    job = H.Ahead("v", ["can"])
    job("key", 0, frames(jump=12))
    assert job.job is None
    job.settle((12,))


def test_a_late_cut_stops_the_running_reader(monkeypatch):
    born, made = threading.Event(), []

    def slow(*a, children=None, **k):
        made.append(subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]))
        children.append(made[0])
        born.set()
        made[0].wait()
        raise RuntimeError("parado")
    monkeypatch.setattr(S, "world_once", slow)
    job = H.Ahead("v", ["can"])
    job("key", 0, frames())
    assert born.wait(5)
    job.settle((12,))
    assert made[0].poll() is not None and not job.job.is_alive()


def test_a_reader_born_after_the_stop_is_ended():
    job = H.Ahead("v", ["can"])
    job.stop()
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    job.append(child)
    assert child.wait(5) != 0


def test_a_failure_leaves_the_normal_path_in_charge(monkeypatch, capsys):
    def broken(*a, **k):
        raise RuntimeError("sem memória")
    monkeypatch.setattr(S, "world_once", broken)
    job = H.Ahead("v", ["can"])
    job("key", 0, frames())
    job.settle(())
    assert "sem memória" in capsys.readouterr().out


def test_only_a_roomy_apple_chip(monkeypatch):
    import platform
    monkeypatch.setattr(sys, "platform", "win32")
    assert not H.roomy()
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    assert not H.roomy()
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    monkeypatch.setattr(H.os, "sysconf", lambda k: 4096 if k == "SC_PAGE_SIZE" else 8 * 1024**3 // 4096, raising=False)
    assert not H.roomy()

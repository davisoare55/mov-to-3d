"""Everything an agent can type reaches the engine checked, or not at all."""
import hashlib
import io
import json

import pytest
from hypothesis import given
from hypothesis import strategies as st

from mov_to_3d import cli, engine, models


def command(**options):
    return engine.track_command("/v.mp4", "/o.json", **options)


@pytest.mark.parametrize("options", [
    dict(frames=2), dict(frames=-1), dict(start_frame=-1), dict(people=0), dict(people=7), dict(areas=["camera", "--video"]),
    dict(quality="ultra"), dict(names=["--saida"]), dict(names=["a;b"]), dict(names=["../x"]), dict(names=["x" * 61]), dict(names=["cup"] * 21),
    dict(areas=[]), dict(ground="Superficie_0"), dict(ground="--x"), dict(focal_px=float("nan")), dict(focal_px=0),
    dict(surfaces=[[0, 1, 2, 3]]), dict(surfaces=[[.5, 1, 2, 3, 4]]), dict(points=[[0, float("inf"), 1]]), dict(points=[[0, -1, 1]]),
    dict(points=[[0, 1, 1]] * 41),
])
def test_bad_options_are_refused(options):
    with pytest.raises(ValueError):
        command(**options)


def test_good_options_become_engine_flags():
    cmd = command(names=["red car"], surfaces=[[3, 10, 20, 30.5, 40]], points=[[0, 1, 2]], ground="none", focal_px=900, automatic=True)
    assert cmd[cmd.index("--superficie") + 1] == "3:10,20,30.5,40" and cmd[cmd.index("--ponto") + 1] == "0:1,2"
    assert cmd[cmd.index("--nomes") + 1] == "red car" and cmd[cmd.index("--chao") + 1] == "nao" and "--automatico" in cmd


@given(st.text(max_size=80))
def test_no_name_can_become_a_flag(name):
    try:
        cmd = command(names=[name])
    except ValueError:
        return
    value = cmd[cmd.index("--nomes") + 1]
    assert not value.startswith("-") and not set(value) & set("/\\;|&$`<>\n\0")


def test_environment_hides_callers_secrets(monkeypatch):
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "x")
    monkeypatch.setenv("PYTHONPATH", "/evil")
    env = engine.environment()
    assert "AWS_SECRET_ACCESS_KEY" not in env and "PYTHONPATH" not in env and env["HF_HUB_OFFLINE"] == "1"


def test_environment_keeps_the_way_to_the_linux_driver(monkeypatch):
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/lib64-nvidia")
    assert engine.environment()["LD_LIBRARY_PATH"] == "/usr/lib64-nvidia"


def test_outputs_never_replace_files(tmp_path):
    taken = tmp_path / "a.json"
    taken.touch()
    (tmp_path / "link.json").symlink_to(tmp_path / "nowhere")
    for bad in (taken, tmp_path / "link.json", tmp_path / "a.txt", tmp_path / "no" / "a.json"):
        with pytest.raises(ValueError):
            engine.new_file(bad, ".json")
    assert engine.new_file(tmp_path / "b.json", ".json") == tmp_path / "b.json"


def test_cli_tracks_and_prints_only_json(clips, fake_engine, tmp_path, capfd, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["track", str(clips / "clip.mp4"), str(tmp_path / "r.json"), "--frames", "3"]) == 0
    out = json.loads(capfd.readouterr().out)
    # The two observed errors are .2 and .4. The unmeasured middle frame is not a zero.
    assert out["areas"]["Camera"] == dict(type="camera", measured=2, detected=0, estimated=1, absent=0, median_error_px=.3)
    assert cli.main(["track", str(clips / "clip.mp4"), str(tmp_path / "r.json")]) == 1
    assert "never replaced" in json.loads(capfd.readouterr().err.splitlines()[-1])["error"]


@pytest.mark.parametrize("errors, expected", [
    ([9, 1, None, 5, 3], 4),
    ([None, 3, 8, 1], 3),
    ([0, None], 0),
    ([None, None], None),
])
def test_report_uses_median_of_available_observations(tmp_path, errors, expected):
    result = tmp_path / "track.json"
    camera = dict(tipo="camera", erro_px=errors, estado=["estimada" if e is None else "medida" for e in errors])
    result.write_text(json.dumps(dict(formato=engine.FORMAT, tamanho=[64, 48], fps=30,
                                      primeiro_quadro=0, quadros=len(errors), areas={"Camera": camera})))
    assert engine.summarize(result)["areas"]["Camera"]["median_error_px"] == expected


def test_model_must_match_size_and_hash(tmp_path):
    good = b"weights"
    row = dict(url="https://x/y", path="a/b.pt", size=7, sha256=hashlib.sha256(good).hexdigest())
    for body in (b"weighty", b"short", good + b"tail"):
        with pytest.raises(ValueError):
            models.fetch(row, tmp_path, lambda *a, body=body, **k: io.BytesIO(body))
        assert not any(p.is_file() for p in tmp_path.rglob("*"))
    with pytest.raises(ValueError):
        models.fetch(dict(row, url="http://x/y"), tmp_path)
    models.fetch(row, tmp_path, lambda *a, **k: io.BytesIO(good))
    assert (tmp_path / "a/b.pt").read_bytes() == good


def test_catalog_is_pinned():
    for m in models.catalog():
        assert m["url"].startswith("https://") and len(m["sha256"]) == 64 and m["size"] > 0 and m["license"]
        assert not m["path"].startswith("/") and ".." not in m["path"] and "/resolve/main/" not in m["url"]


def test_long_range_and_late_marks():
    for length in (0, 625, 12000):
        assert '--ponto' in command(frames=length, points=[[610, 50, 80]])
    with pytest.raises(ValueError):
        command(frames=610, points=[[610, 50, 80]])

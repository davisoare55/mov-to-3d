"""Mac-only document format, exercised without an installed GUI or model weights."""
import json
from pathlib import Path
import sys
from zipfile import BadZipFile, ZipFile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import mac_project as project  # noqa: E402


@pytest.fixture
def scene(tmp_path):
    folder = tmp_path / "Vídeos"
    folder.mkdir()
    video = folder / "cena.mov"
    video.write_bytes(b"private video")
    result = folder / "take.json"
    result.write_text(json.dumps(dict(formato="mov-to-3d-areas/1", quadros=3, areas={
        "Mao": dict(estado=["medida", "ausente", "medida"], pontos=[1, None, 2]),
        "Corpo": dict(mhr=dict(arquivo="take.mhr.npz"))})))
    (folder / "take.mhr.npz").write_bytes(b"mesh")
    request = dict(document=dict(session=dict(video=str(video), frame=1, names="can", pins=[[1, 2]])), files={"result.json": str(result)})
    path = folder / "take.mov3d"
    project.save(path, request)
    return path, request


def test_round_trip_and_relocation(scene, tmp_path):
    path, req = scene
    before = Path(req["files"]["result.json"]).read_bytes()
    moved = path.parent.rename(tmp_path / "Outro local") / path.name
    with ZipFile(moved) as z:
        assert sorted(z.namelist()) == ["project.json", "result.json", "take.mhr.npz"]
    work = tmp_path / "work"
    obj = project.read(moved, work)
    assert (obj["format"], obj["version"], obj["system"]) == ("mov3d", 1, "mac")
    assert (moved.parent / obj["relative"]).read_bytes() == b"private video"
    assert not Path(obj["session"]["video"]).exists()
    assert (work / "result.json").read_bytes() == before
    assert (work / "take.mhr.npz").read_bytes() == b"mesh"
    assert obj["session"]["pins"] == [[1, 2]]


def test_missing_video_and_no_result(scene, tmp_path):
    path, req = scene
    req["files"] = {}
    project.save(path, req)
    Path(req["document"]["session"]["video"]).rename(tmp_path / "elsewhere.mov")
    doc = project.read(path, tmp_path / "work")
    assert doc["session"]["result"] is None
    assert not (path.parent / doc["relative"]).exists() and not Path(doc["session"]["video"]).exists()


@pytest.mark.parametrize("header", [{"system":"windows"}, {}])
def test_windows_untouched(tmp_path, header):
    path = tmp_path / "win.mov3d"
    with ZipFile(path,"w") as z:
        z.writestr("project.json", json.dumps({"format":"mov3d","version":1,**header}))
        z.writestr("objects.json", "{}")
    raw = path.read_bytes()
    with pytest.raises(project.WindowsProject):
        project.read(path,tmp_path / "work")
    assert path.read_bytes() == raw and not (tmp_path / "work").exists()


def test_bad_and_escaping_files(scene, tmp_path):
    path, _ = scene
    with ZipFile(path,"a") as z:
        z.writestr("../escaped", "x")
    with pytest.raises(ValueError):
        project.read(path,tmp_path / "work")
    assert not (tmp_path / "escaped").exists()
    path.write_bytes(path.read_bytes()[:40])
    with pytest.raises(BadZipFile):
        project.read(path,tmp_path / "work")


def test_save_interrupted_then_retry(scene, tmp_path, monkeypatch):
    path, req = scene
    original = path.read_bytes()
    def fail(*args):
        raise TimeoutError
    with monkeypatch.context() as m:
        m.setattr(project.os, "replace", fail)
        with pytest.raises(TimeoutError):
            project.save(path,req)
    assert original == path.read_bytes()
    req["document"]["session"]["frame"] = 2
    project.save(path,req)
    assert project.read(path,tmp_path / "work")["session"]["frame"] == 2


def test_recovery_preserves_layers_and_corners_without_touching_original(scene, tmp_path):
    original, req = scene
    old = original.read_bytes()
    copy = tmp_path / "Auto.mov3d"
    session = req["document"]["session"]
    session.update(colors={"Mao": 2}, corners=[[0.1, 0.2], [0.9, 0.2]], trails=True)
    project.save(copy, req)
    with ZipFile(copy) as archive:
        restored = json.loads(archive.read("project.json"))["session"]
        assert restored["colors"] == session["colors"]
        assert restored["corners"] == session["corners"]
        assert restored["trails"] is True
    assert original.read_bytes() == old

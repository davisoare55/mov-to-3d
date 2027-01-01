import hashlib
import pytest
from mov_to_3d import models as m


@pytest.fixture
def files(tmp_path, monkeypatch):
    rows = [dict(path=p, size=1, sha256=hashlib.sha256(b"x").hexdigest(), license="test")
            for p in ("face.task", "depth/config", "depth/weights")]
    monkeypatch.setattr(m, "catalog", lambda: rows)
    monkeypatch.setattr(m, "models_dir", lambda: tmp_path)
    monkeypatch.setattr(m, "shrink", lambda *args: None)
    return tmp_path


def test_selection(files):
    assert [row["path"] for row in m.selected(["depth"])] == ["depth/config", "depth/weights"]
    assert len(m.selected()) == 3


@pytest.mark.parametrize("bad", [[], ["depth","unknown"], ["../weights"]])
def test_refuse(files, bad):
    with pytest.raises(ValueError):
        m.install(groups=bad)
    assert not list(files.iterdir())


@pytest.mark.parametrize("error", [TimeoutError, PermissionError, InterruptedError])
def test_resume(files, monkeypatch, error):
    calls = []
    def fetch(row, root):
        calls.append(row["path"])
        if len(calls) == 2:
            raise error()
        dest = root / row["path"]
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(b"x")
    monkeypatch.setattr(m,"fetch",fetch)
    with pytest.raises(error):
        m.install(groups=["depth"])
    m.install(groups=["depth"])
    assert calls == ["depth/config","depth/weights","depth/weights"]
    assert m.status(True) == ["face.task"]
    (files/"depth/config").write_bytes(b"z")
    m.install(groups=["depth"])
    assert calls[-1] == "depth/config" and not m.status(True,["depth"])

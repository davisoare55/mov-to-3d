"""The folder chosen in the Windows installer and the naming step on an NVIDIA card."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(code, **extra):
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'src'}{os.pathsep}{ROOT / 'src/mov_to_3d_engine'}", **extra}
    env.pop("MOV_TO_3D_MODELS", None)
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout.split()


def test_engine_and_tracking_follow_the_chosen_folder(tmp_path):
    code = "from mov_to_3d import engine; import areas_host; print(engine.SUPPORT, engine.models_dir(), areas_host.support(), 'MOV_TO_3D_HOME' in engine.KEEP)"
    home = str(tmp_path / "MOVto3D")
    assert read(code, MOV_TO_3D_HOME=home) == [home, str(Path(home) / "models"), home, "True"]


def test_windows_sources_are_all_compiled():
    build = (ROOT / "windows/build.cmd").read_text()
    ci = (ROOT / ".github/workflows/ci.yml").read_text()
    for text in (build, ci):
        assert "/out:MOV3D.exe Start.cs App.cs" in text and "/win32icon:MOV3D.ico" in text
    listed = {part.split(",")[0].split(":", 1)[1] for part in build.split() if part.startswith("/resource:")}
    ours = {p.name for p in (ROOT / "windows").iterdir()
            if p.suffix in {".cs", ".cjs", ".js", ".ico"} and ".test." not in p.name}
    assert ours <= listed, json.dumps(sorted(ours - listed))


def test_second_body_reader_keeps_a_fixed_output_and_joins_boxes_itself():
    """A net output that grows between frames ends the process in OpenCV on Windows."""
    import sys

    import numpy as np

    sys.path.insert(0, str(ROOT / "src/mov_to_3d_engine"))
    try:
        import areas_second as second
    finally:
        sys.path.pop(0)
    assert all(len(old) == len(new) for old, new in second.FIXED)
    box = np.array([[0, 0, 10, 10, .85], [1, 0, 11, 10, .95], [50, 50, 60, 60, .9], [0, 0, 10, 10, .5]])
    assert second.lone(box) == [1, 2]
    assert second.lone(box[3:]) == []


def test_engine_list_brings_the_nvidia_libraries_that_torch_needs():
    text = (ROOT / "windows/cuda-engine.txt").read_text()
    assert text.startswith("--extra-index-url https://download.pytorch.org/whl/cu132")
    for name in ("cuda-toolkit", "cudnn-cu13", "cublas", "cusparselt-cu13"):
        assert name in text
    assert "--index-strategy unsafe-best-match" in (ROOT / "windows/engine-setup.ps1").read_text()


def test_vision_environment_finds_its_own_nvidia_libraries_first(tmp_path, monkeypatch):
    """PyTorch leaves its cuDNN on PATH; the other environment must not mix it with its own."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("areas_host_alone", ROOT / "src/mov_to_3d_engine/areas_host.py")
    host = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(host)
    own = tmp_path / "Lib/site-packages/nvidia"
    monkeypatch.setenv("MOV_TO_3D_SAM31_PYTHON", str(tmp_path / "Scripts/python.exe"))
    monkeypatch.setenv("PATH", "torch-cudnn")
    monkeypatch.setattr(host, "WINDOWS", True)
    assert host.vision_env()["PATH"] == "torch-cudnn"
    own.mkdir(parents=True)
    path = host.vision_env()["PATH"].split(os.pathsep)
    assert path == [str(own / "cudnn/bin"), str(own / "cu13/bin/x86_64"), "torch-cudnn"]
    monkeypatch.setattr(host, "WINDOWS", False)
    assert host.vision_env()["PATH"] == "torch-cudnn"

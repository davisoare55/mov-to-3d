"""The Windows installer picks the NVIDIA builds only for a card and driver able to run them."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SHELL = shutil.which("pwsh")
pytestmark = pytest.mark.skipif(sys.platform == "win32" or not SHELL, reason="Needs PowerShell and stand-in programs")


def setup(tmp_path, smi, broken=False):
    """Run the real script with stand-ins for uv, Python and nvidia-smi. Returns its output and the uv calls."""
    (tmp_path / "windows").mkdir()
    shutil.copy(ROOT / "windows/engine-setup.ps1", tmp_path / "windows")

    def program(path, text):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\n" + text)
        path.chmod(0o755)

    program(tmp_path / "uv.exe", f'printf "%s\\n" "$*" >> "{tmp_path}/calls"\ncase "$*" in *cuda-engine*) touch "{tmp_path}/cuda";; sync*) rm -f "{tmp_path}/cuda";; esac\n')
    for env in (".venv", ".venv-sam31"):
        program(tmp_path / env / "Scripts/python.exe", f'[ ! -f "{tmp_path}/cuda" ]\n' if broken else "exit 0\n")
    if smi is not None:
        program(tmp_path / "bin/nvidia-smi", smi)
    env = dict(os.environ, PATH=f"{tmp_path / 'bin'}:/usr/bin:/bin")
    done = subprocess.run([SHELL, "-NoProfile", "-NonInteractive", "-File", tmp_path / "windows/engine-setup.ps1"], capture_output=True, text=True, timeout=60, env=env)
    return done, (tmp_path / "calls").read_text()


@pytest.mark.parametrize("smi, note", [
    ("echo '580.82, 7.5'", None),                                   # GTX 16
    ("echo '620.10, 12.0'", None),                                  # RTX 50
    ("echo '610.10, 6.1'\necho '610.10, 8.9'", None),               # an old card beside a new one
    ("echo '566.36, 8.6'", "driver"),
    ("echo '580.82, 6.1'", "card"),                                 # GTX 10
    ("echo 'Field \"compute_cap\" is not a valid field to query.'\nexit 2", "driver"),
    ("exit 9", "driver"),
])
def test_only_a_card_and_driver_that_can_run_them_get_the_nvidia_builds(tmp_path, smi, note):
    done, calls = setup(tmp_path, smi + "\n")
    assert done.returncode == 0, done.stdout + done.stderr
    lines = done.stdout.splitlines()
    assert ("cuda-engine.txt" in calls, "cuda-vision.txt" in calls) == (not note, not note)
    assert [x for x in lines if x.startswith("NOTE")] == ([f"NOTE {note}"] if note else [])
    assert ("STEP 3 4 NVIDIA" in lines) == (not note) and "STEP 4 4 Check" in lines


def test_without_nvidia_nothing_is_said(tmp_path):
    done, calls = setup(tmp_path, None)
    assert done.returncode == 0 and "NOTE" not in done.stdout and "cuda" not in calls


def test_a_card_that_fails_the_check_goes_back_to_the_processor(tmp_path):
    done, calls = setup(tmp_path, "echo '580.82, 8.0'\n", broken=True)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "NOTE failed" in done.stdout and calls.count("sync") == 4

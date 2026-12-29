"""One cancellable local worker process, including its FFmpeg subprocess."""
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time


def _worker_environment():
    if sys.platform != "darwin":
        return None
    # Finder launches Blender without the Homebrew directories normally added by the shell.
    env = os.environ.copy()
    # Limit numerical workers only, never the live Blender process.
    env.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    paths = env.get("PATH", os.defpath).split(os.pathsep)
    for directory in ("/opt/homebrew/bin", "/usr/local/bin"):
        if directory not in paths and Path(directory).is_dir():
            paths.append(directory)
    env["PATH"] = os.pathsep.join(paths)
    return env


class Job:
    def __init__(self, command, timeout):
        self.log = tempfile.TemporaryFile()
        try:
            self.process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=self.log,
                                            stderr=self.log, start_new_session=os.name != "nt",
                                            env=_worker_environment())
        except OSError:
            self.log.close()
            raise
        self.deadline = time.monotonic()+timeout

    def poll(self):
        code = self.process.poll()
        if code is None and time.monotonic() >= self.deadline:
            self.cancel()
            raise TimeoutError("O rastreio excedeu o tempo limite")
        return code

    def cancel(self):
        if self.process.poll() is None:
            if os.name == "nt":
                subprocess.run(["taskkill","/PID",str(self.process.pid),"/T","/F"],
                               stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=False)
            else:
                try:
                    os.killpg(self.process.pid,signal.SIGKILL)
                except ProcessLookupError:
                    pass
        self.process.wait()

    def close(self):
        self.log.close()

    def tracking_progress(self):
        if not hasattr(os, "pread"):
            return None
        size = os.fstat(self.log.fileno()).st_size
        start = max(0, size - 8192)
        tail = os.pread(self.log.fileno(), size - start, start)
        matches = re.findall(rb"(?m)^TA_PROGRESS (\d+) (\d+) (\d+)\r?$", tail)
        return tuple(map(int, matches[-1])) if matches else None

    def message(self):
        self.log.seek(max(0,self.log.seek(0,os.SEEK_END)-2000))
        output = self.log.read().decode(errors="replace")
        return "\n".join(line for line in output.splitlines() if not line.startswith("TA_PROGRESS ")).strip()


def engine_root():
    """Repository folder: add-on preference, environment variable or the checkout holding this file."""
    options = [os.environ.get("MOV_TO_3D_ROOT"), Path(__file__).resolve().parents[2]]
    if __package__:
        import bpy
        addon = bpy.context.preferences.addons.get(__package__)
        options.insert(0, bpy.path.abspath(addon.preferences.root) if addon and addon.preferences else None)
    for option in options:
        if option and (Path(option) / "src/mov_to_3d_engine/areas.py").is_file():
            return Path(option)
    raise ValueError("Informe a pasta do MOV to 3D nas preferências do add-on")


def worker_python(configured=""):
    """Explicit interpreter, or the engine environment created by scripts/setup.sh."""
    import shutil
    return shutil.which(configured or os.environ.get("MOV_TO_3D_PYTHON") or str(engine_root() / (".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python")))

"""One background job at a time, each in its own private folder."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import threading
import time
import uuid

from . import engine

FILES = dict(result="areas.json", gaussians="scene.ta4d", gaussians_light="scene-light.ta4d", blender="scene.blend",
             after="scene.jsx", fusion="scene.setting", fusion_measured="scene-measured.setting")
STAGES = ("", "reading the video", "analysing the scene", "solving motion", "saving")


class Jobs:
    def __init__(self, allowed, output, timeout=None):
        self.allowed = [Path(p).expanduser().resolve(strict=True) for p in allowed]
        self.output = Path(output).expanduser().resolve()
        self.output.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.timeout, self.process, self.current, self.lock = timeout, None, None, threading.Lock()

    def video(self, path):
        """Real path after symlinks, only inside the folders the user allowed."""
        if not self.allowed:
            raise ValueError("No folder is allowed. The user must start the server with --allow /path/to/videos")
        path = Path(path).expanduser().resolve()
        # One answer for missing and forbidden files, so nobody can probe the disk.
        if not path.is_file() or not any(path.is_relative_to(root) for root in self.allowed):
            raise ValueError("Video not found inside the allowed folders: " + ", ".join(map(str, self.allowed)))
        return engine.video_file(path)

    def folder(self, job):
        if not re.fullmatch(r"[0-9a-f]{12}", job or ""):
            raise ValueError("Unknown job")
        path = self.output / job
        if path.is_symlink() or (path / "job.json").is_symlink() or not (path / "job.json").is_file():
            raise ValueError("Unknown job")
        return path

    def record(self, job):
        return json.loads((self.folder(job) / "job.json").read_text())

    def write(self, folder, data):
        tmp = folder / ".job.tmp"
        tmp.write_text(json.dumps(data, indent=1))
        os.replace(tmp, folder / "job.json")

    def start(self, folder, data, step, command):
        """Called with the lock held."""
        if self.process and self.process.poll() is None:
            raise ValueError(f"Job {self.current} is still running. Wait for it or cancel it")
        (folder / ".cancelled").unlink(missing_ok=True)
        with open(folder / f"{step}.log", "wb") as log:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=log, env=engine.environment(),
                                       cwd=folder, start_new_session=True, **engine.background())
        self.process, self.current = process, data["job_id"]
        data.update(step=step, state="running", started=time.time())
        self.write(folder, data)
        threading.Thread(target=self.watch, args=(process, folder, dict(data)), daemon=True).start()
        return self.describe(data["job_id"])

    def watch(self, process, folder, data):
        try:
            code = process.wait(self.timeout)
            data["state"] = "done" if code == 0 else "failed"
        except subprocess.TimeoutExpired:
            self.kill(process)
            data["state"] = "timed out"
        if (folder / ".cancelled").exists():
            (folder / ".cancelled").unlink()
            data["state"] = "cancelled"
        data["seconds"] = round(time.time() - data["started"], 1)
        self.write(folder, data)

    @staticmethod
    def kill(process):
        """The whole group: workers started by the engine must not outlive it."""
        if engine.WINDOWS:
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, check=False, timeout=30, **engine.quiet())
            return
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(5)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            pass
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass

    def track(self, video, reference_job=None, **options):
        video = self.video(video)
        if "reference" in options:
            raise ValueError("Pass a completed job ID, not a file path")
        if reference_job is not None:
            folder, record, _ = self.ready(reference_job)
            if record.get("state") != "done" or (folder / "areas.json").is_symlink():
                raise ValueError("Reference job must be complete")
            options["reference"] = folder / "areas.json"
        job = uuid.uuid4().hex[:12]
        folder = self.output / job
        command = engine.track_command(video, folder / "areas.json", **options)
        kept = {k: v for k, v in options.items() if k != "reference"} | ({"reference_job": reference_job} if reference_job else {})
        with self.lock, self.fresh(folder):
            return self.start(folder, dict(job_id=job, video=str(video), options=kept), "tracking", command)

    @contextmanager
    def fresh(self, folder):
        """A new folder that does not stay behind when the job cannot start."""
        folder.mkdir(mode=0o700)
        try:
            yield
        except (ValueError, OSError):
            shutil.rmtree(folder)
            raise

    def refine(self, job, ground="auto", motion=None, targets=()):
        """The same tracking with another floor, motion or targets. The cache makes it quick, and the first result stays."""
        _, data, video = self.ready(job)
        if not data.get("options"):
            raise ValueError("This result does not carry its settings. Track the range again")
        return self.track(video, **data["options"] | dict(ground=ground, motion=motion or {}, targets=list(targets)))

    def adopt(self, video, result):
        """A copy of a saved result, with the body mesh beside it. The original files are only read."""
        video, result = self.video(video), Path(result).expanduser().resolve(strict=True)
        if result.suffix.lower() != ".json" or not 0 < result.stat().st_size <= 512 * 1024**2:
            raise ValueError("Choose a saved MOV.3D result")
        mhr = (engine.load_result(result)["areas"].get("Corpo") or {}).get("mhr") or {}
        job = uuid.uuid4().hex[:12]
        folder = self.output / job
        with self.lock, self.fresh(folder):
            shutil.copyfile(result, folder / "areas.json")
            mesh = result.parent / Path(str(mhr.get("arquivo") or "")).name
            if mesh.suffix == ".npz" and mesh.is_file():
                shutil.copyfile(mesh, folder / mesh.name)
            self.write(folder, dict(job_id=job, video=str(video), step="tracking", state="done", started=time.time(), seconds=0))
        return self.describe(job)

    def ready(self, job):
        """Folder, record and video of a finished tracking. The video is checked again: it may have moved."""
        folder, data = self.folder(job), self.record(job)
        if (folder / "areas.json").is_symlink() or not (folder / "areas.json").is_file():
            raise ValueError("This job has no tracking result yet")
        if data["step"] == "tracking" and data["state"] != "done":
            raise ValueError("Tracking must finish successfully first")
        return folder, data, self.video(data["video"])

    def splats(self, job, light=False):
        with self.lock:
            folder, data, video = self.ready(job)
            output = folder / FILES["gaussians_light" if light else "gaussians"]
            if output.exists():
                raise ValueError("This job already has gaussians")
            return self.start(folder, data, "gaussians", engine.splats_command(video, folder / "areas.json", output, light))

    def blender(self, job):
        with self.lock:
            folder, data, video = self.ready(job)
            output = folder / "scene.blend"
            splats = next((f for k in ("gaussians", "gaussians_light") if (f := folder / FILES[k]).is_file()), None)
            if output.exists():
                raise ValueError("This job already has a Blender scene")
            return self.start(folder, data, "blender", engine.blender_command(video, folder / "areas.json", output, splats))

    def compositor(self, job, editor, estimates=None):
        with self.lock:
            if editor not in engine.COMPOSITORS:
                raise ValueError("Choose after or fusion")
            folder, data, video = self.ready(job)
            output = folder / FILES["fusion_measured" if editor == "fusion" and estimates is False else editor]
            return self.start(folder, data, editor, engine.compositor_command(editor, folder / "areas.json", output, video, estimates))

    def cancel(self, job):
        self.folder(job)
        if job != self.current or not self.process or self.process.poll() is not None:
            raise ValueError("This job is not running")
        (self.folder(job) / ".cancelled").touch()
        self.kill(self.process)
        for _ in range(50):
            if self.record(job)["state"] != "running":
                break
            time.sleep(.1)
        return self.describe(job)

    def close(self):
        if self.process and self.process.poll() is None:
            self.kill(self.process)

    def describe(self, job):
        folder, data = self.folder(job), self.record(job)
        live = job == self.current and self.process and self.process.poll() is None
        state = data["state"] if live or data["state"] != "running" else "finishing" if job == self.current else "interrupted"
        log = folder / f"{data['step']}.log"
        text = ""
        if state == "running" and log.is_file() and not log.is_symlink():
            with log.open("rb") as stream:
                stream.seek(max(0, os.fstat(stream.fileno()).st_size - 6000))
                text = stream.read(6000).decode(errors="replace")
        stages = re.findall(r"STUDIO_STAGE=([1-4])", text)
        out = dict(job_id=job, step=data["step"], state=state, video=data["video"], seconds=data.get("seconds") or round(time.time() - data["started"], 1),
                   files={k: str(folder / f) for k, f in FILES.items() if (folder / f).is_file() and not (folder / f).is_symlink()})
        if state == "running" and stages:
            out["stage"] = STAGES[int(stages[-1])]
        if state in ("failed", "timed out"):
            out["diagnostic"] = "Inspect the step log locally in the job folder. Review private details before sharing."
        return out

    def list(self):
        found = [p.parent.name for p in self.output.glob("*/job.json") if re.fullmatch(r"[0-9a-f]{12}", p.parent.name)]
        rows = [self.describe(j) for j in found]
        return sorted(rows, key=lambda r: self.record(r["job_id"])["started"], reverse=True)[:50]

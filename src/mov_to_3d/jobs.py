"""One background job at a time, each in its own private folder."""
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import time
import uuid

from . import engine

STAGES = ("", "reading the video", "analysing the scene", "solving motion", "saving")


class Jobs:
    def __init__(self, allowed, output, timeout=7200):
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
        if path.is_symlink() or not (path / "job.json").is_file():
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
                                       cwd=folder, start_new_session=True)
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
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(5)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            pass
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass

    def track(self, video, **options):
        video = self.video(video)
        job = uuid.uuid4().hex[:12]
        folder = self.output / job
        command = engine.track_command(video, folder / "areas.json", **options)
        with self.lock:
            folder.mkdir(mode=0o700)
            try:
                return self.start(folder, dict(job_id=job, video=str(video)), "tracking", command)
            except (ValueError, OSError):
                for f in folder.iterdir():
                    f.unlink()
                folder.rmdir()
                raise

    def ready(self, job):
        """Folder, record and video of a finished tracking. The video is checked again: it may have moved."""
        folder, data = self.folder(job), self.record(job)
        if not (folder / "areas.json").is_file():
            raise ValueError("This job has no tracking result yet")
        return folder, data, self.video(data["video"])

    def splats(self, job, light=False):
        with self.lock:
            folder, data, video = self.ready(job)
            output = folder / "scene.ta4d"
            if output.exists():
                raise ValueError("This job already has gaussians")
            return self.start(folder, data, "gaussians", engine.splats_command(video, folder / "areas.json", output, light))

    def blender(self, job):
        with self.lock:
            folder, data, video = self.ready(job)
            output, splats = folder / "scene.blend", folder / "scene.ta4d"
            if output.exists():
                raise ValueError("This job already has a Blender scene")
            return self.start(folder, data, "blender", engine.blender_command(video, folder / "areas.json", output, splats if splats.is_file() else None))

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
                   files={k: str(folder / f) for k, f in (("result", "areas.json"), ("gaussians", "scene.ta4d"), ("blender", "scene.blend")) if (folder / f).is_file()})
        if state == "running" and stages:
            out["stage"] = STAGES[int(stages[-1])]
        if state in ("failed", "timed out"):
            out["diagnostic"] = "Inspect the step log locally in the job folder. Review private details before sharing."
        return out

    def list(self):
        found = [p.parent.name for p in self.output.glob("*/job.json") if re.fullmatch(r"[0-9a-f]{12}", p.parent.name)]
        rows = [self.describe(j) for j in found]
        return sorted(rows, key=lambda r: self.record(r["job_id"])["started"], reverse=True)[:50]

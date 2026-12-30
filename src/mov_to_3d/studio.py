"""The full MOV.3D window for Windows: a page served only to this computer, on top of the same jobs and exporters as the Mac."""
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import socketserver
import subprocess
import sys
import threading
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen
import webbrowser

import cv2
import numpy as np

from . import __version__, engine
from .jobs import FILES, Jobs
from .scene_view import View

STRIP = 12  # Pictures along the ruler.
IDLE = 30 * 60  # Seconds of the server running with nobody asking and nothing working. A sleeping computer does not count.
TRACK = {"start_frame", "frames", "areas", "people", "names", "quality", "automatic", "surfaces", "points", "focal_px", "ground",
         "profile", "recovery", "focal_mm", "solids", "deformable", "flexible", "share", "maps", "anchor_check", "fine_depth",
         "reference_job", "motion", "targets"}
PICK = """import sys, tkinter
from tkinter import filedialog
root = tkinter.Tk(); root.withdraw(); root.attributes("-topmost", True)
sys.stdout.buffer.write(filedialog.askopenfilename(parent=root, filetypes=[(sys.argv[1], sys.argv[2])]).encode())"""


def same(a, b):
    with a.open("rb") as x, b.open("rb") as y:
        return a.stat().st_size == b.stat().st_size and all(p == q for p, q in zip(iter(lambda: x.read(1 << 20), b""), iter(lambda: y.read(1 << 20), b"")))


class Studio:
    def __init__(self, output):
        self.jobs, self.lock, self.views, self.captures = Jobs([], output), threading.Lock(), OrderedDict(), OrderedDict()
        self.quiet = 0
        self.models, self.setup, self.picking, self.chained, self.lengths = "", None, threading.Lock(), set(), {}
        self.strips, self.asked = OrderedDict(), self.jobs.output / "open.json"
        for row in self.jobs.list():  # Results opened before may show their own video again.
            self.allow(row["video"])

    def allow(self, video):
        path = Path(video)
        if path.is_file() and path.parent not in self.jobs.allowed:
            self.jobs.allowed.append(path.resolve().parent)

    def working(self):
        return self.models.startswith("↓") or any(row["state"] in ("running", "finishing") for row in self.jobs.list())

    def state(self):
        rows = self.jobs.list()
        for row in rows:
            row["name"], row["options"] = Path(row["video"]).name, self.jobs.record(row["job_id"]).get("options")
            if row["state"] == "running":
                row["progress"] = self.progress(row["job_id"], row["step"])
        if self.setup is None or not self.setup["ready"]:
            self.setup = engine.doctor()
        return dict(jobs=rows, setup=self.setup, models=self.models, version=__version__, open=self.asked.is_file())

    def progress(self, job, step):
        text = (self.jobs.folder(job) / f"{step}.log").read_text(errors="replace")
        stage, work = re.findall(r"STUDIO_STAGE=([1-4])", text), re.findall(r"STUDIO_WORK=([^|\n]*)\|([^|\n]*)\|(\d+)\|(\d+)", text)
        done = re.findall(r"TA4D_PROGRESS=([\d.]+)", text)
        chained = job in self.chained  # Tracking has 4 steps. The gaussians that follow it are the fifth.
        return dict(stage=5 if chained and step == "gaussians" else int(stage[-1]) if stage else 0, stages=5 if chained else 4,
                    work=work[-1] if work else None, percent=float(done[-1]) if done else None)

    def ask_file(self, kind, pattern):
        if not self.picking.acquire(blocking=False):
            raise ValueError("The file window is already open")
        try:
            return subprocess.run([sys.executable, "-c", PICK, kind, pattern], capture_output=True, **engine.quiet()).stdout.decode()
        finally:
            self.picking.release()

    def pick(self):
        """A normal file window. Choosing a file there is what allows its folder."""
        out = self.ask_file("Video", " ".join("*" + e for e in sorted(engine.VIDEO)))
        return self.opened(out) if out else {}

    def opened(self, path):
        video = engine.video_file(path)
        self.allow(video)
        return dict(name=video.name, **engine.inspect_video(video))

    def drop(self, name, body, size):
        """A video dropped on the page: a browser gives only its bytes, so they are kept next to the results."""
        name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name.replace("\\", "/").split("/")[-1]).strip(" .")
        path = Path(name[-120:])
        engine.video_kind(path)
        folder = self.jobs.output / "videos"
        folder.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(folder).free < size + (1 << 30):
            raise ValueError("There is not enough free space to copy this video")
        tmp = folder / f"{secrets.token_hex(8)}.tmp"
        try:
            with tmp.open("xb") as f:
                left = size
                while left:
                    block = body.read(min(left, 1 << 20))
                    if not block:
                        raise ValueError("The video did not arrive whole. Drop it again")
                    f.write(block)
                    left -= len(block)
            with self.lock:
                n = 1
                while (to := folder / f"{path.stem}{f' {n}' if n > 1 else ''}{path.suffix}").exists() and not same(to, tmp):
                    n += 1
                if not to.exists():
                    os.replace(tmp, to)
        finally:
            tmp.unlink(missing_ok=True)
        return self.opened(to)

    def open_result(self, video):
        """A result saved before, from this or another computer, over the video that is open now."""
        out = self.ask_file("MOV.3D", "*.json")
        return self.jobs.adopt(video, out) if out else {}

    def session(self, data=None):
        """The window comes back as it was. The address changes each time, so the browser cannot keep this."""
        path = self.jobs.output / "session.json"
        if data is not None:
            if not isinstance(data, dict):
                raise ValueError("Unknown session")
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data), encoding="utf-8")
            os.replace(tmp, path)
            return {}
        try:
            asked = json.loads(self.asked.read_text(encoding="utf-8"))["video"]
            self.asked.unlink()
            return dict(video=self.opened(asked), asked=True)
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError):
            self.asked.unlink(missing_ok=True)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            video = self.jobs.video(data["video"])
            return data | dict(video=dict(name=video.name, **engine.inspect_video(video)))
        except (OSError, ValueError, KeyError, TypeError):
            return {}  # Never opened, or the video moved: start clean.

    def length(self, video):
        if video not in self.lengths:
            self.lengths[video] = engine.inspect_video(video)["frames"]
        return self.lengths[video]

    def scene(self, job):
        return self.view(job).index | dict(total=self.length(self.jobs.record(job)["video"]))

    def track(self, video, gaussians=True, light=False, **options):
        if unknown := set(options) - TRACK:
            raise ValueError("Unknown options: " + ", ".join(sorted(unknown)))
        return self.follow(self.jobs.track(video, **options), gaussians, light)

    def refine(self, job, gaussians=True, light=False, **options):
        return self.follow(self.jobs.refine(job, **options), gaussians, light)

    def follow(self, row, gaussians, light):
        if gaussians:
            self.chained.add(row["job_id"])
            threading.Thread(target=self.then_splats, args=(row["job_id"], self.jobs.process, light), daemon=True).start()
        return row

    def then_splats(self, job, process, light):
        process.wait()
        for _ in range(100):
            state = self.jobs.record(job)["state"]
            if state != "running":
                break
            threading.Event().wait(.1)
        if state == "done":
            try:
                self.jobs.splats(job, light)
            except ValueError:
                pass  # Another job started first. The button still offers it.

    def install_models(self, accept):
        from .models import install
        if accept is not True:
            raise ValueError("Read THIRD_PARTY.md and accept the model licences first")
        if self.models.startswith("↓"):
            raise ValueError("The models are already downloading")
        self.models = "↓"

        def run():
            try:
                install(lambda text: setattr(self, "models", "↓ " + text))
                self.models, self.setup = "", None
            except (OSError, ValueError) as e:
                self.models = f"! {e}"
        threading.Thread(target=run, daemon=True).start()
        return {}

    def view(self, job):
        path = self.jobs.ready(job)[0] / "areas.json"
        with self.lock:
            key = job, path.stat().st_mtime_ns
            if key not in self.views:
                self.views[key] = View(path)
                while len(self.views) > 2:
                    self.views.popitem(last=False)
            self.views.move_to_end(key)
            return self.views[key]

    def frame(self, video, n, side=1280):
        """The exact frame as JPEG, whatever the codec. Reading on is faster and safer than seeking."""
        video = str(self.jobs.video(video))
        with self.lock:
            cap, at = self.captures.pop(video, (None, 0))
            if cap is None:
                cap = cv2.VideoCapture(video)
            if n < at or n > at + 90:
                from mov_to_3d_engine.areas_clip import seek
                at = n if seek(cap, n, video) else 0
            ok = True
            while ok and at < n:
                ok, at = cap.grab(), at + 1
            ok, image = cap.read() if ok else (False, None)
            self.captures[video] = cap, at + 1
            while len(self.captures) > 2:
                self.captures.popitem(last=False)[1][0].release()
        if not ok:
            raise ValueError("This frame could not be read")
        scale = side / max(image.shape[:2])
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 86])[1].tobytes()

    def strip(self, video):
        """The whole video in one wide picture, for the ruler."""
        video = str(self.jobs.video(video))
        key = video, Path(video).stat().st_mtime_ns
        if key not in self.strips:
            from mov_to_3d_engine.areas_clip import seek
            cap, wide, high = cv2.VideoCapture(video), 150, 92
            out = np.full((high, wide * STRIP, 3), 38, np.uint8)
            try:
                n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                for i in range(STRIP):
                    if not seek(cap, int(n * (i + .5) / STRIP), video):
                        break
                    ok, image = cap.read()
                    if not ok:
                        break
                    h, w = image.shape[:2]
                    k = max(wide / w, high / h)
                    image = cv2.resize(image, (max(wide, round(w * k)), max(high, round(h * k))), interpolation=cv2.INTER_AREA)
                    y, x = (image.shape[0] - high) // 2, (image.shape[1] - wide) // 2
                    out[:, i * wide:(i + 1) * wide] = image[y:y + high, x:x + wide]
            finally:
                cap.release()
            self.strips[key] = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
            while len(self.strips) > 6:
                self.strips.popitem(last=False)
        return self.strips[key]

    def gaussians(self, job, light=False):
        self.chained.discard(job)
        return self.jobs.splats(job, light)

    def export(self, job, editor, estimates=None):
        return self.jobs.blender(job) if editor == "blender" else self.jobs.compositor(job, editor, estimates)

    def reveal(self, job):
        folder = str(self.jobs.folder(job))
        subprocess.Popen(["explorer", folder] if engine.WINDOWS else ["open", folder])
        return {}


def handler(studio, key, port):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    actions = dict(pick=studio.pick, track=studio.track, refine=studio.refine, gaussians=studio.gaussians, export=studio.export,
                   open_result=studio.open_result, session=studio.session, cancel=studio.jobs.cancel, reveal=studio.reveal, models=studio.install_models)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def send(self, body, kind="application/json", code=200, **headers):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).replace("NaN", "null").encode()
            self.send_response(code)
            for name, value in {"Content-Type": kind, "Content-Length": len(body), "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                                "Referrer-Policy": "no-referrer", "Content-Security-Policy":
                                "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; "
                                "img-src 'self' blob: data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'", **headers}.items():
                self.send_header(name.replace("_", "-"), str(value))
            self.end_headers()
            self.wfile.write(body)

        def allowed(self):
            """Only this window: right address, right key, and no other site asking."""
            cookie = re.search(r"(?:^|;\s*)mov3d=([\w-]+)", self.headers.get("Cookie") or "")
            origin = self.headers.get("Origin")
            return (self.headers.get("Host") in hosts and (origin is None or origin.removeprefix("http://") in hosts)
                    and cookie and secrets.compare_digest(cookie[1], key))

        def do_GET(self):
            url = urlsplit(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path == "/" and self.headers.get("Host") in hosts and secrets.compare_digest(q.get("k", "").encode(), key.encode()):
                return self.send(Path(__file__).with_name("studio.html").read_bytes(), "text/html; charset=utf-8",
                                 Set_Cookie=f"mov3d={key}; HttpOnly; SameSite=Strict; Path=/")
            if not self.allowed():
                return self.send(dict(error="Not allowed"), code=403)
            studio.quiet = 0
            self.answer(lambda: self.read(url.path, q))

        def read(self, path, q):
            if path == "/api/state":
                return self.send(studio.state())
            if path == "/api/frame":
                return self.send(studio.frame(q["video"], int(q["n"])), "image/jpeg")
            if path == "/api/strip":
                return self.send(studio.strip(q["video"]), "image/jpeg")
            if path == "/api/scene":
                return self.send(studio.scene(q["job"]))
            if path == "/api/session":
                return self.send(studio.session())
            if path == "/api/mesh":
                view, f = studio.view(q["job"]), int(q["f"])
                if not 0 <= f < view.n:
                    raise ValueError("Frame outside the range")
                return self.send(view.frame(f), "application/octet-stream")
            if path == "/api/splats":
                file = studio.jobs.ready(q["job"])[0] / FILES["gaussians_light" if q.get("light") == "1" else "gaussians"]
                if file.is_symlink() or not file.is_file():
                    raise ValueError("This job has no gaussians yet")
                return self.send(file.read_bytes(), "application/octet-stream")
            self.send(dict(error="Not found"), code=404)

        def do_POST(self):
            size = int(self.headers.get("Content-Length") or 0)
            url = urlsplit(self.path)
            if url.path == "/api/drop" and self.allowed() and self.headers.get("Content-Type") == "application/octet-stream" and size > 0:
                studio.quiet, self.close_connection = 0, True  # A refused video may leave bytes unread.
                return self.answer(lambda: self.send(studio.drop(parse_qs(url.query)["name"][0], self.rfile, size)))
            action = actions.get(self.path.removeprefix("/api/"))
            if not self.allowed() or self.headers.get("Content-Type") != "application/json" or not 0 < size < 1 << 20 or not action:
                self.close_connection = True
                return self.send(dict(error="Not allowed"), code=403)
            studio.quiet = 0
            body = self.rfile.read(size)
            self.answer(lambda: self.send(action(**json.loads(body))))

        def answer(self, call):
            try:
                call()
            except (BrokenPipeError, ConnectionError):
                pass
            except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError) as e:
                self.send(dict(error=str(e)[:600]), code=400)
    return Handler


def window(url):
    """Edge opens it as an app window. Anywhere else, the normal browser."""
    roots = [os.environ.get(k) for k in ("PROGRAMFILES(X86)", "PROGRAMFILES")]
    edge = next((p for r in roots if r and (p := Path(r) / "Microsoft/Edge/Application/msedge.exe").is_file()), None)
    if engine.WINDOWS and (edge := edge or shutil.which("msedge")):
        subprocess.Popen([str(edge), f"--app={url}", "--window-size=1440,900"])
    else:
        webbrowser.open(url)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    studio = None

    def server_bind(self):
        """No lookup of the computer's name: it can take many seconds on some Macs."""
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def service_actions(self):
        """Called about twice a second. With the window closed and no work left, the engine leaves the memory."""
        studio = self.studio
        if studio is None:
            return
        studio.quiet += .5
        if studio.quiet >= IDLE:
            studio.quiet = 0
            if not studio.working():
                threading.Thread(target=self.shutdown, daemon=True).start()


def serve(output=None, show=True, port=0):
    studio = Studio(output or engine.SUPPORT / "studio")
    key = secrets.token_urlsafe(32)
    server = Server(("127.0.0.1", port), BaseHTTPRequestHandler)
    server.studio = studio
    server.RequestHandlerClass = handler(studio, key, server.server_port)
    url = f"http://127.0.0.1:{server.server_port}/?k={key}"
    if show:
        window(url)
    return server, studio, url


def already_open(note):
    """The address of the window server of this same engine, if it still answers."""
    try:
        data = json.loads(note.read_text())
        if data["engine"] != str(Path(__file__).resolve()) or not re.fullmatch(r"http://127\.0\.0\.1:\d+/\?k=[\w-]+", data["url"]):
            return None
        with urlopen(data["url"], timeout=3) as reply:  # noqa: S310 - checked above: this computer only
            return data["url"] if b"MOV.3D" in reply.read(4096) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def run(output=None, show=True, video=None):
    output = Path(output or engine.SUPPORT / "studio")
    if video:  # The window, new or already open, takes the video from here.
        output.mkdir(parents=True, exist_ok=True)
        (output / "open.json").write_text(json.dumps(dict(video=str(engine.video_file(video)))), encoding="utf-8")
    note = output / "window.json"
    if show and (url := already_open(note)):
        return window(url)
    server, studio, url = serve(output, show)
    if show:
        draft = note.with_name(f"window-{os.getpid()}-{threading.get_ident()}.json")
        draft.unlink(missing_ok=True)
        with os.fdopen(os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:  # It holds the key of this window.
            json.dump(dict(engine=str(Path(__file__).resolve()), url=url), f)
        os.replace(draft, note)  # In one step: two starts at the same moment must not stop each other.
    print(url if not show else "MOV.3D is open. Close this window to stop it.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        studio.jobs.close()
        server.server_close()
        if show:
            note.unlink(missing_ok=True)

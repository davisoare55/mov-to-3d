"""The full window: local only, keyed, and showing exactly what the exporters use."""
import http.client
import json
from pathlib import Path
import threading
import time

import numpy as np
import pytest

from mov_to_3d import engine, studio
from mov_to_3d.scene_view import View, covered

N = 6


def result(folder):
    eye = np.eye(3).tolist()
    zoom = [1000, 1000, 1000, 1300, 1300, 1300]
    data = dict(formato=engine.FORMAT, tamanho=[640, 360], fps=30., primeiro_quadro=2, quadros=N, focal_px=1000., cortes=[], avisos=["check"],
                mundo=dict(tomada=[0] * N, origem_camera=[[0, 0, .1 * i] for i in range(N)], rotacao_camera=[eye] * N, focal_px=zoom, centro_px=[320., 180.]),
                areas=dict(Camera=dict(tipo="camera", estado=["medida"] * N), Cenario=dict(tipo="cenario", pontos=[[0, 0, 5], [float("nan")] * 3]),
                           Mao_1=dict(tipo="mao", estado=["medida"] * 4 + ["ausente", "estimada"],
                                      pontos3d=[[[.01 * j, .02, 2.] for j in range(21)] if i != 4 else None for i in range(N)])))
    (folder / "areas.json").write_text(json.dumps(data))
    return folder / "areas.json"


def test_view_projects_onto_the_same_pixels_after_a_zoom(tmp_path):
    view = View(result(tmp_path))
    part = view.index["parts"][0]
    assert (part["name"], part["count"], part["state"]) == ("Mao_1", 21, "222201")
    assert view.index["cloud"] == [[0, 0, 5]] and view.index["notes"] == ["check"]
    read = lambda f: np.frombuffer(view.frame(f), "<f4").reshape(-1, 3)
    for f in (0, 3):  # Results keep depth divided by the zoom: the pixel is x/z*focal0 there and x/z*focal here.
        q = read(f)
        np.testing.assert_allclose(q[5, 0] / q[5, 2] * view.index["focal"][f], .05 / 2 * 1000, rtol=1e-5)
    np.testing.assert_allclose(read(3)[:, 2], 2.6, rtol=1e-5)
    assert np.isnan(read(4)).all()


def test_the_window_opens_once_and_leaves_when_nobody_uses_it(tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr(studio, "window", opened.append)
    monkeypatch.setattr(studio, "IDLE", 2)
    first = threading.Thread(target=studio.run, args=(tmp_path,), daemon=True)
    first.start()
    note = tmp_path / "window.json"
    for _ in range(500):
        if studio.already_open(note):
            break
        time.sleep(.02)
    studio.run(tmp_path)  # A second start only shows the first window again and returns.
    assert len(opened) == 2 and opened[0] == opened[1]
    first.join(8)
    assert not first.is_alive() and not note.exists()
    assert studio.already_open(note) is None


def test_two_starts_at_the_same_moment_do_not_stop_each_other(tmp_path, monkeypatch):
    opened, errors, gate = [], [], threading.Barrier(6)
    monkeypatch.setattr(studio, "window", opened.append)
    monkeypatch.setattr(studio, "IDLE", 1)
    monkeypatch.setattr(studio, "already_open", lambda note: gate.wait(5) and None)

    def start():
        try:
            studio.run(tmp_path)
        except Exception as e:
            errors.append(e)
    starts = [threading.Thread(target=start, daemon=True) for _ in range(6)]
    for s in starts:
        s.start()
    for s in starts:
        s.join(15)
    assert not errors and len(opened) == 6
    assert not list(tmp_path.glob("window-*.json"))


def test_the_window_server_stays_while_something_works(tmp_path, monkeypatch):
    monkeypatch.setattr(studio, "IDLE", 0)
    server, app, _ = studio.serve(tmp_path, show=False)
    stopped = []
    monkeypatch.setattr(server, "shutdown", lambda: stopped.append(1))
    app.models = "↓ 1 / 2"
    server.service_actions()
    time.sleep(.1)
    assert not stopped
    app.models = ""
    server.service_actions()
    time.sleep(.1)
    server.server_close()
    assert stopped


def test_hand_skeleton_follows_the_hand_mesh():
    view = View.__new__(View)
    view.zoom = np.ones(9)
    joints = [[[1., 2., 4.], [2., 2., 4.]]] * 5
    at = view.moving(joints, 2, [.5, 0, None, 9, .5], [None, None, None, None, [1., 2.]])
    np.testing.assert_allclose(at(2), np.array(joints[0]) * .5)
    for frame in (3, 4, 5):  # A missing or absurd scale leaves the measured joints alone.
        np.testing.assert_allclose(at(frame), joints[0])
    np.testing.assert_allclose(at(6), np.array(joints[0]) * [[.5], [1.]])
    assert at(1) is None and at(7) is None


def test_loose_limb_inside_the_body_is_not_drawn_twice():
    body = [[0, 0]] * 33
    body[11], body[13], body[15], body[27] = [100, 100], [100, 200], [100, 300], [50, 50]
    assert covered("Arm_1", body, [0, 90, 140, 110, 160]) and covered("Hand_1", body, [0, 90, 290, 110, 310])
    assert not covered("Foot_1", body, [0, 90, 290, 110, 310]) and not covered("Box_1", body, [0, 0, 0, 999, 999])


@pytest.fixture
def window(tmp_path, monkeypatch):
    # serve binds the actions once. Isolate desktop requests before it starts.
    revealed = []

    def record_reveal(self, job):
        revealed.append(job)
        return {}

    monkeypatch.setattr(studio.Studio, "reveal", record_reveal)
    monkeypatch.setattr(studio.Studio, "pick", lambda self: {})
    folder = tmp_path / "aaaaaaaaaaaa"
    folder.mkdir()
    result(folder)
    video = tmp_path / "take.mp4"
    import cv2
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 360))
    for i in range(12):
        out.write(np.full((360, 640, 3), 20 * i, np.uint8))
    out.release()
    (folder / "job.json").write_text(json.dumps(dict(job_id="a" * 12, video=str(video), step="tracking", state="done", started=1., seconds=2)))
    server, app, url = studio.serve(tmp_path, show=False)
    app.revealed = revealed
    app.setup = dict(ready=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    app.port = server.server_port
    host, key = url.split("//")[1].split("/?k=")

    def ask(path, body=None, **headers):
        c = http.client.HTTPConnection(host, timeout=20)
        headers = {"Cookie": f"mov3d={key}", **({"Content-Type": "application/json"} if body is not None else {}), **headers}
        c.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body), headers)
        r = c.getresponse()
        return r.status, r.read()
    yield ask, app, video, key
    server.shutdown()
    server.server_close()


def test_reveal_stays_inside_the_test(window, monkeypatch):
    ask, app, _, _ = window
    monkeypatch.setattr(studio.subprocess, "Popen", lambda *a, **kw: pytest.fail("desktop process"))
    assert ask("/api/reveal", {"job": "a" * 12})[0] == 200
    assert app.revealed == ["a" * 12]


def test_only_this_window_is_answered(window):
    ask, app, video, key = window
    assert ask("/api/state")[0] == 200
    assert ask("/api/state", Cookie="mov3d=wrong")[0] == 403 and ask("/api/state", Host="evil.example")[0] == 403
    assert ask("/api/state", Origin="https://evil.example")[0] == 403 and ask("/?k=wrong", Cookie="")[0] == 403
    assert ask("/api/cancel", {"job": "a" * 12}, **{"Content-Type": "text/plain"})[0] == 403
    status, page = ask(f"/?k={key}", Cookie="")
    assert status == 200 and b"http://" not in page.split(b"<script>")[1]


def test_frames_scene_and_errors(window):
    import cv2
    ask, app, video, key = window
    for n in (7, 8, 2, 11):  # Forward, next and back all give the exact frame.
        status, jpeg = ask(f"/api/frame?video={video}&n={n}")
        assert status == 200 and abs(cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1).mean() - 20 * n) < 6
    assert ask("/api/frame?video=/etc/hosts&n=0")[0] == 400
    scene = json.loads(ask("/api/scene?job=" + "a" * 12)[1])
    assert scene["frames"] == N and len(ask("/api/mesh?f=1&job=" + "a" * 12)[1]) == 21 * 12
    assert ask("/api/mesh?f=99&job=" + "a" * 12)[0] == 400 and ask("/api/splats?job=" + "a" * 12)[0] == 400
    assert ask("/api/track", {"video": str(video), "reference": "/x"})[0] == 400


def test_gaussians_follow_a_finished_tracking(window, monkeypatch, tmp_path):
    ask, app, video, key = window
    import sys
    write = "import sys,pathlib;pathlib.Path(sys.argv[1]).write_text('{}');print('STUDIO_STAGE=2\\nSTUDIO_WORK=Corpo|Body|3|9')"
    monkeypatch.setattr(engine, "track_command", lambda v, o, **k: [sys.executable, "-c", write, str(o)])
    monkeypatch.setattr(engine, "splats_command", lambda v, r, o, light=False: [sys.executable, "-c", write, str(o)])
    job = json.loads(ask("/api/track", {"video": str(video), "gaussians": True})[1])["job_id"]
    for _ in range(100):
        row = app.jobs.describe(job)
        if row["step"] == "gaussians" and row["state"] == "done":
            break
        time.sleep(.1)
    assert set(row["files"]) == {"result", "gaussians"}
    assert app.progress(job, "tracking") == dict(stage=2, stages=5, work=("Corpo", "Body", "3", "9"), percent=None)
    assert (Path(app.jobs.output) / job / "scene.ta4d").is_file()


def test_page_has_every_word_and_element():
    """A missing word shows its code name; a missing element stops the whole window."""
    import re
    page = Path(studio.__file__).with_name("studio.html").read_text(encoding="utf-8")
    ids, script = set(re.findall(r'\bid="(\w+)"', page)), page.split("<script>")[1]
    assert set(re.findall(r'\$\("(\w+)"\)', script)) <= ids
    words = [set(re.findall(r'(?:^|[,{])"?([\w ]+?)"?:"', re.search(lang + r":\{(.*)\}", script)[1])) for lang in ("pt", "en")]
    used = set(re.findall(r'data-[tpn]="(\w+)"', page)) | set(re.findall(r'\bt\("(\w+)"\)', script))
    assert words[0] == words[1] and used <= words[0], used - words[0]
    assert all(script.count(x) == 1 for x in ("let restored", "function past(", '$("track").onclick', '$("pick").onclick', "function showMarks("))
    assert set(re.findall(r"\w+", re.search(r"const DEFAULTS=\{(.*?)\};", script)[1].replace('"', ""))) - {"auto", "light", "true", "false", "0", "1"} <= ids


def test_saved_result_and_session_come_back(window, monkeypatch, tmp_path):
    ask, app, video, key = window
    saved = tmp_path / "elsewhere.json"
    saved.write_text((app.jobs.output / ("a" * 12) / "areas.json").read_text())
    monkeypatch.setattr(app, "ask_file", lambda *a: str(saved))
    row = json.loads(ask("/api/open_result", {"video": str(video)})[1])
    assert row["state"] == "done" and json.loads(ask("/api/scene?job=" + row["job_id"])[1])["frames"] == N
    assert json.loads(ask("/api/session")[1]) == {}
    assert ask("/api/session", {"data": {"video": str(video), "job": row["job_id"], "frame": 3}})[0] == 200
    back = json.loads(ask("/api/session")[1])
    assert back["frame"] == 3 and back["video"]["video"] == str(video)
    assert ask("/api/session", {"data": [1]})[0] == 400
    video.unlink()
    assert json.loads(ask("/api/session")[1]) == {}


def test_refine_repeats_the_same_settings(window, monkeypatch):
    ask, app, video, key = window
    import sys
    asked = {}
    monkeypatch.setattr(engine, "track_command", lambda v, o, **k: asked.update(k) or [sys.executable, "-c", "pass"])
    body = {"job": "a" * 12, "gaussians": False, "ground": "none", "motion": {"Corpo": "fixo"}, "targets": [{"id": "Corpo"}]}
    status, text = ask("/api/refine", body)
    assert status == 400 and b"settings" in text  # An old result has none.
    data = app.jobs.record("a" * 12) | dict(options=dict(start_frame=2, frames=9, names=["cup"]))
    app.jobs.write(app.jobs.folder("a" * 12), data)
    assert ask("/api/refine", body)[0] == 200
    assert asked == dict(start_frame=2, frames=9, names=["cup"], ground="none", motion={"Corpo": "fixo"}, targets=[{"id": "Corpo"}])


def test_command_carries_motion_and_targets(tmp_path):
    make = lambda **k: engine.track_command(tmp_path / "v.mp4", tmp_path / "o.json", **k)
    cmd = make(motion={"Box_1": "movel"}, targets=[{"id": "Corpo", "articulacao": "punho", "lado": "direita", "interage_com": 1}, {"id": "Box_1"}])
    assert cmd[cmd.index("--movimento") + 1] == "Box_1=movel" and cmd.count("--alvo") == 2
    for bad in (dict(motion={"Box_1": "x"}), dict(motion={"--x": "fixo"}), dict(targets=[{"id": "../x"}]), dict(targets=[{"id": "A", "interage_com": 0}]),
                dict(targets=[{"id": "A", "lado": "cima"}]), dict(targets=[{"other": 1}])):
        with pytest.raises(ValueError):
            make(**bad)


def test_a_dropped_video_is_copied_and_opened(window):
    ask, app, video, key = window
    import http.client
    host = f"127.0.0.1:{app.port}"

    def drop(name, body, **headers):
        c = http.client.HTTPConnection(host, timeout=20)
        c.request("POST", "/api/drop?name=" + name, body, {"Cookie": f"mov3d={key}", "Content-Type": "application/octet-stream", **headers})
        r = c.getresponse()
        return r.status, json.loads(r.read())
    whole = video.read_bytes()
    folder = app.jobs.output / "videos"
    for _ in range(2):  # The same video again uses the same copy.
        status, back = drop("..%2F..%2Fmy%20take.mp4", whole)
        assert status == 200 and Path(back["video"]) == (folder / "my take.mp4").resolve() and back["frames"] == 12
    assert ask("/api/strip?video=" + back["video"].replace(" ", "%20"))[1][:2] == b"\xff\xd8"
    status, other = drop("my%20take.mp4", whole + b"\0" * 9)
    assert status == 200 and other["name"] == "my take 2.mp4"
    assert drop("notes.txt", b"x")[0] == 400 and drop("a.mp4", b"not a video")[0] == 400
    assert drop("my%20take.mp4", whole, Cookie="mov3d=wrong")[0] == 403
    assert not list(folder.glob("*.tmp"))


def test_the_window_opens_with_a_video(window, monkeypatch):
    ask, app, video, key = window
    monkeypatch.setattr(studio, "already_open", lambda note: "http://here")
    monkeypatch.setattr(studio, "window", lambda url: None)
    assert json.loads(ask("/api/state")[1])["open"] is False
    studio.run(app.jobs.output, True, str(video))
    assert json.loads(ask("/api/state")[1])["open"] is True
    back = json.loads(ask("/api/session")[1])
    assert back["asked"] and back["video"]["video"] == str(video.resolve())
    assert json.loads(ask("/api/session")[1]) == {} and json.loads(ask("/api/state")[1])["open"] is False


@pytest.mark.parametrize("ending,codec", [("avi", "MJPG"), ("mkv", "mp4v"), ("webm", "VP80")])
def test_other_video_formats_open(tmp_path, ending, codec):
    import cv2
    path = tmp_path / f"take.{ending}"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), 25, (320, 568))
    if not out.isOpened():
        pytest.skip("This OpenCV cannot write it")
    for i in range(10):
        out.write(np.full((568, 320, 3), 20 * i, np.uint8))
    out.release()
    video = engine.inspect_video(path)
    assert (video["width"], video["height"], video["frames"]) == (320, 568, 10)
    with pytest.raises(ValueError, match="MKV"):
        engine.video_kind(tmp_path / "x.txt")


def test_a_person_can_do_the_whole_path_on_the_screen(window, monkeypatch, tmp_path):
    """Real mouse and keyboard in Edge or Chrome: drop, choose the range, track, look around, export, come back."""
    import os
    import shutil
    import subprocess
    import sys
    ask, app, video, key = window
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    edge = Path(os.environ.get("PROGRAMFILES(X86)") or "C:/") / "Microsoft/Edge/Application/msedge.exe"
    if not shutil.which("node") or not any(Path(p).is_file() for p in (chrome, edge, "/usr/bin/google-chrome")):
        pytest.skip("Needs Node 22 and a browser")
    ready = result(tmp_path)
    data = json.loads(ready.read_text())
    data["primeiro_quadro"] = 0
    data["areas"]["Camera"].update(R=[np.eye(3).tolist()] * N, t=[[0, 0, -.1 * i] for i in range(N)], zoom=[1, 1, 1, 1.3, 1.3, 1.3])
    data["areas"]["Cenario"]["pontos"] = [[x / 4, y / 4, 3 + (x + y) % 3] for x in range(-8, 9) for y in range(-5, 6)]
    ready.write_text(json.dumps(data))
    work = ("import sys,shutil,time;print('STUDIO_STAGE=1\\nSTUDIO_WORK=Camera|Camera|3|9',flush=True);time.sleep(1.5);"
            "print('STUDIO_STAGE=2\\nSTUDIO_WORK=Corpo|Body|3|9',flush=True);time.sleep(1.5);shutil.copy(sys.argv[1],sys.argv[2])")
    monkeypatch.setattr(engine, "track_command", lambda v, o, **k: [sys.executable, "-c", work, str(ready), str(o)])
    app.setup = dict(ready=True, blender=None, engine_environment=True, vision_environment=True, missing_models=[])
    drop = tmp_path / "from elsewhere" / "take.mp4"
    drop.parent.mkdir()
    shutil.copy(video, drop)
    run = subprocess.run(["node", str(Path(__file__).with_name("studio_flow.cjs")), f"http://127.0.0.1:{app.port}/?k={key}", str(drop),
                          str(tmp_path / "screens"), "--no-gaussians"], capture_output=True, text=True, timeout=240)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-2000:]


def test_preview_timebase(tmp_path):
    path = result(tmp_path)
    data = json.loads(path.read_text())
    times = [4., 4.026, 4.075, 4.090, 4.118, 4.19]
    data["tempo"] = {"segundos": times}
    path.write_text(json.dumps(data))
    assert View(path).index["times"] == times


def test_preview_clock():
    import shutil
    import subprocess
    node = shutil.which("node")
    if not node:
        pytest.skip("Needs Node for the preview clock")
    subprocess.run([node, str(Path(__file__).with_name("preview_clock.cjs"))], check=True, timeout=15)

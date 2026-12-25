"""Branch coverage for jobs.py: launch failure, Windows and race-safe cancel, log tail."""
import importlib.util
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import types

import pytest

ROOT = Path(__file__).parents[1]
TRACK = ROOT / "src" / "mov_to_3d_engine"

spec = importlib.util.spec_from_file_location("jobs_under_test", TRACK / "jobs.py")
jobs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jobs)


def child(code):
    return [sys.executable, "-c", code]


# ---------- launch failure ----------

def test_missing_executable_raises_oserror_and_closes_log(monkeypatch):
    opened = []
    real = tempfile.TemporaryFile

    def recording(*args, **kwargs):
        handle = real(*args, **kwargs)
        opened.append(handle)
        return handle

    monkeypatch.setattr(jobs.tempfile, "TemporaryFile", recording)
    with pytest.raises(FileNotFoundError):
        jobs.Job(["/definitely/not/a/binary/xyz"], 5)
    assert len(opened) == 1
    assert opened[0].closed


# ---------- running, polling, timing ----------

def test_poll_returns_none_while_running_before_deadline():
    job = jobs.Job(child("import time; time.sleep(15)"), 60)
    try:
        assert job.poll() is None
        assert job.process.poll() is None
    finally:
        job.cancel()
        job.close()


def test_cancel_on_finished_process_is_a_noop_returning_exit_code():
    job = jobs.Job(child("print('done')"), 30)
    try:
        assert job.process.wait(timeout=10) == 0
        job.cancel()
        assert job.poll() == 0
        assert job.message() == "done"
    finally:
        job.close()


def test_cancel_kills_child_and_its_subprocess_group():
    code = ("import subprocess,sys,time;"
            "p=subprocess.Popen(['sleep','30']);print(p.pid,flush=True);time.sleep(30)")
    job = jobs.Job(child(code), 60)
    try:
        deadline = time.monotonic() + 10
        while not job.message().isdigit() and time.monotonic() < deadline:
            time.sleep(.02)
        grandchild = int(job.message())
        job.cancel()
        assert job.process.poll() is not None
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                os.kill(grandchild, 0)
            except ProcessLookupError:
                break
            time.sleep(.05)
        else:
            pytest.fail("grandchild process survived cancel")
    finally:
        job.close()


def test_cancel_tolerates_process_gone_between_check_and_kill(monkeypatch):
    real_killpg = os.killpg

    def kill_then_report_gone(pgid, sig):
        real_killpg(pgid, signal.SIGKILL)
        raise ProcessLookupError

    job = jobs.Job(child("import time; time.sleep(15)"), 60)
    try:
        monkeypatch.setattr(jobs, "os", types.SimpleNamespace(
            **{**{k: getattr(os, k) for k in dir(os) if not k.startswith("__")},
               "killpg": kill_then_report_gone}))
        job.cancel()
        assert job.process.poll() is not None
    finally:
        job.close()


def test_cancel_on_windows_uses_taskkill_tree(monkeypatch):
    calls = []

    def fake_run(args, **kwargs):
        calls.append(args)
        os.kill(int(args[2]), signal.SIGKILL)
        return subprocess.CompletedProcess(args, 0)

    proxy_os = types.SimpleNamespace(**{k: getattr(os, k) for k in dir(os) if not k.startswith("__")})
    proxy_os.name = "nt"
    monkeypatch.setattr(jobs, "os", proxy_os)
    monkeypatch.setattr(jobs, "subprocess", types.SimpleNamespace(
        Popen=subprocess.Popen, DEVNULL=subprocess.DEVNULL, run=fake_run))
    job = jobs.Job(child("import time; time.sleep(15)"), 60)
    try:
        pid = job.process.pid
        job.cancel()
        assert calls == [["taskkill", "/PID", str(pid), "/T", "/F"]]
        assert job.process.poll() is not None
    finally:
        job.close()


# ---------- log tail ----------

def test_message_keeps_only_the_last_2000_bytes_of_long_output():
    job = jobs.Job(child("import sys; sys.stdout.write('a'*5000 + 'END\\n')"), 30)
    try:
        assert job.process.wait(timeout=10) == 0
        text = job.message()
        assert text.endswith("END")
        assert len(text) <= 2000
        assert set(text[:-3]) == {"a"}
    finally:
        job.close()


def test_message_is_empty_when_process_printed_nothing():
    job = jobs.Job(child("pass"), 30)
    try:
        assert job.process.wait(timeout=10) == 0
        assert job.message() == ""
    finally:
        job.close()


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS app launch environment")
def test_job_finds_homebrew_ffmpeg_from_finder_path(monkeypatch):
    if not any(all(os.access(f"{folder}/{tool}", os.X_OK) for tool in ("ffprobe", "ffmpeg"))
               for folder in ("/opt/homebrew/bin", "/usr/local/bin")):
        pytest.skip("FFmpeg not installed in Homebrew")
    finder_path = "/usr/bin:/bin:/usr/sbin:/sbin"
    monkeypatch.setenv("PATH", finder_path)
    command = child("import subprocess; "
                    "subprocess.run(['ffprobe', '-version'], check=True); "
                    "subprocess.run(['ffmpeg', '-version'], check=True)")
    job = jobs.Job(command, 30)
    try:
        assert job.process.wait(timeout=15) == 0, job.message()
        assert os.environ["PATH"] == finder_path
    finally:
        job.cancel()
        job.close()


@pytest.mark.skipif(not hasattr(os, "pread"), reason="position-independent log read unavailable")
def test_tracking_progress_reports_latest_span_without_hiding_failure():
    task = jobs.Job(child(
        "import sys; print('TA_PROGRESS 1 4 430', file=sys.stderr); "
        "print('TA_PROGRESS 7 10 430', file=sys.stderr); "
        "sys.exit('falha da segmentação')"
    ), 10)
    try:
        assert task.process.wait(timeout=5) == 1
        assert task.tracking_progress() == (7, 10, 430)
        assert task.message() == "falha da segmentação"
    finally:
        task.close()

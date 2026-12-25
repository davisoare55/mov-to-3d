"""The job runner keeps agents inside the allowed folders and never leaves workers behind."""
import json
import time

import pytest

from mov_to_3d.jobs import Jobs


@pytest.fixture
def jobs(clips, fake_engine, tmp_path):
    j = Jobs([clips], tmp_path / "out")
    yield j
    j.close()


def finish(jobs, job):
    for _ in range(100):
        if (row := jobs.describe(job))["state"] not in ("running", "finishing"):
            return row
        time.sleep(.05)
    raise AssertionError("job did not finish")


def test_only_allowed_videos(jobs, clips, tmp_path):
    outside = tmp_path / "private.mp4"
    outside.write_bytes((clips / "clip.mp4").read_bytes())
    (clips / "link.mp4").symlink_to(outside)
    (clips / "notes.txt").touch()
    for bad in (outside, clips / "link.mp4", clips / ".." / "private.mp4", clips / "missing.mp4", clips):
        with pytest.raises(ValueError, match="allowed folders"):
            jobs.video(str(bad))
    with pytest.raises(ValueError, match="MP4"):
        jobs.video(str(clips / "notes.txt"))
    with pytest.raises(ValueError, match="--allow"):
        Jobs([], tmp_path / "out").video(str(clips / "clip.mp4"))


def test_track_runs_without_secrets(jobs, clips, tmp_path):
    job = jobs.track(str(clips / "clip.mp4"))["job_id"]
    row = finish(jobs, job)
    assert row["state"] == "done" and set(row["files"]) == {"result"}
    assert "SECRET_TOKEN" not in json.loads((tmp_path / "out" / job / "env.json").read_text())
    assert (tmp_path / "out" / job).stat().st_mode & 0o077 == 0


def test_failure_keeps_log_local(jobs, clips):
    row = finish(jobs, jobs.track(str(clips / "clip.mp4"), names=["broken"])["job_id"])
    assert row["state"] == "failed" and "diagnostic" in row and "log" not in row
    log = jobs.folder(row["job_id"]) / (row["step"] + ".log")
    assert "no texture to follow" in log.read_text()
    log.write_text("synthetic-private-marker")
    assert "synthetic-private-marker" not in json.dumps(jobs.list())
    assert "synthetic-private-marker" not in json.dumps(jobs.describe(row["job_id"]))
    with pytest.raises(ValueError, match="no tracking result"):
        jobs.splats(row["job_id"])


def test_one_at_a_time_and_cancel(jobs, clips, tmp_path):
    job = jobs.track(str(clips / "clip.mp4"), names=["slow"])["job_id"]
    with pytest.raises(ValueError, match="still running"):
        jobs.track(str(clips / "clip.mp4"))
    assert len(list((tmp_path / "out").iterdir())) == 1
    assert jobs.cancel(job)["state"] == "cancelled" and jobs.process.poll() is not None
    with pytest.raises(ValueError, match="not running"):
        jobs.cancel(job)


@pytest.mark.parametrize("job", ["", "..", "../../etc", "ABCDEF123456", "0123456789ab", None])
def test_job_ids_are_not_paths(jobs, job):
    with pytest.raises(ValueError, match="Unknown job"):
        jobs.describe(job)


def test_timeout_stops_the_engine(clips, fake_engine, tmp_path):
    j = Jobs([clips], tmp_path / "out", timeout=.3)
    assert finish(j, j.track(str(clips / "clip.mp4"), names=["slow"])["job_id"])["state"] == "timed out"
    assert j.process.poll() is not None

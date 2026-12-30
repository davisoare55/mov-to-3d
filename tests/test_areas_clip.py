"""Seeking lands on the asked frame, also in files without an index such as AVCHD and MPEG-2."""
import random
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/mov_to_3d_engine"))
from areas_clip import seek

FFMPEG = shutil.which("ffmpeg")
KINDS = {"a.mp4": ["-c:v", "libx264"], "b.mpg": ["-c:v", "mpeg2video", "-q:v", "2"], "c.mts": ["-c:v", "libx264", "-g", "30", "-mpegts_m2ts_mode", "1"],
         "d.ts": ["-c:v", "libx264", "-g", "30"], "e.mov": ["-c:v", "mjpeg"]}


@pytest.mark.skipif(not FFMPEG, reason="FFmpeg is not installed")
@pytest.mark.parametrize("name", KINDS)
def test_seek_lands_on_the_asked_frame(tmp_path, name):
    video = tmp_path / name
    # Each frame shows its own number as a bar.
    raw = b"".join(np.where(np.arange(256)[None, :, None] < 4 * (i + 1), 230, 20).repeat(128, 0).repeat(3, 2).astype(np.uint8).tobytes() for i in range(60))
    subprocess.run([FFMPEG, "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "256x128", "-r", "30", "-i", "-", *KINDS[name],
                    "-pix_fmt", "yuv420p" if name != "e.mov" else "yuvj420p", str(video)], input=raw, check=True)
    cap = cv2.VideoCapture(str(video))
    order = list(range(60))
    random.Random(3).shuffle(order)
    for n in [0, 1, *order]:
        assert seek(cap, n, video)
        ok, image = cap.read()
        assert ok and round((image[64, :, 0] > 125).sum() / 4) - 1 == n
    assert not seek(cap, 75, video)

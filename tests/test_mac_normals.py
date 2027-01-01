import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import mac_normals as m


K = np.array([[1.2, 0, .4], [0, 1.1, .55], [0, 0, 1]])


class Geometry(unittest.TestCase):
    def test_frontoparallel(self):
        n = m.normals(np.full((7, 9), 5.0), K)
        np.testing.assert_allclose(n, np.broadcast_to([0, 0, 1], n.shape), atol=1e-7)

    def test_sloped_plane_and_scale_invariance(self):
        h, w = 30, 40
        x = (np.arange(w) / w - K[0, 2]) / K[0, 0]
        y = (np.arange(h) / h - K[1, 2]) / K[1, 1]
        z = 4 / (1 + .25*x - .4*y[:, None])
        n = m.normals(z, K)
        # In OpenGL space the camera-facing plane has -X, -Y and +Z.
        truth = np.array([-.25, -.4, 1])
        np.testing.assert_allclose(n, np.broadcast_to(truth / np.linalg.norm(truth), n.shape), atol=1e-6)
        np.testing.assert_allclose(n, m.normals(z * 31, K), atol=1e-6)

    def test_invalid_inputs(self):
        for z, k in [(np.full((5, 5), np.nan), K), (np.zeros((5, 5)), K),
                     (np.ones((2, 5)), K), (np.ones((5, 5)), np.zeros((3, 3)))]:
            with self.subTest(z=z, k=k), self.assertRaises(ValueError):
                m.normals(z, k)

    def test_pipe_timeout(self):
        r, w = os.pipe()
        try:
            with patch.object(m, "IO_TIMEOUT", .01), self.assertRaises(TimeoutError):
                m.transfer(r, bytearray(1))
        finally:
            os.close(r)
            os.close(w)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg necessário")
class Flow(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.video, self.dest = self.root / "input.mov", self.root / "out.mov"
        self.w, self.h = 32, 24
        data = b"".join(bytes([level, level, level]) * self.w * self.h
                        for level in (20, 50, 90, 130, 170, 220))
        subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "-s", "32x24", "-r", "4", "-i", "-", "-c:v", "rawvideo",
                        str(self.video)], input=data, check=True, timeout=10)
        self.seen = []

    def depth(self, rgb):
        self.seen.append(int(rgb[0, 0, 0]))
        return np.ones((6, 8)), K

    def test_export_segment_and_color_roundtrip(self):
        m.export(self.video, self.dest, ".25", ".75", lambda: self.depth)
        self.assertEqual(self.seen, [50, 90, 130])
        self.assertEqual(m.probe(self.dest, count=True)["nb_read_frames"], "3")
        raw = subprocess.check_output(
            ["ffmpeg", "-v", "error", "-i", str(self.dest), "-frames:v", "1",
             "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], timeout=10)
        np.testing.assert_allclose(np.frombuffer(raw, np.uint8).reshape(-1, 3),
                                   np.tile([128, 128, 255], (self.w * self.h, 1)), atol=3)
        self.assertEqual(set(self.root.iterdir()), {self.video, self.dest})

    def test_truncation_leaves_no_output_and_can_retry(self):
        with self.assertRaisesRegex(ValueError, "terminou"):
            m.export(self.video, self.dest, "1.25", "1", lambda: self.depth)
        self.assertEqual(list(self.root.iterdir()), [self.video])
        m.export(self.video, self.dest, "1.25", ".25", lambda: self.depth)
        self.assertTrue(self.dest.is_file())

    def test_invalid_depth_leaves_no_output(self):
        with self.assertRaisesRegex(ValueError, "profundidade inválido"):
            m.export(self.video, self.dest, "0", ".5",
                     lambda: lambda frame: (np.zeros((6, 8)), K))
        self.assertEqual(list(self.root.iterdir()), [self.video])

    def test_refuses_overwrite_and_invalid_ranges(self):
        for first, span in [("-1", "1"), ("0", "0"), ("nan", "1")]:
            with self.subTest(first=first, span=span), self.assertRaises(ValueError):
                m.export(self.video, self.dest, first, span, lambda: self.fail("model loaded"))
        self.dest.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            m.export(self.video, self.dest, "0", "1", lambda: self.fail("model loaded"))
        self.assertEqual(self.dest.read_bytes(), b"existing")


if __name__ == "__main__":
    unittest.main()


def test_display_geometry():
    import pytest
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg")
    with tempfile.TemporaryDirectory() as tmp:
        original, rotated, out = [Path(tmp)/name for name in ("in.mov", "rot.mov", "normals.mov")]
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=size=64x32:rate=5",
                        "-frames:v", "3", "-c:v", "mpeg4", str(original)], check=True, timeout=10)
        subprocess.run(["ffmpeg", "-v", "error", "-display_rotation", "90", "-i", str(original), "-c", "copy",
                        str(rotated)], check=True, timeout=10)
        m.export(rotated, out, "0", ".4", lambda: lambda _: (np.ones((8, 4)), K))
        stream = m.probe(out, count=True)
        assert (stream["width"], stream["height"], stream["nb_read_frames"]) == (32, 64, "2")

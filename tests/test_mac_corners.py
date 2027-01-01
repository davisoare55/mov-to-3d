import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import mac_corners as corners


class CornersTests(unittest.TestCase):
    def setUp(self):
        self.w, self.h = 256, 192
        self.q = np.float32([[44, 39], [197, 42], [200, 151], [41, 147]])
        rng = np.random.default_rng(7)
        self.bg = cv2.GaussianBlur(rng.integers(15, 80, (self.h, self.w), np.uint8), (5, 5), 0)
        self.mask = np.zeros_like(self.bg)
        cv2.fillConvexPoly(self.mask, self.q.astype(np.int32), 255)
        self.texture = cv2.GaussianBlur(
            rng.integers(10, 245, self.bg.shape, np.uint8), (3, 3), 0)

    def frame(self, n):
        target = self.q + n * np.float32([[1.5, 1], [2.5, -0.7], [0.9, 1.4], [1.1, 0.5]])
        hom = cv2.getPerspectiveTransform(self.q, target)
        size = self.w, self.h
        image = np.where(cv2.warpPerspective(self.mask, hom, size) > 240,
                         cv2.warpPerspective(self.texture, hom, size), self.bg)
        return image, target

    def video(self, path, lost=False):
        out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20, (self.w, self.h))
        self.assertTrue(out.isOpened())
        try:
            for i in range(8):
                frame = self.frame(i)[0] if not lost or i < 4 else self.bg
                out.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
        finally:
            out.release()

    def args(self, video, destination, start="0.05", duration="0.30", q=None):
        xy = (self.q if q is None else q) / [self.w, self.h]
        return [str(video), str(destination), start, duration, *map(str, xy.ravel())]

    def test_cli_perspective_mjpeg_interval_and_jsx_contract(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            video, dst = Path(tmp)/"track.avi", Path(tmp)/"track.jsx"
            self.video(video)
            # User clicks the corners on the first selected frame, not frame zero.
            self.assertEqual(corners.main(self.args(video, dst, q=self.frame(1)[1])), 0)
            jsx = dst.read_text()
            keys = json.loads(re.search(r"var keys = (.*), times", jsx)[1])
            np.testing.assert_allclose([k[0] for k in keys], np.arange(1, 7) / 20)
            for index, (_, q) in enumerate(keys, 1):
                np.testing.assert_allclose(q, self.frame(index)[1], atol=1.5)
            self.assertIn('effects.addProperty("ADBE Corner Pin")', jsx)
            self.assertIn("order = [0, 1, 3, 2]", jsx)
            self.assertIn("compPointToSource", jsx)

    def test_loss_never_exports_partial_track_and_existing_is_preserved(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            video, dst = Path(tmp)/"track.avi", Path(tmp)/"track.jsx"
            self.video(video, lost=True)
            with patch("sys.stderr") as stderr, self.assertRaises(SystemExit) as exc:
                corners.main(self.args(video, dst, start="0"))
            self.assertEqual(exc.exception.code, 1)
            self.assertIn("quadro 4", "".join(call.args[0] for call in stderr.write.call_args_list))
            self.assertFalse(dst.exists())
            dst.write_text("existing")
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                corners.main(self.args(video, dst, start="0"))
            with self.assertRaises(FileExistsError):
                corners.publish_new(dst, "not written")
            self.assertEqual(dst.read_text(), "existing")
            self.assertEqual({p.name for p in Path(tmp).iterdir()}, {"track.avi", "track.jsx"})

    def test_reject_invalid_inputs(self):
        gray, _ = self.frame(0)
        for q in (self.q[[0, 2, 1, 3]], self.q - 80, self.q * 0.02):
            with self.assertRaises(corners.TrackError):
                corners.PlanarTrack(gray, q)
        with self.assertRaises(corners.TrackError):
            corners.PlanarTrack(np.zeros_like(gray), self.q)
        for start, duration, x in [(float("nan"), 1, 0), (0, 0, 0), (0, 1, 1.1)]:
            with self.assertRaises(corners.TrackError):
                corners.track("unused", start, duration, [x, 0, 1, 0, 1, 1, 0, 1])

    def test_reject_empty_window_and_truncated_interval(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            video = Path(tmp)/"track.avi"
            self.video(video)
            for start, duration in [(0.006, 0.005), (0.2, 1)]:
                with self.assertRaises(corners.TrackError):
                    corners.track(video, start, duration, (self.q / [self.w, self.h]).ravel())


if __name__ == "__main__":
    unittest.main()

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from download import ASSETS
from eye_extraction import extract_eyes
from main import main
from model import WEIGHTS
from video import Video


class VideoTests(unittest.TestCase):
    def test_invalid_landmarks(self):
        frame = np.zeros((160, 160, 3), np.uint8)
        self.assertIsNone(extract_eyes(frame, None))
        self.assertIsNone(extract_eyes(frame, np.zeros((478, 2))))

    def test_camera_time_and_release(self):
        capture = MagicMock()
        capture.get.return_value = 30
        frame = np.zeros((16, 16, 3), np.uint8)
        capture.read.return_value = (True, frame)
        with (
            patch("video.cv2.VideoCapture", return_value=capture),
            patch("video.time.monotonic", side_effect=[100.0, 100.1]),
        ):
            video = Video(0)
            iterator = iter(video)
            self.assertEqual(next(iterator)[0], 0)
            self.assertAlmostEqual(next(iterator)[0], 0.1)
            video.close()
            capture.release.assert_called_once()

    def test_file_fps_fallback(self):
        capture = MagicMock()
        capture.get.side_effect = [20.0, 0.0, 0.0, 0.0]
        capture.read.side_effect = [(True, 1), (True, 2), (True, 3), (False, None)]
        with patch("video.cv2.VideoCapture", return_value=capture):
            video = Video("test.mp4")
            self.assertEqual([t for t, _ in video], [0.0, 0.05, 0.1])
            self.assertTrue(video.fallback)
            self.assertAlmostEqual(video.end_time(), 0.15)
            video.close()

    @unittest.skipUnless(
        WEIGHTS.exists() and ASSETS["face"][1].exists(),
        "Для полной проверки нужны веса и python download.py face",
    )
    def test_full_file_pipeline(self):
        # Техническая проверка чтения кадров и потери лица, не тест качества CNN.
        from matplotlib.cbook import get_sample_data

        photo = get_sample_data("grace_hopper.jpg", asfileobj=False)
        image = cv2.imdecode(np.fromfile(photo, np.uint8), cv2.IMREAD_COLOR)
        h, w = image.shape[:2]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "test.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (w, h))
            self.assertTrue(writer.isOpened())
            try:
                for i in range(24):
                    writer.write(image if i < 18 else np.zeros_like(image))
            finally:
                writer.release()
            main(["--video", str(path), "--mute", "--headless", "--out", str(root)])
            stats = json.loads((root / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(stats["frames"], 24)
            self.assertAlmostEqual(stats["duration_s"], 2.4, places=2)
            self.assertTrue(1.5 <= stats["visible_s"] <= 1.9)
            self.assertTrue(stats["unavailable_s"] >= 0.5)

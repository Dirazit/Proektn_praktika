import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from fatigue_detection import Monitor
from main import main
from score_events import compare, score_folder


class TimingTests(unittest.TestCase):
    def episode(self, ticks):
        tracker = Monitor()
        alerts = [tracker.update(i / 10, i < ticks) for i in range(ticks + 2)]
        tracker.finish()
        return tracker, sum(alerts)

    def test_short_blink(self):
        monitor, signals = self.episode(2)
        self.assertEqual((monitor.summary()["blinks"], signals), (1, 0))

    def test_boundaries(self):
        for length, event, count in [
            (5, "closure", 0),
            (14, "closure", 0),
            (15, "prolonged_closure", 1),
            (50, "prolonged_closure", 1),
        ]:
            monitor, signals = self.episode(length)
            self.assertEqual((monitor.events[0].event, signals), (event, count))

    def test_two_alarms(self):
        monitor = Monitor()
        signals = [monitor.update(i / 10, i < 17 or i >= 20) for i in range(45)]
        self.assertEqual(sum(signals), 2)

    def test_missing_face(self):
        monitor = Monitor()
        for i in range(27):
            self.assertFalse(monitor.update(i / 10, None if 10 <= i < 15 else True))
        monitor.finish()
        self.assertEqual(monitor.summary()["unavailable_s"], 0.5)
        self.assertEqual(monitor.summary()["blinks"], 0)

    def test_gap(self):
        monitor = Monitor()
        monitor.update(0, True)
        monitor.update(0.1, True)
        self.assertFalse(monitor.update(3, True))
        monitor.finish()
        self.assertEqual(monitor.summary()["unavailable_s"], 2.9)

    def test_unavailable_only(self):
        monitor = Monitor()
        monitor.update(0, None)
        monitor.finish(0.2)
        self.assertIsNone(monitor.summary()["closed_time_pct"])

    def test_invalid_times(self):
        monitor = Monitor()
        monitor.update(0.3, True)
        with self.assertRaises(ValueError):
            monitor.update(0.2, True)
        with self.assertRaises(ValueError):
            Monitor(blink=1, alarm=1)

    def test_no_phantom_blink_at_end(self):
        monitor = Monitor()
        monitor.update(0, True)
        monitor.finish(0.2)
        self.assertEqual(monitor.events[0].event, "interrupted")
        self.assertEqual(monitor.summary()["blinks"], 0)

    def test_one_to_one(self):
        r = compare([(2, 4), (7, 9)], [3.5, 3.9, 5], 10)
        self.assertEqual((r["tp"], r["fp"], r["fn"]), (1, 2, 1))

    def test_demo(self):
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            target = main(["--demo", "--out", d])
            summary = json.loads((target / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["visible_s"], 55)
            self.assertEqual(summary["closed_time_pct"], 3.636)
            result = score_folder(
                target, Path(__file__).resolve().parents[1] / "examples" / "truth.csv"
            )
            self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 0, 0))

"""Быстрый сквозной тест обучения. Не влияет на веса и статистику основной модели."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from dataset import prepare
from evaluate import evaluate
from predict import EyePredictor
from train import run


class TrainingFlow(unittest.TestCase):
    def test_isolated_training(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            data = path / "cache"
            weights = path / "net.pth"
            rng = np.random.default_rng(42)
            for person in range(5):
                for i in range(4):
                    filename = f"s{person:04d}_{i:05d}_0_0_{i % 2}_0_0_01.png"
                    sample = rng.integers(30, 190, (28, 28), dtype=np.uint8)
                    (path / filename).write_bytes(cv2.imencode(".png", sample)[1].tobytes())
            prepare(path, data, 42)
            run(
                SimpleNamespace(
                    epochs=1,
                    batch=4,
                    lr=0.003,
                    seed=12,
                    threads=1,
                    data=data,
                    weights=weights,
                    device="cpu",
                    out=path,
                )
            )
            self.assertTrue(weights.is_file())
            self.assertEqual(EyePredictor(weights).meta["epoch"], 1)
            result = evaluate(data, weights, path)
            self.assertEqual(result["n"], 4)
            self.assertTrue((path / "training.png").exists())
            self.assertTrue((path / "confusion_matrix.png").exists())
            info = json.loads((data / "split.json").read_text())
            info["seed"] += 1
            (data / "split.json").write_text(json.dumps(info))
            with self.assertRaises(ValueError):
                evaluate(data, weights, path)

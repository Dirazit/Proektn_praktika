import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch

import laboratory
from dataset import parse_label, prepare, split_people
from metrics import best_threshold, metrics
from model import WEIGHTS, EyeCNN
from predict import EyePredictor


class MLTests(unittest.TestCase):
    def test_laboratory_validation_input(self):
        eye = laboratory.resize_eye(np.zeros((128, 128), dtype=np.uint8))
        batch = torch.from_numpy(eye).unsqueeze(0)
        logits = laboratory.score(laboratory.EyeCNN(), batch, 512, "cpu")
        self.assertEqual(logits.shape, (1,))

    def test_labels(self):
        self.assertEqual(parse_label("s0001_00123_1_0_0_0_0_01.png"), ("s0001", 1))
        self.assertEqual(parse_label("s0007_00777_0_1_1_2_1_03.png"), ("s0007", 0))
        with self.assertRaises(ValueError):
            parse_label("random.png")

    def test_split(self):
        ids = [f"s{i}" for i in range(37)]
        splits = split_people(ids * 2, 42)
        self.assertEqual(splits, split_people(reversed(ids), 42))
        flat = [x for group in splits.values() for x in group]
        self.assertEqual(sorted(flat), sorted(ids))

    def test_small_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with ZipFile(root / "images.zip", "w") as archive:
                for i in range(4):
                    for j in (0, 1):
                        sample = np.full((32, 32), 20 + 40 * i + j, np.uint8)
                        archive.writestr(
                            f"s{i:04d}_00001_0_0_{j}_0_0_01.png",
                            cv2.imencode(".png", sample)[1].tobytes(),
                        )
            prepare(root / "images.zip", root, 42)
            self.assertEqual(np.load(root / "train_x.npy").shape, (4, 64, 64))
            self.assertEqual(set(np.load(root / "test_y.npy")), {0, 1})

    def test_metrics(self):
        m = metrics([1, 1, 1, 0, 0], [0.9, 0.8, 0.2, 0.3, 0.7], 0.5)
        self.assertEqual(m["confusion_matrix"], [[1, 1], [1, 2]])
        self.assertAlmostEqual(m["f1"], 2 / 3)
        self.assertEqual(best_threshold([0, 1], [0.2, 0.8])[0], 0.5)

    def test_forward_and_backward(self):
        torch.set_num_threads(1)
        net = EyeCNN()
        x = torch.randint(0, 256, (4, 64, 64), dtype=torch.uint8)
        out = net(x)
        self.assertEqual(tuple(out.shape), (4,))
        out.mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))

    @unittest.skipUnless(WEIGHTS.exists(), "Сначала обучите модель")
    def test_real_weights(self):
        p = EyePredictor()
        sample = np.zeros((32, 32), dtype=np.uint8)
        self.assertTrue(0 <= p.predict_eye(sample) <= 1)
        self.assertTrue(0 < p.threshold < 1)

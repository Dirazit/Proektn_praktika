"""Интерфейс между моделью Шамсулвары и программой Егора."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from model import WEIGHTS, load_model
from preprocess import resize_eye


class EyePredictor:
    def __init__(self, path=WEIGHTS):
        torch.set_num_threads(1)
        self.net, self.meta = load_model(path)
        self.threshold = self.meta["threshold"]

    @torch.inference_mode()
    def predict_many(self, crops):
        images = np.stack([resize_eye(crop) for crop in crops])
        return self.net(torch.from_numpy(images)).sigmoid().tolist()

    def predict_eye(self, gray):
        return self.predict_many([gray])[0]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Для снимка одного глаза, не целого лица.")
    p.add_argument("images", type=Path, nargs="+")
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    args = p.parse_args()
    model = EyePredictor(args.weights)
    for path in args.images:
        eye = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        prob = model.predict_eye(eye)
        print(path.name, f"P(closed)={prob:.4f}", "закрыт" if prob >= model.threshold else "открыт")

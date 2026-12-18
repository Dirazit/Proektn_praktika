"""Шамсулвара. Одна и та же CNN используется для левого и правого глаза."""

from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "models" / "best_model.pth"


class EyeCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = 1
        for width in (8, 16, 32):
            layers.extend(
                [
                    nn.Conv2d(channels, width, 3, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.ReLU(inplace=True),
                ]
            )
            channels = width
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.AvgPool2d(2), nn.Flatten(), nn.Dropout(0.25), nn.Linear(32 * 4 * 4, 1)
        )

    def forward(self, gray):
        # На входе N × 64 × 64 со значениями 0..255. Нормализация общая для train и predict.
        x = gray.float().unsqueeze(1)
        x = x - x.mean(dim=(2, 3), keepdim=True)
        x = x / x.square().mean(dim=(2, 3), keepdim=True).clamp_min(64).sqrt()
        return self.head(self.features(x)).flatten()


def load_model(path=WEIGHTS, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if ckpt["format"] != "eyes-64-v1" or ckpt["positive"] != "closed":
        raise ValueError("Неверная версия или порядок классов модели.")
    net = EyeCNN().to(device)
    net.load_state_dict(ckpt["state"])
    return net.eval(), ckpt

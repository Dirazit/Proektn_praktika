"""Егор. Выделение глаз в исходном кадре. Координаты — в пикселях."""

import cv2
import numpy as np

# Левая и правая стороны самого человека, без зеркального отображения кадра.
LEFT = (362, 385, 387, 263, 373, 380)
RIGHT = (33, 160, 158, 133, 153, 144)


def extract_eyes(frame, points):
    if points is None:
        return None
    h, w = frame.shape[:2]
    result = []
    for ids in (LEFT, RIGHT):
        poly = points[list(ids)]
        if not np.isfinite(poly).all():
            return None
        width = float(np.linalg.norm(poly[3] - poly[0]))
        if width < 10:
            return None
        x, y = poly.mean(axis=0)
        # Фиксируем размер по расстоянию между уголками. При закрытии век
        # высота вырезаемого изображения не должна уменьшаться.
        r = round(0.75 * width)
        x, y = round(float(x)), round(float(y) - 0.10 * width)
        if x - r < 0 or y - r < 0 or x + r > w or y + r > h:
            return None
        crop = cv2.cvtColor(frame[y - r : y + r, x - r : x + r], cv2.COLOR_BGR2GRAY)
        if crop.std() < 3:
            return None
        result.append((crop, poly.round().astype(np.int32)))
    return result

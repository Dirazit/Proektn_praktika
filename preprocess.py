"""Одинаковый размер при подготовке MRL и при работе с видео."""

import cv2

SIZE = 64


def resize_eye(gray):
    if gray is None or gray.ndim != 2 or not gray.size:
        raise ValueError("Ожидается непустое изображение в оттенках серого")
    return cv2.resize(gray, (SIZE, SIZE), interpolation=cv2.INTER_AREA)

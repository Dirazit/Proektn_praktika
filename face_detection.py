"""Егор. Сетка лица MediaPipe Tasks для одного водителя."""

import cv2
import mediapipe as mp
import numpy as np

from download import fetch


class FaceMesh:
    def __init__(self):
        vision = mp.tasks.vision
        options = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=fetch("face").read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
        )
        self.model = vision.FaceLandmarker.create_from_options(options)
        self.previous_ms = -1

    def detect(self, frame, t):
        ms = max(self.previous_ms + 1, round(1000 * t))
        self.previous_ms = ms
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.model.detect_for_video(image, ms)
        if not result.face_landmarks:
            return None
        h, w = frame.shape[:2]
        return np.array([(p.x * w, p.y * h) for p in result.face_landmarks[0]], dtype=np.float32)

    def close(self):
        self.model.close()

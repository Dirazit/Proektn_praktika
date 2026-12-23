"""Егор. Камера и файл используют разные источники времени."""

import math
import time

import cv2


class Video:
    def __init__(self, source):
        self.camera = isinstance(source, int)
        self.cap = cv2.VideoCapture(source if self.camera else str(source))
        if not self.cap.isOpened():
            self.cap.release()
            raise OSError(
                f"Не удалось открыть источник {source}. Проверьте путь или доступ к камере."
            )
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.period = 1 / fps if math.isfinite(fps) and fps > 0 else None
        self.frames = 0
        self.t = 0.0
        self.started = None
        self.fallback = False

    def __iter__(self):
        while True:
            ok, frame = self.cap.read()
            if not ok:
                if not self.frames:
                    raise OSError("Источник открылся, но первый кадр не прочитан.")
                if self.camera:
                    raise OSError("Поток камеры прерван.")
                break
            if self.camera:
                now = time.monotonic()
            else:
                now = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if not math.isfinite(now) or now < 0:
                    now = 0.0
            if self.started is None:
                self.started = now
            t = now - self.started
            if self.frames and t <= self.t:
                if self.camera:
                    t = self.t + 0.000001
                elif self.period:
                    self.fallback = True
                    t = self.t + self.period
                else:
                    raise ValueError("Видео не содержит корректных временных меток или FPS.")
            self.t = t
            self.frames += 1
            yield t, frame

    def end_time(self):
        return self.t if self.camera else self.t + (self.period or 0)

    def close(self):
        self.cap.release()


def show(frame, eyes, probs, threshold, monitor, t):
    """Английские надписи совместимы со встроенным шрифтом OpenCV."""
    if eyes:
        for (_, poly), prob in zip(eyes, probs):
            color = (15, 80, 255) if prob >= threshold else (70, 225, 75)
            cv2.polylines(frame, [poly], True, color, 1, cv2.LINE_AA)
        status = "   ".join(
            f"{side}: {'CLOSED' if p >= threshold else 'OPEN'} {p:.2f}"
            for side, p in zip(("L", "R"), probs)
        )
    else:
        status = "EYES NOT VISIBLE"
    if monitor.alert is not None:
        status = "ALERT - EYES CLOSED"
    color = (40, 50, 230) if monitor.alert is not None else (42, 34, 20)
    display = cv2.copyMakeBorder(
        frame, 65, 0, 0, max(0, 520 - frame.shape[1]), cv2.BORDER_CONSTANT, value=color
    )
    lines = [status, f"Time: {t:.2f}s   Closed: {monitor.elapsed:.2f}s   Esc: stop"]
    for i, line in enumerate(lines):
        cv2.putText(
            display,
            line,
            (12, 24 + 28 * i),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
    cv2.imshow("Driver Eye Monitor", display)
    return cv2.waitKey(1) & 255 in (27, ord("q"))

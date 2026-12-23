"""Егор. Запуск проекта. Без аргументов выполняется демонстрация без камеры."""

import argparse
import sys
from contextlib import ExitStack
from pathlib import Path

from alert import warn
from fatigue_detection import Monitor
from report import save_report


def demo(monitor, out):
    """Минута условных наблюдений за долю секунды, без вызова нейросети."""
    for i in range(600):
        state = None if 400 <= i < 450 else (80 <= i < 82 or 210 <= i < 228)
        if monitor.update(i / 10, state):
            warn(i / 10, mute=True)
    monitor.finish(60)
    return save_report(monitor, "demo", out, simulated=True)


def process(args, monitor):
    import cv2

    from eye_extraction import extract_eyes
    from face_detection import FaceMesh
    from model import WEIGHTS
    from predict import EyePredictor
    from video import Video, show

    mode = "video" if args.video is not None else "camera"
    if args.video is not None and not args.video.is_file():
        raise FileNotFoundError(f"Видеофайл не найден: {args.video}")
    weights = args.weights or WEIGHTS
    if not weights.is_file():
        raise FileNotFoundError(f"Нет весов {weights}. Запустите train.py или укажите --weights.")
    predictor = EyePredictor(weights)
    cutoff = args.threshold if args.threshold is not None else predictor.threshold
    stop = "end"
    with ExitStack() as stack:
        face = FaceMesh()
        stack.callback(face.close)
        video = Video(args.video if mode == "video" else args.camera)
        stack.callback(video.close)
        if not args.headless:
            stack.callback(cv2.destroyAllWindows)
        try:
            for t, frame in video:
                eyes = extract_eyes(frame, face.detect(frame, t))
                probs = predictor.predict_many([crop for crop, _ in eyes]) if eyes else None
                closed = None if probs is None else min(probs) >= cutoff
                if monitor.update(t, closed):
                    warn(t, args.mute)
                if not args.headless and show(frame, eyes, probs, cutoff, monitor, t):
                    stop = "user"
                    break
        except KeyboardInterrupt:
            stop = "user"
        except OSError as exc:
            if video.frames == 0:
                raise
            print(exc, file=sys.stderr)
            stop = "interrupted"
        monitor.finish(video.end_time())
        return save_report(
            monitor,
            mode,
            args.out,
            frames=video.frames,
            threshold=cutoff,
            model_epoch=predictor.meta["epoch"],
            fps_fallback=video.fallback,
            stop_reason=stop,
            muted=args.mute,
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--video", type=Path, help="Путь к файлу видео")
    source.add_argument("--camera", type=int, help="Номер камеры, например 0")
    source.add_argument("--demo", action="store_true", help="Симуляция без моделей")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--out", type=Path, help="Папка для двух файлов отчёта")
    parser.add_argument("--headless", action="store_true", help="Без окна, Ctrl+C для выхода")
    parser.add_argument("--mute", action="store_true", help="Без звука")
    parser.add_argument("--threshold", type=float, help="Порог CNN вместо значения из весов")
    parser.add_argument("--blink", type=float, default=0.5)
    parser.add_argument("--alarm", type=float, default=1.5)
    parser.add_argument("--max-gap", type=float, default=0.6)
    args = parser.parse_args(argv)
    if args.threshold is not None and not 0 < args.threshold < 1:
        parser.error("--threshold должен быть между 0 и 1")
    if args.camera is not None and args.camera < 0:
        parser.error("Номер камеры должен быть неотрицательным.")
    monitor = Monitor(args.blink, args.alarm, args.max_gap)
    if args.video is None and args.camera is None:
        print("Демонстрация на условных наблюдениях. Для камеры: python main.py --camera 0")
        return demo(monitor, args.out)
    return process(args, monitor)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, ImportError) as error:
        sys.exit(f"Ошибка: {error}")

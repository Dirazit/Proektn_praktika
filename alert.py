"""Егор. Один неблокирующий сигнал на эпизод."""

import sys
import threading


def _play():
    try:
        if sys.platform == "win32":
            import winsound

            winsound.Beep(980, 380)
        else:
            import numpy as np
            import sounddevice as sd

            rate = 44100
            samples = np.arange(int(rate * 0.38)) / rate
            try:
                sd.play(
                    (0.15 * np.sin(2 * np.pi * 980 * samples)).astype("float32"),
                    rate,
                    blocking=True,
                )
            except sd.PortAudioError as exc:
                raise RuntimeError(str(exc)) from exc
    except (RuntimeError, ValueError, OSError, ImportError) as exc:
        print(f"\aЗвук недоступен: {exc}", file=sys.stderr)


def warn(t, mute=False):
    print(f"[{t:.2f} с] Оба глаза долго закрыты", flush=True)
    if not mute:
        threading.Thread(target=_play, name="warning", daemon=True).start()

"""Шамсулвара. Полный цикл по кнопке Run в PyCharm. Базовые веса останутся на месте."""

import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EPOCHS = 50
BATCH_SIZE = 512


def run(*arguments):
    print("Запускаю", *arguments, flush=True)
    subprocess.run([sys.executable, "-u", *map(str, arguments)], cwd=ROOT, check=True)


if __name__ == "__main__":
    output = ROOT / "results" / ("experiment_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    weights = output / "best_model.pth"
    run("download.py", "mrl")
    run("dataset.py")
    run(
        "train.py", "--epochs", EPOCHS, "--batch", BATCH_SIZE, "--out", output, "--weights", weights
    )
    run("evaluate.py", "--out", output, "--weights", weights)
    print("Результаты эксперимента:", output)
    print("Передайте Егору файл:", weights)

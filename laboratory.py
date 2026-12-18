"""Классификация состояния глаза по MRL. Запуск: python laboratory.py."""

from datetime import datetime
from pathlib import Path
from torch import nn
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile
import argparse
import csv
import cv2
import hashlib
import json
import numpy as np
import os
import random
import re
import ssl
import subprocess
import tempfile
import time
import torch


# %% Получение архива и проверка SHA-256
ROOT = Path(__file__).resolve().parent
ASSETS = {
    "face": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        ROOT / "models" / "face_landmarker.task",
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    ),
    "mrl": (
        "https://mrl.cs.vsb.cz/data/eyedataset/mrlEyes_2018_01.zip",
        ROOT / "data" / "raw" / "mrlEyes_2018_01.zip",
        "17ff89928005cb6e63a53fe020e419060279ff59e57555cfa49693fc1865fdfc",
    ),
}


def checksum(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _download(url, tmp):
    try:
        response = urlopen(url, timeout=120)
    except URLError as error:
        if os.name != "nt" or not isinstance(error.reason, ssl.SSLCertVerificationError):
            raise
        curl = Path(os.environ["SystemRoot"]) / "System32" / "curl.exe"
        if not curl.is_file():
            raise
        print("Python не подтвердил сертификат. Повторяю через системный curl.", flush=True)
        subprocess.run(
            [str(curl), "--disable", "--fail", "--location", "--proto", "=https",
             "--connect-timeout", "120", "--output", str(tmp), url],
            check=True,
        )
        return

    with response as src, tmp.open("wb") as target:
        total = 0
        while chunk := src.read(1024**2):
            target.write(chunk)
            total += len(chunk)
            print(f"\rПолучено {total / 1024**2:.1f} МиБ", end="", flush=True)
    print()


def fetch(key):
    url, path, digest = ASSETS[key]
    if path.exists():
        if checksum(path) != digest:
            raise ValueError(f"Контрольная сумма не совпала. Проверьте {path} и источник {url}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print("Скачивание", url, flush=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        tmp = Path(temp.name)
    try:
        _download(url, tmp)
        if checksum(tmp) != digest:
            raise ValueError(f"Неверная контрольная сумма загрузки {url}")
        tmp.replace(path)
        return path
    finally:
        tmp.unlink(missing_ok=True)


# %% Подготовка изображения глаза
SIZE = 64


def resize_eye(gray):
    if gray is None or gray.ndim != 2 or not gray.size:
        raise ValueError("Ожидается непустое изображение в оттенках серого")
    return cv2.resize(gray, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


# %% Разбиение по людям и кодирование меток
RAW = ROOT / "data" / "raw" / "mrlEyes_2018_01.zip"
CACHE = ROOT / "data" / "prepared"
NAME = re.compile(r"(s\d+)_\d+_\d+_\d+_([01])_\d+_\d+_\d+\.png", re.IGNORECASE)


def parse_label(path):
    match = NAME.fullmatch(Path(path).name)
    if not match:
        raise ValueError(f"Имя не соответствует исходному MRL: {path}")
    person, state = match.groups()
    # В MRL ноль означает закрытый глаз. В проекте 1 = закрыт.
    return person.lower(), int(state == "0")


def split_people(persons, seed):
    ids = sorted(set(persons))
    if len(ids) < 3:
        raise ValueError("Для трёх выборок нужны снимки минимум трёх разных людей.")
    random.Random(seed).shuffle(ids)
    n = max(1, round(len(ids) * 0.15))
    return {"train": sorted(ids[2 * n :]), "val": sorted(ids[n : 2 * n]), "test": sorted(ids[:n])}


def prepare(source, out, seed):
    if not source.exists():
        raise FileNotFoundError(f"Нет {source}. Выполните python download.py mrl")
    archive = ZipFile(source) if source.is_file() else None
    try:
        names = (
            archive.namelist()
            if archive
            else [p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file()]
        )
        names = sorted(
            (n for n in names if NAME.fullmatch(Path(n).name)), key=lambda n: Path(n).name
        )
        if not names:
            raise ValueError("Не найдены исходные PNG MRL. Не переименовывайте снимки.")
        if len({Path(n).name for n in names}) != len(names):
            raise ValueError("Есть повторы имён снимков. Оставьте одну копию MRL.")
        people = split_people((parse_label(n)[0] for n in names), seed)
        out.mkdir(parents=True, exist_ok=True)
        meta = out / "split.json"
        meta.unlink(missing_ok=True)
        info = {"seed": seed, "size": SIZE, "people": people, "counts": {}}
        fingerprint = hashlib.sha256()
        for split, ids in people.items():
            items = [n for n in names if parse_label(n)[0] in ids]
            x = np.empty((len(items), SIZE, SIZE), np.uint8)
            y = np.empty(len(items), np.uint8)
            with (out / f"{split}.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["file", "subject", "closed"])
                for i, name in enumerate(items):
                    person, y[i] = parse_label(name)
                    raw = archive.read(name) if archive else (source / name).read_bytes()
                    gray = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
                    if gray is None:
                        raise ValueError(f"Повреждён файл {name}")
                    x[i] = resize_eye(gray)
                    writer.writerow([name, person, int(y[i])])
                    fingerprint.update((split + Path(name).name).encode())
                    fingerprint.update(raw)
            if np.unique(y).size != 2:
                raise ValueError(f"В {split} нет обоих классов. Проверьте набор и seed.")
            np.save(out / f"{split}_x.npy", x)
            np.save(out / f"{split}_y.npy", y)
            info["counts"][split] = {"open": int((y == 0).sum()), "closed": int(y.sum())}
            print(split, len(ids), "чел.", info["counts"][split], flush=True)
            del x
        info["fingerprint"] = fingerprint.hexdigest()
        meta.write_text(json.dumps(info, indent=2), encoding="utf-8")
    finally:
        if archive:
            archive.close()


# %% Архитектура свёрточной сети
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
        # На входе N × 64 x 64 со значениями 0..255. Нормализация общая для train и predict.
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


# %% Метрики и выбор порога
def metrics(y, scores, threshold):
    y = np.asarray(y, dtype=bool)
    preds = np.asarray(scores) >= threshold
    tn = int((~y & ~preds).sum())
    fp = int((~y & preds).sum())
    fn = int((y & ~preds).sum())
    tp = int((y & preds).sum())
    return {
        "accuracy": (tp + tn) / max(1, len(y)),
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def best_threshold(y, scores):
    options = [(i / 100, metrics(y, scores, i / 100)) for i in range(10, 91, 2)]
    return max(options, key=lambda pair: (pair[1]["f1"], -abs(pair[0] - 0.5)))


# %% Обучение и валидация
def arrays(data, split):
    return [torch.from_numpy(np.load(data / f"{split}_{key}.npy")) for key in ("x", "y")]


@torch.inference_mode()
def score(net, x, batch, device):
    net.eval()
    return torch.cat([net(part.to(device)).cpu() for part in x.split(batch)])


def plot_history(rows, filename):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, keys, title in zip(
        axes,
        (("train_loss", "val_loss"), ("f1", "recall", "precision")),
        ("Ошибка обучения и валидации", "Валидация для класса «закрыт»"),
    ):
        for k in keys:
            ax.plot([r["epoch"] for r in rows], [r[k] for r in rows], marker="o", label=k)
        ax.set(xlabel="Эпоха", title=title)
        if len(rows) <= 16:
            ax.set_xticks([int(row["epoch"]) for row in rows])
        ax.grid(alpha=0.2)
        ax.legend()
    fig.savefig(filename, dpi=150)
    plt.close(fig)


def run(a):
    if min(a.epochs, a.batch, a.threads, a.lr) <= 0:
        raise ValueError("Число эпох, размер пакета, число потоков и шаг обучения должны быть > 0")
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    if not (a.data / "split.json").exists():
        raise FileNotFoundError("Сначала выполните python dataset.py")
    split = json.loads((a.data / "split.json").read_text(encoding="utf-8"))
    x, y = arrays(a.data, "train")
    vx, vy = arrays(a.data, "val")
    device = torch.device(a.device)
    label = str(device)
    if device.type == "cuda":
        label += f" ({torch.cuda.get_device_name(device)})"
    print("Устройство:", label, "Обучение:", len(x), "Валидация:", len(vx), flush=True)
    net = EyeCNN().to(a.device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs, eta_min=a.lr / 10)
    criterion = nn.BCEWithLogitsLoss()
    best, rows = -1, []
    a.out.mkdir(parents=True, exist_ok=True)
    a.weights.parent.mkdir(parents=True, exist_ok=True)
    # Можно повторить первые N эпох, сохраняя исходный график изменения шага.
    limit = getattr(a, "stop_after", None) or a.epochs
    if not 1 <= limit <= a.epochs:
        raise ValueError("--stop-after должен быть в пределах 1..epochs")
    for epoch in range(1, limit + 1):
        started = time.monotonic()
        net.train()
        # Считываем сумму один раз за эпоху, чтобы не ждать GPU после каждого пакета.
        total = torch.zeros((), device=device, dtype=torch.float64)
        for idx in torch.randperm(len(x)).split(a.batch):
            images = x[idx].to(a.device)
            targets = y[idx].float().to(a.device)
            # Зеркальное отражение и небольшой сдвиг только при обучении.
            if torch.rand(1).item() < 0.5:
                images = images.flip(2)
            dy, dx = torch.randint(-4, 5, (2,)).tolist()
            images = nn.functional.pad(images, (4, 4, 4, 4), mode="replicate")
            images = images[:, 4 + dy : 68 + dy, 4 + dx : 68 + dx]
            opt.zero_grad(set_to_none=True)
            loss = criterion(net(images), targets)
            loss.backward()
            opt.step()
            total += loss.detach().double() * len(idx)
        train_loss = total.item() / len(x)
        logits = score(net, vx, a.batch, a.device)
        cut, m = best_threshold(vy.numpy(), logits.sigmoid().numpy())
        val_loss = criterion(logits, vy.float()).item()
        row = dict(
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            threshold=cut,
            lr=opt.param_groups[0]["lr"],
            **{k: v for k, v in m.items() if k != "confusion_matrix"},
        )
        rows.append(row)
        if m["f1"] > best:
            best = m["f1"]
            tmp = a.weights.with_suffix(".tmp")
            torch.save(
                {
                    "format": "eyes-64-v1",
                    "positive": "closed",
                    "state": net.state_dict(),
                    "threshold": cut,
                    "epoch": epoch,
                    "validation": m,
                    "split": split,
                    "params": {"lr": a.lr, "epochs": a.epochs, "batch": a.batch, "seed": a.seed},
                },
                tmp,
            )
            tmp.replace(a.weights)
        with (a.out / "history.csv").open("w", newline="", encoding="utf-8") as file:
            table = csv.DictWriter(file, fieldnames=row)
            table.writeheader()
            table.writerows(rows)
        print(
            f"{epoch}/{a.epochs} loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"F1={m['f1']:.4f} порог={cut:.2f} {time.monotonic() - started:.1f} с",
            flush=True,
        )
        schedule.step()
    plot_history(rows, a.out / "training.png")
    print("Лучшие веса:", a.weights)


# %% Оценка на тестовой выборке
def evaluate(data, weights, out):
    torch.set_num_threads(4)
    model, ckpt = load_model(weights)
    info = json.loads((data / "split.json").read_text(encoding="utf-8"))
    if info != ckpt["split"]:
        raise ValueError(
            "Разбиение или набор отличается от обучающего. Проверьте --data и --weights."
        )
    x, y = arrays(data, "test")
    y = y.numpy()
    scores = score(model, x, 256, "cpu").sigmoid().numpy()
    cutoff = ckpt["threshold"]
    measured = metrics(y, scores, cutoff)
    out.mkdir(exist_ok=True, parents=True)
    with (data / "test.csv").open(encoding="utf-8") as file:
        records = list(csv.DictReader(file))
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["file", "subject", "truth_closed", "p_closed", "predicted_closed"])
        for r, label, prob in zip(records, y, scores, strict=True):
            writer.writerow(
                [r["file"], r["subject"], label, round(float(prob), 7), int(prob >= cutoff)]
            )
    subjects = np.array([r["subject"] for r in records])
    per_person = {}
    for subject in info["people"]["test"]:
        mask = subjects == subject
        per_person[subject] = dict(n=int(mask.sum()), **metrics(y[mask], scores[mask], cutoff))
    result = dict(
        positive="closed",
        matrix_order=["open", "closed"],
        n=len(y),
        epoch=ckpt["epoch"],
        threshold=cutoff,
        **measured,
        by_subject=per_person,
    )
    (out / "test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out / "split.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "by_subject"}, indent=2))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    cm = np.array(result["confusion_matrix"])
    ax.imshow(cm, cmap="Blues", vmin=0)
    for (i, j), value in np.ndenumerate(cm):
        ax.text(
            j,
            i,
            str(value),
            ha="center",
            va="center",
            fontsize=15,
            color="white" if value > 0.55 * cm.max() else "black",
        )
    ax.set_xticks([0, 1], ["Открыт", "Закрыт"])
    ax.set_yticks([0, 1], ["Открыт", "Закрыт"])
    ax.set(xlabel="Прогноз", ylabel="Разметка MRL", title=f"Тест на {len(y)} снимках")
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    return result


# %% Прогноз для отдельного глаза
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


# %% Выполнение лабораторной работы
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Локальный ZIP или папка MRL")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.out = ROOT / "results" / datetime.now().strftime("lab_%Y%m%d_%H%M%S_%f")
    args.weights = args.out / "best_model.pth"
    args.seed, args.lr, args.threads = 42, 0.003, 4

    print("1. Получение изображений MRL", flush=True)
    source = args.source or fetch("mrl")
    args.out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=args.out) as folder:
        args.data = Path(folder)
        print("2. Подготовка изображений 64 x 64 и разделение по людям", flush=True)
        prepare(source, args.data, args.seed)
        info = json.loads((args.data / "split.json").read_text(encoding="utf-8"))
        people = [person for group in info["people"].values() for person in group]
        if len(people) != len(set(people)):
            raise ValueError("Один человек попал в разные выборки")
        print(f"Всего участников: {len(people)}. Пересечений нет.")
        print("3. Обучение CNN и выбор порога по F1 на валидации", flush=True)
        run(args)
        print("4. Оценка лучшей эпохи на независимом тесте", flush=True)
        result = evaluate(args.data, args.weights, args.out)
        print("5. Прогнозы на отдельных тестовых изображениях")
        predictor = EyePredictor(args.weights)
        images, labels = arrays(args.data, "test")
        names = ("открыт", "закрыт")
        for label, name in enumerate(names):
            index = int((labels == label).nonzero()[0, 0])
            prob = predictor.predict_eye(images[index].numpy())
            prediction = names[int(prob >= predictor.threshold)]
            print(f"Снимок {index}: глаз {name}, прогноз «{prediction}», P(закрыт)={prob:.4f}")
        print(f"Лучшая эпоха {result['epoch']}, порог {result['threshold']:.2f}, "
              f"F1 на тесте {result['f1']:.4f}")
        print("Веса, таблицы и графики:", args.out)


if __name__ == "__main__":
    main()


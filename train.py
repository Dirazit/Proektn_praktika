"""Шамсулвара. Обучение и выбор лучшей эпохи по F1 на валидации."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dataset import CACHE
from metrics import best_threshold
from model import ROOT, WEIGHTS, EyeCNN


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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=CACHE)
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--out", type=Path, default=ROOT / "results" / "training")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--stop-after", type=int, help="Остановиться после N эпох, сохранив график LR")
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(p.parse_args())

"""Шамсулвара. Оценка зафиксированной модели на независимых людях."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from dataset import CACHE
from metrics import metrics
from model import ROOT, WEIGHTS, load_model
from train import arrays, score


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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=CACHE)
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--out", type=Path, default=ROOT / "results" / "training")
    args = p.parse_args()
    evaluate(args.data, args.weights, args.out)

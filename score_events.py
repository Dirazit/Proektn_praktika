"""Общая проверка на видео. В разметке отмечают только длительные закрытия."""

import argparse
import csv
import json
import math
from pathlib import Path


def compare(intervals, alarms, duration):
    """Каждому размеченному эпизоду соответствует максимум один сигнал."""
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Нужна положительная длительность видео.")
    windows = sorted(intervals)
    previous = -1.0
    for a, b in windows:
        if not (0 <= a < b <= duration and a > previous):
            raise ValueError("Проверьте границы и пересечения эпизодов в разметке.")
        previous = b
    left = sorted(alarms)
    if any(not (0 <= t <= duration) for t in left):
        raise ValueError("Сигнал за границами видео.")
    matched, missed = [], []
    for a, b in windows:
        t = next((t for t in left if a <= t <= b), None)
        if t is None:
            missed.append([a, b])
        else:
            matched.append({"start_s": a, "alert_s": t, "latency_s": round(t - a, 6)})
            left.remove(t)
    tp, fn, fp = len(matched), len(missed), len(left)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "recall": tp / (tp + fn) if tp + fn else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "false_alerts_per_hour": round(3600 * fp / duration, 4),
        "matched": matched,
        "missed_intervals": missed,
        "false_alerts_s": left,
    }


def score_folder(folder, truth):
    stats = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    with truth.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        if not {"start_s", "end_s"}.issubset(rows.fieldnames or []):
            raise ValueError("В разметке нужны колонки start_s,end_s")
        intervals = [(float(r["start_s"]), float(r["end_s"])) for r in rows]
    with (folder / "events.csv").open(encoding="utf-8", newline="") as file:
        alarms = [float(r["alert_s"]) for r in csv.DictReader(file) if r["alert_s"]]
    result = compare(intervals, alarms, stats["duration_s"])
    result.update(mode=stats["mode"], coverage_pct=stats["coverage_pct"])
    text = json.dumps(result, indent=2)
    (folder / "event_metrics.json").write_text(text, encoding="utf-8")
    print(text)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True, help="Папка с events.csv и summary.json")
    p.add_argument("--truth", type=Path, required=True, help="CSV с колонками start_s,end_s")
    args = p.parse_args()
    score_folder(args.run, args.truth)

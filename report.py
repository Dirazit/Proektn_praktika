"""Егор. Каждому запуску соответствует отдельная папка отчёта."""

import csv
import json
from dataclasses import asdict, fields
from datetime import datetime
from pathlib import Path

from fatigue_detection import Event

RESULTS = Path(__file__).resolve().parent / "results"


def save_report(monitor, mode, out=None, **extra):
    if out is None:
        out = RESULTS / (mode + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True, exist_ok=True)
    stats = dict(mode=mode, **monitor.summary(), **extra)
    with (out / "events.csv").open("w", newline="", encoding="utf-8") as file:
        table = csv.DictWriter(file, fieldnames=[f.name for f in fields(Event)])
        table.writeheader()
        table.writerows(asdict(e) for e in monitor.events)
    (out / "summary.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("События и статистика:", out)
    print(
        "Морганий:",
        stats["blinks"],
        "Длительных закрытий:",
        stats["prolonged_closures"],
        "Доля времени с закрытыми глазами, %:",
        stats["closed_time_pct"],
    )
    return out

"""Шамсулвара. Подготовка MRL из ZIP или папки без смешивания людей."""

import argparse
import csv
import hashlib
import json
import random
import re
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from preprocess import SIZE, resize_eye

ROOT = Path(__file__).resolve().parent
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RAW)
    parser.add_argument("--out", type=Path, default=CACHE)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(args.source, args.out, args.seed)

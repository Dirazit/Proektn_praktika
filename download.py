"""Загрузка общедоступных ресурсов с проверкой SHA-256. Видеокадры не передаются."""

import argparse
import hashlib
import os
import ssl
import subprocess
import tempfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", choices=("face", "mrl", "all"))
    choice = parser.parse_args().asset
    for name in ASSETS if choice == "all" else [choice]:
        print(fetch(name))

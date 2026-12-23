"""Запустить через Run в PyCharm. Откроется обычное окно выбора файла."""

from pathlib import Path
from tkinter import Tk, filedialog

from main import main


def choose_video():
    root = Tk()
    root.withdraw()
    try:
        return filedialog.askopenfilename(
            title="Выберите видео с одним человеком в кадре",
            filetypes=[("Видео", "*.mp4 *.avi *.mov *.mkv *.webm"), ("Все файлы", "*.*")],
        )
    finally:
        root.destroy()


if __name__ == "__main__":
    video = choose_video()
    if video:
        main(["--video", str(Path(video))])

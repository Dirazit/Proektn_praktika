"""Запустить через Run в PyCharm. Для выхода нажмите Esc в окне видео."""

from main import main

CAMERA_INDEX = 0

if __name__ == "__main__":
    main(["--camera", str(CAMERA_INDEX)])

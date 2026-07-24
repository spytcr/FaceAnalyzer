"""Файлы фотографий галереи: сохранение кропов и удаление.

Источник истины — БД: запись в person_photos может пережить пропавший файл,
поэтому удаление намеренно не падает на отсутствующем пути.
"""
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from app.config import settings


def save_face_crop(crop_bgr: np.ndarray, camera_id: int) -> str:
    """Сохраняет BGR-кроп лица в UNRECOGNIZED_DIR. Возвращает путь к файлу."""
    target_dir = Path(settings.UNRECOGNIZED_DIR)
    target_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")
    path = target_dir / f"cap_{camera_id}_{ts}.jpg"
    cv2.imwrite(str(path), crop_bgr)
    return str(path)


def remove_file(path: str) -> None:
    """Удаляет файл фото; отсутствие файла и ошибки ФС не считаются проблемой."""
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:
        pass

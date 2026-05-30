"""Оценка качества лица для фильтрации мусора и ранжирования пула эталонов.

Сигналы дешёвые и считаются из того, что уже отдаёт InsightFace (det_score, kps,
bbox) + OpenCV. Подобраны под то, что реально ломает ArcFace-распознавание:

- det_score  — уверенность детектора (общая «нормальность» лица);
- sharpness  — дисперсия Лапласиана (смаз/расфокус убивают детали для эмбеддинга);
- frontality — фронтальность по kps (профиль матчится плохо);
- face_px    — размер лица (мелкое лицо → апскейл → ненадёжный эмбеддинг).

`passes` = все метрики выше своих минимумов (жёсткий пол — отсекаем явный мусор).
`quality` = взвешенная сумма нормированных метрик (для ранжирования пула в UI).
Пороги/веса — стартовые, калибруются на реальных кадрах.
"""
from dataclasses import dataclass

import cv2
import numpy as np

# ── Жёсткий пол ────────────────────────────────────────────────────────────────
DET_SCORE_MIN = 0.65       # уверенность детектора
MIN_FACE_PX = 90           # меньшая сторона bbox, px
BLUR_MIN = 80.0            # дисперсия Лапласиана (КАЛИБРОВАТЬ под камеры)
FRONTALITY_MIN = 0.55      # 1.0 = строго анфас, 0 = крайний профиль

# ── Нормировка для общего скора ─────────────────────────────────────────────────
_SHARP_REF = 300.0         # резкость, дающая полный балл
_SIZE_REF = 200.0          # размер (px), дающий полный балл
_NOSE_OFFSET_MAX = 0.35    # |смещение носа| / межглазное, при котором frontality→0

# Веса общего скора (в сумме 1.0)
_W_DET, _W_SHARP, _W_FRONT, _W_SIZE = 0.30, 0.30, 0.25, 0.15


@dataclass
class QualityResult:
    passes: bool
    quality: float
    det_score: float
    sharpness: float
    frontality: float
    face_px: int


def _sharpness(crop_bgr: np.ndarray) -> float:
    if crop_bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _frontality(kps: np.ndarray) -> float:
    """1.0 — анфас, →0 — профиль. По смещению носа от середины линии глаз."""
    if kps is None or len(kps) < 3:
        return 0.0
    left_eye, right_eye, nose = kps[0], kps[1], kps[2]
    eye_mid = (left_eye + right_eye) / 2.0
    interocular = float(np.linalg.norm(right_eye - left_eye))
    if interocular < 1e-3:
        return 0.0
    offset = abs(float(nose[0] - eye_mid[0])) / interocular
    return float(max(0.0, 1.0 - offset / _NOSE_OFFSET_MAX))


def face_quality(face, crop_bgr: np.ndarray) -> QualityResult:
    det = float(getattr(face, "det_score", 0.0) or 0.0)
    x1, y1, x2, y2 = (float(v) for v in face.bbox)
    face_px = int(min(x2 - x1, y2 - y1))
    sharp = _sharpness(crop_bgr)
    front = _frontality(getattr(face, "kps", None))

    passes = (
        det >= DET_SCORE_MIN
        and face_px >= MIN_FACE_PX
        and sharp >= BLUR_MIN
        and front >= FRONTALITY_MIN
    )

    quality = (
        _W_DET * min(det, 1.0)
        + _W_SHARP * min(sharp / _SHARP_REF, 1.0)
        + _W_FRONT * front
        + _W_SIZE * min(face_px / _SIZE_REF, 1.0)
    )

    return QualityResult(passes, round(quality, 4), round(det, 4),
                         round(sharp, 2), round(front, 4), face_px)

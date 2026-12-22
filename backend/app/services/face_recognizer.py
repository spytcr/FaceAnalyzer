"""
InsightFace ArcFace враппер.

Предоставляет:
  get_faces(frame_bgr)      → список Face-объектов InsightFace
  extract_face(path)        → (face, crop_bgr, embedding) или None

Модель buffalo_l скачивается автоматически при первом запуске в ~/.insightface/.
"""
import logging
from typing import Optional

import cv2
import numpy as np
import torch

from app.lazy import Lazy
from app.config import settings

logger = logging.getLogger(__name__)


def _load_analyzer():
    try:
        from insightface.app import FaceAnalysis
        ctx_id = 0 if torch.cuda.is_available() else -1
        options = {}
        if ctx_id < 0:
            import onnxruntime as ort
            session = ort.SessionOptions()
            session.intra_op_num_threads = 2 if settings.MIRROR_ONLY else 4
            session.add_session_config_entry("session.intra_op.allow_spinning", "0")
            options["sess_options"] = session
        fa = FaceAnalysis(
            name="buffalo_l",
            # buffalo_l also contains age/gender and 2d/3d landmark models.
            # They are not used by this application and cost CPU/GPU time.
            allowed_modules=["detection", "recognition"],
            providers=(
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if ctx_id == 0
                else ["CPUExecutionProvider"]
            ),
            **options,
        )
        fa.prepare(ctx_id=ctx_id, det_size=(640, 640))
        logger.info("InsightFace buffalo_l загружен (ctx_id=%d)", ctx_id)
        return fa
    except Exception as exc:
        logger.error("Не удалось загрузить InsightFace: %s", exc)
        return None


_analyzer = Lazy(_load_analyzer)


def _get_analyzer():
    return _analyzer.get()


def get_faces(frame_bgr: np.ndarray, *, embeddings: bool = True) -> list:
    """
    Детектирует лица на кадре.
    Возвращает список InsightFace Face-объектов с атрибутами:
      .bbox             — [x1, y1, x2, y2] float32
      .kps              — 5 ключевых точек (глаза, нос, уголки рта)
      .normed_embedding — 512-мерный L2-нормализованный ArcFace-вектор
      .det_score        — уверенность детектора
    """
    fa = _get_analyzer()
    if fa is None:
        return []
    if not embeddings:
        from insightface.app.common import Face
        boxes, points = fa.det_model.detect(frame_bgr, input_size=(480, 480) if settings.MIRROR_ONLY else None)
        return [
            Face(bbox=box[:4], det_score=box[4], kps=points[i] if points is not None else None)
            for i, box in enumerate(boxes)
        ]
    # FaceAnalysis follows OpenCV convention and expects BGR, not RGB.
    return fa.get(frame_bgr)


def extract_face(image_path: str) -> Optional[tuple]:
    """
    Находит самое крупное лицо на изображении.
    Возвращает кортеж (face, crop_bgr, embedding) или None, если лицо не найдено:
      face       — InsightFace Face (det_score, kps, bbox) для оценки качества,
      crop_bgr   — BGR-кроп лица (для метрики резкости),
      embedding  — np.ndarray (512,) float32, L2-нормализованный.
    """
    fa = _get_analyzer()
    if fa is None:
        return None
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        logger.warning("Не удалось прочитать: %s", image_path)
        return None
    faces = fa.get(img_bgr)
    if not faces:
        logger.debug("Лицо не найдено на: %s", image_path)
        return None
    # Выбираем наибольшее лицо (по площади bbox)
    face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in face.bbox)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    crop = img_bgr[y1:y2, x1:x2]
    return face, crop, face.normed_embedding.astype(np.float32)

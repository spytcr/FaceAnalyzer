"""
StreamManager — управляет потоками обработки видео.

Pipeline на каждый кадр:
  1. InsightFace.get(frame_rgb)      — детекция + эмбеддинги
  2. norm_crop → EmotionCNN          — классификация эмоций
  3. draw_result                     — аннотация на PIL
  4. cv2.imencode → JPEG             — сохраняется как latest_frame
  5. WebSocket-клиенты читают JPEG по запросу (без FFmpeg)
"""
import logging
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw
from sqlalchemy import select, text

from app.config import settings
from app.database import SyncSessionLocal
from app.models.db_models import EmotionDetection, Person, PersonPhoto
from app.models.emotion_cnn import CLASS_NAMES, draw_result, get_emotion_model, predict_emotion
from app.quality import QualityResult, face_quality
from app.services import face_recognizer as fr

logger = logging.getLogger(__name__)

_DB_SAVE_INTERVAL = 2.0
_ENROLL_INTERVAL = 30.0        # как часто докидываем фото уже известному человеку
_CAPTURED_CAP = 5              # макс. авто-собранных (captured) фото на человека
_COSINE_THRESHOLD = 0.45
_JPEG_QUALITY = 75
_READ_RETRY_DELAY = 0.1        # пауза между неудачными чтениями кадра
_MAX_READ_FAILURES = 100       # ~10 с подряд без кадра → завершаем воркер


def _find_person(db, embedding: np.ndarray) -> Optional[int]:
    """Ближайший человек (именованный или безымянный кластер) по активным фото."""
    emb_str = "[" + ",".join(f"{v:.6f}" for v in embedding.tolist()) + "]"
    try:
        row = db.execute(
            text("""
                SELECT person_id, face_embedding <=> CAST(:emb AS vector) AS dist
                FROM person_photos
                WHERE face_embedding IS NOT NULL AND is_active = true
                ORDER BY dist LIMIT 1
            """),
            {"emb": emb_str},
        ).first()
        if row and row.dist < _COSINE_THRESHOLD:
            return row.person_id
    except Exception as exc:
        logger.warning("pgvector search failed: %s", exc)
        try:
            db.rollback()
        except Exception:
            pass
    return None


class _LoopState:
    """Изменяемое состояние цикла обработки одного воркера."""
    def __init__(self):
        self.db = SyncSessionLocal()
        self.last_db_save = datetime.utcnow().timestamp()
        self.last_enroll: dict[int, float] = {}

    def close(self) -> None:
        try:
            self.db.close()
        except Exception:
            pass


class StreamWorker:
    def __init__(self, camera_id: int, camera_url: str, camera_type: str):
        self.camera_id = camera_id
        self.camera_url = camera_url
        self.camera_type = camera_type

        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self.is_running = False
        self.error: Optional[str] = None

        self._latest_jpeg: Optional[bytes] = None
        self._jpeg_lock = threading.Lock()

        self._frame_w = 0
        self._frame_h = 0

    # ── public ──────────────────────────────────────────────────────────────

    def start(self) -> None:
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name=f"stream-{self.camera_id}"
        )
        self._thread.start()
        self.is_running = True

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=10)
        self.is_running = False
        with self._jpeg_lock:
            self._latest_jpeg = None

    def get_latest_frame(self) -> Optional[bytes]:
        with self._jpeg_lock:
            return self._latest_jpeg

    # ── private ─────────────────────────────────────────────────────────────

    def _capture_url(self):
        if self.camera_type == "usb":
            try:
                return int(self.camera_url)
            except ValueError:
                pass
        return self.camera_url

    def _store_jpeg(self, frame: np.ndarray) -> None:
        ok, buf = cv2.imencode(
            ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY]
        )
        if ok:
            with self._jpeg_lock:
                self._latest_jpeg = buf.tobytes()

    def _run(self) -> None:
        try:
            self._run_inner()
        except Exception as exc:
            logger.exception("StreamWorker[%d] crash: %s", self.camera_id, exc)
            self.error = str(exc)
        finally:
            self.is_running = False

    def _open_capture(self) -> "Optional[cv2.VideoCapture]":
        cap = cv2.VideoCapture(self._capture_url())
        if not cap.isOpened():
            self.error = "Cannot open camera"
            self.is_running = False
            return None
        self._frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return cap

    def _run_inner(self) -> None:
        bundle = get_emotion_model()

        cap = self._open_capture()
        if cap is None:
            return

        state = _LoopState()
        read_failures = 0
        try:
            while not self._stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    read_failures += 1
                    if read_failures >= _MAX_READ_FAILURES:
                        self.error = "Camera stream ended or unavailable"
                        break
                    self._stop_event.wait(_READ_RETRY_DELAY)
                    continue

                read_failures = 0
                self._process_frame(frame, bundle, state)
        finally:
            state.close()
            cap.release()

    def _process_frame(self, frame: np.ndarray, bundle, state: "_LoopState") -> None:
        model, transform, device = bundle
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = fr.get_faces(rgb)

        now = datetime.utcnow().timestamp()
        do_save = (now - state.last_db_save) >= _DB_SAVE_INTERVAL

        if faces:
            pil_img = Image.fromarray(rgb)
            pil_draw = ImageDraw.Draw(pil_img)

            for face in faces:
                box = self._clamp_bbox(face.bbox)
                if box is None:
                    continue

                aligned = self._align_face(rgb, face, box)
                if aligned is None:
                    continue

                probs = predict_emotion(aligned, model, transform, device)
                emotion = CLASS_NAMES[int(probs.argmax())]
                confidence = float(probs.max())

                draw_result(pil_draw, *box, emotion, confidence)

                if do_save:
                    self._save_detection(state, frame, box, face, emotion, confidence, now)

            frame[:] = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        if do_save:
            self._commit(state, now)

        self._store_jpeg(frame)

    def _clamp_bbox(self, bbox) -> Optional[tuple[int, int, int, int]]:
        x1, y1, x2, y2 = (int(v) for v in bbox)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(self._frame_w, x2), min(self._frame_h, y2)
        if x2 <= x1 or y2 <= y1:
            return None
        return x1, y1, x2, y2

    def _align_face(self, rgb: np.ndarray, face, box: tuple[int, int, int, int]) -> Optional[np.ndarray]:
        from insightface.utils.face_align import norm_crop
        try:
            return norm_crop(rgb, face.kps, image_size=112)
        except Exception:
            x1, y1, x2, y2 = box
            crop = rgb[y1:y2, x1:x2]
            if crop.size == 0:
                return None
            return cv2.resize(crop, (112, 112))

    def _save_detection(
        self, state: "_LoopState", frame: np.ndarray,
        box: tuple[int, int, int, int], face,
        emotion: str, confidence: float, now: float,
    ) -> None:
        x1, y1, x2, y2 = box
        embedding = (
            face.normed_embedding.astype(np.float32)
            if face.normed_embedding is not None else None
        )
        person_id = _find_person(state.db, embedding) if embedding is not None else None

        # Зачисление в пул: только качественные кадры. Нет матча → новый кластер.
        if embedding is not None:
            person_id = self._enroll(state, person_id, frame[y1:y2, x1:x2], face, embedding, now)

        state.db.add(EmotionDetection(
            camera_id=self.camera_id,
            person_id=person_id,
            emotion=emotion, confidence=confidence,
            face_x1=x1, face_y1=y1, face_x2=x2, face_y2=y2,
        ))

    def _enroll(
        self, state: "_LoopState", person_id: Optional[int],
        crop_bgr: np.ndarray, face, embedding: np.ndarray, now: float,
    ) -> Optional[int]:
        """Зачисляет кадр в пул человека. Возвращает person_id (новый кластер, если матча не было).

        Политика:
        - Новый человек (нет совпадений в галерее) → заводим ВСЕГДА, даже если
          кадр не прошёл пол качества. Иначе при недо-острой вебке мы вовсе не
          увидим новых людей. _create_cluster при этом ставит первому фото
          is_active=True — для матчинга нужен хоть один активный эталон.
        - К уже известному человеку добавляем только качественные кадры, чтобы
          не отравлять эталонный пул мусором.
        """
        if crop_bgr.size == 0:
            return person_id
        q = face_quality(face, crop_bgr)

        if person_id is None:
            return self._create_cluster(state.db, crop_bgr, face, embedding, q)

        if not q.passes:
            return person_id  # известный человек, но кадр плохой — пропускаем

        last = state.last_enroll.get(person_id, 0.0)
        if now - last >= _ENROLL_INTERVAL:
            self._add_captured_photo(state.db, person_id, crop_bgr, embedding, q)
            state.last_enroll[person_id] = now
        return person_id

    def _create_cluster(self, db, crop_bgr, face, embedding, q: QualityResult) -> int:
        person = Person(name=None)  # безымянный кластер
        db.add(person)
        db.flush()  # получаем person.id
        # Первое фото нового кластера — активное (иначе матчить нечем).
        self._add_photo_row(db, person.id, crop_bgr, embedding, q, is_active=True)
        return person.id

    def _add_captured_photo(self, db, person_id: int, crop_bgr, embedding, q: QualityResult) -> None:
        captured = db.execute(
            select(PersonPhoto)
            .where(PersonPhoto.person_id == person_id, PersonPhoto.source == "captured")
            .order_by(PersonPhoto.quality.asc().nullsfirst())
        ).scalars().all()

        if len(captured) >= _CAPTURED_CAP:
            worst = captured[0]
            if q.quality <= (worst.quality or 0.0):
                return  # новый не лучше худшего — не берём
            self._delete_file(worst.image_path)
            db.delete(worst)
            db.flush()  # чтобы счётчик активных ниже был актуальным

        # По умолчанию активным становится только первое фото человека —
        # остальные пусть включает вручную пользователь в UI. Исключение —
        # если у человека вообще не осталось активных (например, после
        # вытеснения), новое автоматически берёт роль активного эталона.
        existing_active = db.scalar(
            select(PersonPhoto.id)
            .where(PersonPhoto.person_id == person_id, PersonPhoto.is_active.is_(True))
            .limit(1)
        )
        self._add_photo_row(db, person_id, crop_bgr, embedding, q, is_active=(existing_active is None))

    def _add_photo_row(
        self, db, person_id: int, crop_bgr, embedding, q: QualityResult, is_active: bool,
    ) -> None:
        path = self._save_crop(crop_bgr)
        db.add(PersonPhoto(
            person_id=person_id,
            image_path=path,
            face_embedding=embedding.tolist(),
            source="captured",
            is_active=is_active,
            quality=q.quality, det_score=q.det_score, sharpness=q.sharpness,
            frontality=q.frontality, face_px=q.face_px,
            camera_id=self.camera_id,
        ))

    def _save_crop(self, crop_bgr: np.ndarray) -> str:
        captured_dir = Path(settings.UNRECOGNIZED_DIR)
        captured_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")
        path = captured_dir / f"cap_{self.camera_id}_{ts}.jpg"
        cv2.imwrite(str(path), crop_bgr)
        return str(path)

    @staticmethod
    def _delete_file(path: str) -> None:
        try:
            Path(path).unlink(missing_ok=True)
        except Exception:
            pass

    def _commit(self, state: "_LoopState", now: float) -> None:
        try:
            state.db.commit()
        except Exception as exc:
            logger.warning("DB commit failed: %s", exc)
            state.close()
            state.db = SyncSessionLocal()
        state.last_db_save = now


# ─── Singleton manager ────────────────────────────────────────────────────────

class StreamManager:
    def __init__(self):
        self._workers: dict[int, StreamWorker] = {}
        self._lock = threading.Lock()

    def start_stream(self, camera_id: int, url: str, cam_type: str) -> bool:
        with self._lock:
            existing = self._workers.get(camera_id)
            if existing is not None and existing.is_running:
                return True
            worker = StreamWorker(camera_id, url, cam_type)
            self._workers[camera_id] = worker
        worker.start()
        return True

    def stop_stream(self, camera_id: int) -> bool:
        with self._lock:
            worker = self._workers.pop(camera_id, None)
        if worker is None:
            return False
        worker.stop()
        return True

    def is_streaming(self, camera_id: int) -> bool:
        w = self._workers.get(camera_id)
        return w is not None and w.is_running

    def get_latest_frame(self, camera_id: int) -> Optional[bytes]:
        w = self._workers.get(camera_id)
        return w.get_latest_frame() if w else None

    def status(self, camera_id: int) -> dict:
        w = self._workers.get(camera_id)
        if w is None:
            return {"is_streaming": False, "error": None}
        return {"is_streaming": w.is_running, "error": w.error}

    def stop_all(self) -> None:
        with self._lock:
            workers = list(self._workers.values())
            self._workers.clear()
        for w in workers:
            w.stop()


stream_manager = StreamManager()

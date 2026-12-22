"""
StreamManager — воркеры обработки видео, по одному на камеру.

Камера публикует свежие кадры независимо от анализа лиц. По запросу
трансляции кодируем последний кадр с недавней разметкой, зеркало получает
геометрию последнего завершённого анализа.
"""
import logging
import threading
import time
from collections import deque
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
from app.services.emotion_smoothing import EmotionSmoother
from app.services.latest_frame import LatestFrameReader
from app.storage import remove_file, save_face_crop

logger = logging.getLogger(__name__)

_DB_SAVE_INTERVAL = 2.0
_ENROLL_INTERVAL = 30.0        # как часто докидываем фото уже известному человеку
_COSINE_THRESHOLD = 0.45
_JPEG_QUALITY = 75


class _PipelineMetrics:
    def __init__(self) -> None:
        self._completed_at: deque[float] = deque(maxlen=256)
        self.processed = 0
        self.dropped = 0
        self.faces = 0
        self.latencies_ms: deque[float] = deque(maxlen=120)
        self._lock = threading.Lock()

    def record(self, skipped: int, latency_ms: float, faces: int) -> None:
        with self._lock:
            self._completed_at.append(time.monotonic())
            self.processed += 1
            self.dropped += max(skipped, 0)
            self.faces = faces
            self.latencies_ms.append(latency_ms)

    def snapshot(self, input_fps: float = 0.0) -> dict:
        with self._lock:
            values = list(self.latencies_ms)
            now = time.monotonic()
            recent = [t for t in self._completed_at if t >= now - 5]
            fps = (len(recent) - 1) / max(now - recent[0], 1e-6) if len(recent) >= 2 else 0.0
            return {
                "input_fps": round(input_fps, 1),
                "processing_fps": round(fps, 1),
                "latency_ms": round(float(np.median(values)), 1) if values else 0.0,
                "latency_p95_ms": round(float(np.percentile(values, 95)), 1) if values else 0.0,
                "dropped_frames": self.dropped,
                "processed_frames": self.processed,
                "faces": self.faces,
            }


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
        self.last_db_save = time.monotonic()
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
        self.file_ended = False

        self._encode_lock = threading.Lock()
        self._jpeg_sequence = 0
        self._scene_captured_at = float("-inf")
        self._latest_jpeg: Optional[bytes] = None
        self._last_jpeg_request = float("-inf")
        self._last_scene_request = float("-inf")
        self._latest_scene: Optional[dict] = None
        self._state_lock = threading.Lock()

        self._frame_w = 0
        self._frame_h = 0
        self._reader: Optional[LatestFrameReader] = None
        self._last_input_fps = 0.0
        self._metrics = _PipelineMetrics()
        self._smoother = EmotionSmoother(
            alpha=settings.EMOTION_SMOOTHING_ALPHA,
            ttl=settings.EMOTION_TRACK_TTL_SECONDS,
            iou_threshold=settings.EMOTION_TRACK_IOU_THRESHOLD,
        )


    def start(self) -> None:
        self._stop_event.clear()
        self.error = None
        self._thread = threading.Thread(
            target=self._run, daemon=True, name=f"stream-{self.camera_id}"
        )
        self.is_running = True
        try:
            self._thread.start()
        except Exception:
            self.is_running = False
            raise

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=10)
        self.is_running = False
        with self._encode_lock:
            self._latest_jpeg = None
        with self._state_lock:
            self._latest_scene = None

    def get_latest_scene(self, *, captured_after: float = float("-inf")) -> Optional[dict]:
        with self._state_lock:
            self._last_scene_request = time.monotonic()
            if self._scene_captured_at < captured_after:
                return None
            return self._latest_scene

    def get_latest_frame(self) -> Optional[bytes]:
        with self._state_lock:
            self._last_jpeg_request = time.monotonic()
        with self._encode_lock:
            reader = self._reader
            if reader is None:
                return None
            captured = reader.get_after(self._jpeg_sequence, timeout=0)
            if captured is None:
                return self._latest_jpeg

            image = captured.image
            with self._state_lock:
                scene = self._latest_scene
                age = captured.captured_at - self._scene_captured_at
            if (scene and scene["faces"] and 0 <= age <= 0.5
                    and image.shape[:2] == (scene["height"], scene["width"])):
                annotated = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                draw = ImageDraw.Draw(annotated)
                for face in scene["faces"]:
                    scores = face["scores"]
                    emotion = max(scores, key=scores.get)
                    draw_result(draw, *face["box"], emotion, scores[emotion])
                image = cv2.cvtColor(np.asarray(annotated), cv2.COLOR_RGB2BGR)

            ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY])
            if ok:
                self._latest_jpeg = buf.tobytes()
                self._jpeg_sequence = captured.sequence
            return self._latest_jpeg

    def metrics(self) -> dict:
        input_fps = self._reader.input_fps if self._reader else self._last_input_fps
        return self._metrics.snapshot(input_fps)

    def _capture_url(self):
        if self.camera_type == "usb":
            try:
                return int(self.camera_url)
            except ValueError:
                pass
        return self.camera_url

    def _run(self) -> None:
        try:
            self._run_inner()
        except Exception as exc:
            logger.exception("StreamWorker[%d] crash: %s", self.camera_id, exc)
            self.error = str(exc)
        finally:
            self.is_running = False

    def _open_capture(self) -> "Optional[cv2.VideoCapture]":
        source = self._capture_url()
        cap = cv2.VideoCapture()
        params: list[int] = []
        if self.camera_type != "usb":
            if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
                params.extend([cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, settings.CAPTURE_OPEN_TIMEOUT_MS])
            if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
                params.extend([cv2.CAP_PROP_READ_TIMEOUT_MSEC, settings.CAPTURE_READ_TIMEOUT_MS])
        opened = cap.open(source, cv2.CAP_ANY, params) if params else cap.open(source)
        if not opened and params:
            # Some OpenCV backends reject timeout parameters. Keep compatibility
            # with those sources while using real backend timeouts where supported.
            cap.release()
            cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            self.error = "Cannot open camera"
            self.is_running = False
            return None
        cap.set(cv2.CAP_PROP_BUFFERSIZE, settings.CAPTURE_BUFFER_SIZE)
        self._frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return cap

    def _run_inner(self) -> None:
        bundle = get_emotion_model()

        cap = self._open_capture()
        if cap is None:
            return

        state = _LoopState()
        file_fps = cap.get(cv2.CAP_PROP_FPS) if self.camera_type == "file" else None
        if self.camera_type == "file" and (not file_fps or file_fps <= 0):
            file_fps = 25.0
        reader = LatestFrameReader(
            cap,
            self._stop_event,
            target_fps=file_fps,
            max_failures=1 if self.camera_type == "file" else 100,
            eof_is_error=self.camera_type != "file",
        )
        self._reader = reader
        reader.start()
        last_sequence = 0
        interval = 1.0 / settings.MIRROR_MAX_FPS if settings.MIRROR_ONLY else 0.0
        next_analysis = 0.0
        try:
            while not self._stop_event.is_set():
                delay = next_analysis - time.monotonic()
                if delay > 0 and self._stop_event.wait(delay):
                    break
                captured = reader.get_after(last_sequence)
                if captured is None:
                    if reader.error:
                        self.error = reader.error
                        break
                    if reader.finished:
                        self.file_ended = self.camera_type == "file" and not self._stop_event.is_set()
                        break
                    continue
                skipped = captured.sequence - last_sequence - 1
                last_sequence = captured.sequence
                next_analysis = time.monotonic() + interval
                faces = self._process_frame(captured.image, bundle, state, captured.captured_at)
                if not settings.MIRROR_ONLY and self.camera_type != "file":
                    with self._state_lock:
                        last_view = max(self._last_scene_request, self._last_jpeg_request)
                    if time.monotonic() - last_view >= 1:
                        next_analysis = state.last_db_save + _DB_SAVE_INTERVAL
                latency_ms = (time.monotonic() - captured.captured_at) * 1000.0
                self._metrics.record(skipped, latency_ms, faces)
        finally:
            state.close()
            self._stop_event.set()
            reader.join()
            self._last_input_fps = reader.input_fps
            self._reader = None

    def _process_frame(self, frame: np.ndarray, bundle, state: "_LoopState", captured_at: float) -> int:
        model, transform, device = bundle
        self._frame_h, self._frame_w = frame.shape[:2]
        now = time.monotonic()
        do_save = not settings.MIRROR_ONLY and (now - state.last_db_save) >= _DB_SAVE_INTERVAL
        faces = fr.get_faces(frame, embeddings=do_save)
        scene_faces = []

        for face in faces:
            box = self._clamp_bbox(face.bbox)
            if box is None:
                continue

            face_crop = self._prepare_face(frame, box)
            if face_crop is None:
                continue

            probs = predict_emotion(cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB), model, transform, device)
            _, probs = self._smoother.update(box, probs)
            emotion = CLASS_NAMES[int(probs.argmax())]
            confidence = float(probs.max())
            points = face.kps
            scene_faces.append({
                "box": box,
                "points": points.tolist() if points is not None and np.isfinite(points).all() else [],
                "scores": dict(zip(CLASS_NAMES, map(float, probs))),
            })

            if do_save:
                self._save_detection(state, frame, box, face, emotion, confidence, now)

        if do_save:
            self._commit(state, now)

        with self._state_lock:
            self._scene_captured_at = captured_at
            self._latest_scene = {
                "width": self._frame_w, "height": self._frame_h, "faces": scene_faces,
                "frameIntervalMs": 1000 / settings.MIRROR_MAX_FPS if settings.MIRROR_ONLY else 0,
            }
        return len(faces)

    def _clamp_bbox(self, bbox) -> Optional[tuple[int, int, int, int]]:
        x1, y1, x2, y2 = (int(v) for v in bbox)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(self._frame_w, x2), min(self._frame_h, y2)
        if x2 <= x1 or y2 <= y1:
            return None
        return x1, y1, x2, y2

    def _prepare_face(
        self, frame: np.ndarray, box: tuple[int, int, int, int]
    ) -> Optional[np.ndarray]:
        """Expanded square crop used identically by live inference and datasets."""
        x1, y1, x2, y2 = box
        side = max(x2 - x1, y2 - y1) * (1.0 + 2.0 * settings.EMOTION_FACE_MARGIN)
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        nx1, ny1 = max(0, int(cx - side / 2)), max(0, int(cy - side / 2))
        nx2, ny2 = min(self._frame_w, int(cx + side / 2)), min(self._frame_h, int(cy + side / 2))
        crop = frame[ny1:ny2, nx1:nx2]
        return crop if crop.size else None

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
        """Зачисляет кадр в пул человека. Возвращает person_id — новый, если матча не было.

        Политика асимметрична:
        - Новый человек заводится всегда, даже если кадр не прошёл порог качества.
          Иначе на мягкой вебке новые люди не появятся вообще.
        - Известному человеку докидываем только качественные кадры, чтобы не
          отравлять эталонный пул.
        """
        if not settings.AUTO_ENROLLMENT:
            return person_id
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
        person = Person(name=None)
        db.add(person)
        db.flush()  # нужен person.id
        # Первое фото кластера всегда активно — иначе матчить его будет нечем.
        self._add_photo_row(db, person.id, crop_bgr, embedding, q, is_active=True)
        return person.id

    def _add_captured_photo(self, db, person_id: int, crop_bgr, embedding, q: QualityResult) -> None:
        captured = db.execute(
            select(PersonPhoto)
            .where(PersonPhoto.person_id == person_id, PersonPhoto.source == "captured")
            .order_by(PersonPhoto.quality.asc().nullsfirst())
        ).scalars().all()

        if len(captured) >= settings.CAPTURED_PHOTO_CAP:
            worst = captured[0]
            if q.quality <= (worst.quality or 0.0):
                return  # новый кадр не лучше худшего в пуле
            remove_file(worst.image_path)
            db.delete(worst)
            db.flush()  # чтобы счётчик активных ниже увидел удаление

        # Активные эталоны отбирает пользователь в UI, автоматика их не трогает.
        # Исключение: активных не осталось (например, вытеснили) — тогда новое
        # фото берёт эту роль, иначе человек выпадет из матчинга.
        existing_active = db.scalar(
            select(PersonPhoto.id)
            .where(PersonPhoto.person_id == person_id, PersonPhoto.is_active.is_(True))
            .limit(1)
        )
        self._add_photo_row(db, person_id, crop_bgr, embedding, q, is_active=(existing_active is None))

    def _add_photo_row(
        self, db, person_id: int, crop_bgr, embedding, q: QualityResult, is_active: bool,
    ) -> None:
        db.add(PersonPhoto(
            person_id=person_id,
            image_path=save_face_crop(crop_bgr, self.camera_id),
            face_embedding=embedding.tolist(),
            source="captured",
            is_active=is_active,
            quality=q.quality, det_score=q.det_score, sharpness=q.sharpness,
            frontality=q.frontality, face_px=q.face_px,
            camera_id=self.camera_id,
        ))

    def _commit(self, state: "_LoopState", now: float) -> None:
        try:
            state.db.commit()
        except Exception as exc:
            logger.warning("DB commit failed: %s", exc)
            state.close()
            state.db = SyncSessionLocal()
        state.last_db_save = now


# Singleton manager

class StreamManager:
    def __init__(self):
        self._workers: dict[int, StreamWorker] = {}
        self._lock = threading.Lock()

    def start_stream(self, camera_id: int, url: str, cam_type: str, *,
                     replay_finished: bool = True) -> StreamWorker:
        with self._lock:
            existing = self._workers.get(camera_id)
            if existing is not None and (existing.is_running or (existing.file_ended and not replay_finished)):
                return existing
            worker = StreamWorker(camera_id, url, cam_type)
            self._workers[camera_id] = worker
            worker.start()
        return worker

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

    def get_latest_scene(self, camera_id: int) -> Optional[dict]:
        worker = self._workers.get(camera_id)
        return worker.get_latest_scene() if worker else None

    def status(self, camera_id: int) -> dict:
        w = self._workers.get(camera_id)
        if w is None:
            return {"is_streaming": False, "error": None, "metrics": None}
        return {"is_streaming": w.is_running, "error": w.error, "metrics": w.metrics()}

    def stop_all(self) -> None:
        with self._lock:
            workers = list(self._workers.values())
            self._workers.clear()
        for w in workers:
            w.stop()


stream_manager = StreamManager()

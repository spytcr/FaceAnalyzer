from pydantic_settings import BaseSettings
from pydantic import Field
from pathlib import Path

_ROOT = Path(__file__).parent.parent


class Settings(BaseSettings):
    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/emotion_db"
    SYNC_DATABASE_URL: str = "postgresql+psycopg2://postgres:postgres@localhost:5432/emotion_db"
    MODEL_CHECKPOINT: str = str(_ROOT / "emotion_resnet18.pth")
    EMOTION_BACKEND: str = "emotiefflib"
    EMOTION_MODEL: str = "enet_b0_8_best_vgaf"
    EMOTION_SURPRISE_GAIN: float = 1.5
    UPLOADS_DIR: str = str(_ROOT / "uploads")
    UNRECOGNIZED_DIR: str = str(_ROOT / "unrecognized")
    CORS_ORIGINS: list[str] = [
        "http://localhost:5173",
        "http://localhost:3000",
        "http://127.0.0.1:5173",
    ]

    # Пополнение галереи из видеопотока: новые безымянные кластеры + докидывание
    # кадров известным людям. На матчинг не влияет — распознавание идёт всегда.
    AUTO_ENROLLMENT: bool = False
    # Выставочный запуск: все камеры работают без записи детекций и поиска по галерее.
    MIRROR_ONLY: bool = False
    MIRROR_MAX_FPS: float = Field(default=8, gt=0, le=60)
    # Потолок авто-захваченных фото на человека; лишние вытесняются по quality.
    # Загруженные вручную (source="uploaded") под лимит не попадают.
    CAPTURED_PHOTO_CAP: int = 5

    # Real-time pipeline. Reader continuously replaces one frame slot, so slow
    # inference never builds an unbounded queue of stale frames.
    CAPTURE_BUFFER_SIZE: int = 1
    CAPTURE_OPEN_TIMEOUT_MS: int = 5_000
    CAPTURE_READ_TIMEOUT_MS: int = 2_000
    EMOTION_FACE_MARGIN: float = 0.22
    EMOTION_SMOOTHING_ALPHA: float = 0.35
    EMOTION_TRACK_TTL_SECONDS: float = 1.5
    EMOTION_TRACK_IOU_THRESHOLD: float = 0.25
    MAX_UPLOAD_BYTES: int = 10 * 1024 * 1024

    model_config = {"env_file": ".env"}


settings = Settings()

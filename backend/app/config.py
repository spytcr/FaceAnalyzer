from pydantic_settings import BaseSettings
from pathlib import Path

_ROOT = Path(__file__).parent.parent


class Settings(BaseSettings):
    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/emotion_db"
    SYNC_DATABASE_URL: str = "postgresql+psycopg2://postgres:postgres@localhost:5432/emotion_db"
    MODEL_CHECKPOINT: str = str(_ROOT / "emotion_cnn_v3_best (5).pth")
    UPLOADS_DIR: str = str(_ROOT / "uploads")
    UNRECOGNIZED_DIR: str = str(_ROOT / "unrecognized")
    CORS_ORIGINS: list[str] = [
        "http://localhost:5173",
        "http://localhost:3000",
        "http://127.0.0.1:5173",
    ]

    model_config = {"env_file": ".env"}


settings = Settings()

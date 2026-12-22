import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from app.config import settings
from app.database import async_engine, Base
from app.routers import cameras, persons, statistics, stream
from app.services.stream_manager import stream_manager

import app.models.db_models

logger = logging.getLogger(__name__)


def _preload_models() -> None:
    """Скачивает и инициализирует InsightFace + EmotionCNN до первого запроса."""
    from app.services.face_recognizer import _get_analyzer
    from app.models.emotion_cnn import get_emotion_model
    logger.info("Загрузка InsightFace buffalo_l…")
    if _get_analyzer() is None:
        raise RuntimeError("InsightFace failed to initialize")
    logger.info("Загрузка EmotionCNN…")
    get_emotion_model()
    logger.info("Модели готовы.")


async def _autostart_cameras() -> None:
    """Запускает воркеры сбора статистики для всех активных камер."""
    from sqlalchemy import select
    from app.database import AsyncSessionLocal
    from app.models.db_models import Camera
    from app.routers.cameras import build_stream_url

    async with AsyncSessionLocal() as db:
        result = await db.execute(select(Camera).where(Camera.is_active.is_(True)))
        cameras = result.scalars().all()

    for camera in cameras:
        stream_manager.start_stream(camera.id, build_stream_url(camera), camera.type)
        logger.info("Autostarted worker for camera %d (%s)", camera.id, camera.name)


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with async_engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)

    for d in [settings.UPLOADS_DIR, settings.UNRECOGNIZED_DIR]:
        Path(d).mkdir(parents=True, exist_ok=True)

    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, _preload_models)
    if not settings.MIRROR_ONLY:
        await _autostart_cameras()

    yield

    stream_manager.stop_all()


app = FastAPI(title="Face Analyzer", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(cameras.router)
app.include_router(stream.router)
app.include_router(statistics.router)
app.include_router(persons.router)


@app.get("/api/health")
async def health():
    return {"status": "ok"}

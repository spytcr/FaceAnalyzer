import asyncio
import logging
from contextlib import suppress

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.database import AsyncSessionLocal
from app.models.db_models import Camera
from app.routers.cameras import build_stream_url
from app.services.stream_manager import stream_manager

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/stream", tags=["stream"])

_WS_FPS = 25  # максимальный FPS отправки клиенту
_WS_SLEEP = 1.0 / _WS_FPS
_FIRST_FRAME_ATTEMPTS = 20
_FIRST_FRAME_DELAY = 0.1


@router.websocket("/{camera_id}/ws")
async def ws_stream(websocket: WebSocket, camera_id: int):
    async with AsyncSessionLocal() as db:
        camera = await db.get(Camera, camera_id)

    if not camera or not camera.is_active:
        await websocket.close(1008, "Camera not found")
        return

    if not stream_manager.is_streaming(camera_id):
        stream_manager.start_stream(camera_id, build_stream_url(camera), camera.type)
        # Камера открывается ~0.5–1 с; ждём первый кадр, чтобы не гнать пустоту.
        for _ in range(_FIRST_FRAME_ATTEMPTS):
            await asyncio.sleep(_FIRST_FRAME_DELAY)
            if stream_manager.get_latest_frame(camera_id):
                break

    await websocket.accept()

    last_frame: bytes | None = None
    client_event = asyncio.create_task(websocket.receive())
    try:
        while True:
            frame = stream_manager.get_latest_frame(camera_id)

            # Сравнение по идентичности: воркер подменяет объект целиком,
            # поэтому `is not` отсекает повторную отправку того же кадра.
            if frame is not None and frame is not last_frame:
                await websocket.send_bytes(frame)
                last_frame = frame

            done, _ = await asyncio.wait({client_event}, timeout=_WS_SLEEP)
            if client_event in done:
                message = client_event.result()
                if message["type"] == "websocket.disconnect":
                    break
                client_event = asyncio.create_task(websocket.receive())

    except WebSocketDisconnect:
        pass
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.debug("WS stream for camera %d closed", camera_id, exc_info=True)
    finally:
        client_event.cancel()
        with suppress(asyncio.CancelledError):
            await client_event


@router.websocket("/{camera_id}/mirror")
async def ws_mirror(websocket: WebSocket, camera_id: int):
    async with AsyncSessionLocal() as db:
        camera = await db.get(Camera, camera_id)

    if not camera or not camera.is_active:
        await websocket.close(1008, "Camera not found")
        return

    stream_manager.start_stream(camera_id, build_stream_url(camera), camera.type)
    await websocket.accept()
    last_scene = None
    loop = asyncio.get_running_loop()
    last_update = loop.time()
    try:
        while stream_manager.is_streaming(camera_id):
            scene = stream_manager.get_latest_scene(camera_id)
            if scene is not None and scene is not last_scene:
                await websocket.send_json(scene)
                last_scene = scene
                last_update = loop.time()
            elif loop.time() - last_update > 15:
                break
            await asyncio.sleep(_WS_SLEEP)
        await websocket.close(1011, "Camera unavailable")
    except WebSocketDisconnect:
        pass

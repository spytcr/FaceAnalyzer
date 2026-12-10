import asyncio
from collections import Counter
from contextlib import asynccontextmanager, suppress

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.config import settings
from app.database import AsyncSessionLocal
from app.models.db_models import Camera
from app.routers.cameras import build_stream_url
from app.services.stream_manager import stream_manager

router = APIRouter(prefix="/api/stream", tags=["stream"])

_WS_SLEEP = 1 / 25
_viewers: Counter[int] = Counter()
_viewer_lock = asyncio.Lock()


@asynccontextmanager
async def _watch_camera(camera: Camera):
    camera_id = camera.id
    async with _viewer_lock:
        stream_manager.start_stream(camera_id, build_stream_url(camera), camera.type)
        _viewers[camera_id] += 1
    try:
        yield
    finally:
        async with _viewer_lock:
            _viewers[camera_id] -= 1
            if _viewers[camera_id] == 0:
                del _viewers[camera_id]
                if settings.MIRROR_ONLY:
                    # Finish releasing the device before another viewer reopens it.
                    await asyncio.to_thread(stream_manager.stop_stream, camera_id)


async def _stream(websocket: WebSocket, camera_id: int, mirror: bool):
    async with AsyncSessionLocal() as db:
        camera = await db.get(Camera, camera_id)
    if not camera or not camera.is_active:
        await websocket.close(1008, "Camera not found")
        return

    latest = stream_manager.get_latest_scene if mirror else stream_manager.get_latest_frame
    send = websocket.send_json if mirror else websocket.send_bytes
    await websocket.accept()
    async with _watch_camera(camera):
        previous = None
        loop = asyncio.get_running_loop()
        last_update = loop.time()
        client_event = asyncio.create_task(websocket.receive())
        try:
            while stream_manager.is_streaming(camera_id):
                deadline = loop.time() + _WS_SLEEP
                item = latest(camera_id) if mirror else await asyncio.to_thread(latest, camera_id)
                if item is not None and item is not previous:
                    await send(item)
                    previous = item
                    last_update = loop.time()
                elif mirror and loop.time() - last_update > 15:
                    break
                done, _ = await asyncio.wait({client_event}, timeout=max(0, deadline - loop.time()))
                if client_event in done:
                    if client_event.result()["type"] == "websocket.disconnect":
                        return
                    client_event = asyncio.create_task(websocket.receive())
            await websocket.close(1011, "Camera unavailable")
        except WebSocketDisconnect:
            pass
        finally:
            client_event.cancel()
            with suppress(asyncio.CancelledError):
                await client_event


@router.websocket("/{camera_id}/ws")
async def ws_stream(websocket: WebSocket, camera_id: int):
    await _stream(websocket, camera_id, mirror=False)


@router.websocket("/{camera_id}/mirror")
async def ws_mirror(websocket: WebSocket, camera_id: int):
    await _stream(websocket, camera_id, mirror=True)

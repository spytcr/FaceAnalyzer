import asyncio
import time
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from weakref import WeakValueDictionary

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.config import settings
from app.database import AsyncSessionLocal
from app.models.db_models import Camera
from app.routers.cameras import build_stream_url
from app.services.stream_manager import stream_manager

router = APIRouter(prefix="/api/stream", tags=["stream"])

_WS_SLEEP = 1 / 25

@dataclass
class _Viewers:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    count: int = 0


# Each subscriber keeps its group alive, including while waiting for the lock.
_viewers: WeakValueDictionary[int, _Viewers] = WeakValueDictionary()


@asynccontextmanager
async def _watch_camera(camera: Camera, *, replay_finished: bool = True):
    camera_id = camera.id
    group = _viewers.get(camera_id)
    if group is None:
        group = _viewers[camera_id] = _Viewers()
    async with group.lock:
        worker = stream_manager.start_stream(camera_id, build_stream_url(camera), camera.type,
                                             replay_finished=replay_finished)
        group.count += 1
    try:
        yield worker
    finally:
        async with group.lock:
            group.count -= 1
            if group.count == 0 and settings.MIRROR_ONLY:
                stopping = asyncio.create_task(asyncio.to_thread(stream_manager.stop_stream, camera_id))
                try:
                    await asyncio.shield(stopping)
                except asyncio.CancelledError:
                    await stopping
                    raise


async def _stream(websocket: WebSocket, camera_id: int, mirror: bool, *, replay_finished: bool = False):
    async with AsyncSessionLocal() as db:
        camera = await db.get(Camera, camera_id)
    await websocket.accept()
    if not camera or not camera.is_active:
        await websocket.close(1008, "Camera not found")
        return

    send = websocket.send_json if mirror else websocket.send_bytes
    subscribed_at = time.monotonic()
    async with _watch_camera(camera, replay_finished=replay_finished) as worker:
        previous = None
        loop = asyncio.get_running_loop()
        last_update = loop.time()
        timeout = max(15, 3 / settings.MIRROR_MAX_FPS) if settings.MIRROR_ONLY else 15
        client_event = asyncio.create_task(websocket.receive())
        try:
            while worker.is_running:
                deadline = loop.time() + _WS_SLEEP
                item = (worker.get_latest_scene(captured_after=subscribed_at) if mirror
                        else await asyncio.to_thread(worker.get_latest_frame))
                if item is not None and item is not previous:
                    await send(item)
                    previous = item
                    last_update = loop.time()
                elif mirror and loop.time() - last_update > timeout:
                    break
                done, _ = await asyncio.wait({client_event}, timeout=max(0, deadline - loop.time()))
                if client_event in done:
                    if client_event.result()["type"] == "websocket.disconnect":
                        return
                    client_event = asyncio.create_task(websocket.receive())
            if worker.file_ended:
                await websocket.close(1000, "End of file")
            else:
                await websocket.close(1011, "Camera unavailable")
        except WebSocketDisconnect:
            pass
        finally:
            client_event.cancel()
            with suppress(asyncio.CancelledError):
                await client_event


@router.websocket("/{camera_id}/ws")
async def ws_stream(websocket: WebSocket, camera_id: int, resume: bool = False):
    await _stream(websocket, camera_id, mirror=False, replay_finished=not resume)


@router.websocket("/{camera_id}/mirror")
async def ws_mirror(websocket: WebSocket, camera_id: int):
    await _stream(websocket, camera_id, mirror=True)

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import cv2
import numpy as np
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.models.db_models import EmotionDetection
from app.routers import stream
from app.services import stream_manager as streams


def test_two_viewers_and_reconnect_after_eof_count_file_samples_once(tmp_path, monkeypatch):
    # Encode the frame number into its brightness so duplicate source samples are observable.
    path = str(tmp_path / "clip.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 5, (96, 64))
    assert writer.isOpened()
    for i in range(27):
        writer.write(np.full((64, 96, 3), 2 * i, np.uint8))
    writer.release()

    engine = create_engine(f"sqlite:///{tmp_path / 'stats.db'}")
    EmotionDetection.__table__.create(engine)
    sessions = sessionmaker(engine)
    monkeypatch.setattr(streams, "SyncSessionLocal", sessions)
    monkeypatch.setattr(streams.settings, "MIRROR_ONLY", False)
    monkeypatch.setattr(streams, "get_emotion_model", lambda: (None, None, None))
    monkeypatch.setattr(streams, "predict_emotion", lambda *args: np.array([0, 0, 1, 0, 0, 0]))

    def detect(image, *, embeddings):
        x = int(image[0, 0, 0])
        return [SimpleNamespace(bbox=[x, 5, x + 24, 40], kps=None, normed_embedding=None)]

    monkeypatch.setattr(streams.fr, "get_faces", detect)
    manager = streams.StreamManager()
    monkeypatch.setattr(stream, "stream_manager", manager)
    camera = SimpleNamespace(id=1, type="file", url=path, is_active=True)
    db = AsyncMock()
    db.__aenter__.return_value.get.return_value = camera
    monkeypatch.setattr(stream, "AsyncSessionLocal", lambda: db)

    async def watch(mirror, *, resume=False):
        ws = AsyncMock()
        ws.receive = asyncio.Event().wait
        if mirror:
            await stream.ws_mirror(ws, camera.id)
        else:
            await stream.ws_stream(ws, camera.id, resume=resume)
        ws.close.assert_awaited_once_with(1000, "End of file")
        return ws

    def samples():
        with sessions() as session:
            return session.execute(select(EmotionDetection.face_x1, EmotionDetection.emotion)
                                   .order_by(EmotionDetection.id)).all()

    async def run():
        # Autostart already owns the worker when the JPEG and mirror viewers arrive.
        started = Mock(side_effect=AssertionError("Unexpected second playback"))
        manager.start_stream(camera.id, path, camera.type)
        with monkeypatch.context() as patch:
            patch.setattr(streams.StreamWorker, "start", started)
            preview, mirror = await asyncio.wait_for(asyncio.gather(watch(False), watch(True)), 12)
            assert preview.send_bytes.await_count > 0
            assert mirror.send_json.await_count > 0
            rows = samples()
            assert len(rows) == 2  # 5.4 seconds of video at one sample every two seconds.
            assert rows[0][0] < rows[1][0]
            assert all(emotion == "радость" for _, emotion in rows)
            reconnected = await asyncio.wait_for(watch(True), 1)
            reconnected.send_json.assert_not_awaited()
            resumed = await asyncio.wait_for(watch(False, resume=True), 1)
            resumed.send_bytes.assert_not_awaited()
            started.assert_not_called()
            assert samples() == rows

    try:
        asyncio.run(run())
    finally:
        manager.stop_all()
        engine.dispose()

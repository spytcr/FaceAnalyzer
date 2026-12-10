import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.routers import stream


@pytest.mark.parametrize("mirror_only", [True, False])
def test_last_viewer_controls_exhibition_camera(monkeypatch, mirror_only):
    manager = Mock()
    monkeypatch.setattr(stream, "stream_manager", manager)
    monkeypatch.setattr(stream.settings, "MIRROR_ONLY", mirror_only)
    camera = SimpleNamespace(id=1, type="usb", url="0")

    async def watch():
        with pytest.raises(ConnectionError):
            async with stream._watch_camera(camera):
                async with stream._watch_camera(camera):
                    manager.stop_stream.assert_not_called()
                manager.stop_stream.assert_not_called()
                raise ConnectionError("client disconnected")

    asyncio.run(watch())
    if mirror_only:
        manager.stop_stream.assert_called_once_with(camera.id)
    else:
        manager.stop_stream.assert_not_called()


def test_stopping_one_camera_only_blocks_its_own_subscribers(monkeypatch):
    manager = Mock()
    monkeypatch.setattr(stream, "stream_manager", manager)
    monkeypatch.setattr(stream.settings, "MIRROR_ONLY", True)
    stopping = threading.Event()
    release = threading.Event()

    def stop(camera_id):
        if camera_id == 1:
            stopping.set()
            assert release.wait(5)

    manager.stop_stream.side_effect = stop

    async def visit(camera_id):
        camera = SimpleNamespace(id=camera_id, type="usb", url=str(camera_id))
        async with stream._watch_camera(camera):
            pass

    async def run():
        first = asyncio.create_task(visit(1))
        try:
            assert await asyncio.to_thread(stopping.wait, 2)
            reconnect = asyncio.create_task(visit(1))
            await asyncio.wait_for(visit(2), 1)
            assert not reconnect.done()
            assert [call.args[0] for call in manager.start_stream.call_args_list] == [1, 2]
        finally:
            release.set()
        await asyncio.gather(first, reconnect)
        assert manager.start_stream.call_count == 3

    asyncio.run(run())

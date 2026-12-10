import asyncio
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

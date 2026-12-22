from unittest.mock import Mock, patch

import numpy as np

from app.services.latest_frame import CapturedFrame
from app.services.stream_manager import StreamWorker


def test_preview_publishes_new_capture_between_analyses_and_expires_overlay():
    worker = StreamWorker(1, "0", "usb")
    worker._reader = Mock()
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    worker._reader.get_after.side_effect = [
        CapturedFrame(image, 1, 10.1), None, CapturedFrame(image + 10, 2, 10.7)
    ]
    worker._latest_scene = {"width": 64, "height": 64, "faces": [
        {"box": (5, 5, 40, 40), "scores": {"радость": 0.9}}
    ]}
    worker._scene_captured_at = 10
    with patch("app.services.stream_manager.draw_result") as draw:
        first = worker.get_latest_frame()
        assert first.startswith(b"\xff\xd8")
        assert worker.get_latest_frame() is first
        assert worker.get_latest_frame() != first
        draw.assert_called_once()
    assert not image.any()


def test_new_mirror_subscriber_waits_for_capture_after_subscription():
    worker = StreamWorker(1, "0", "usb")
    worker._latest_scene = {"width": 64, "height": 64, "faces": []}
    worker._scene_captured_at = 10
    assert worker.get_latest_scene(captured_after=12) is None
    assert worker.get_latest_scene(captured_after=8) is worker._latest_scene
    worker._scene_captured_at = 12.5
    assert worker.get_latest_scene(captured_after=12) is worker._latest_scene

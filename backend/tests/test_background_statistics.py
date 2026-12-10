import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from app.services import stream_manager as streams


@pytest.mark.parametrize("mirror_only", [False, True])
def test_statistics_sampling_with_no_video_subscribers(monkeypatch, mirror_only):
    monkeypatch.setattr(streams.settings, "MIRROR_ONLY", mirror_only)
    face = SimpleNamespace(bbox=[4, 4, 16, 16], kps=None, normed_embedding=None)
    monkeypatch.setattr(streams.fr, "get_faces", Mock(return_value=[face]))
    monkeypatch.setattr(streams, "predict_emotion", Mock(return_value=np.array([0, 0, 1, 0, 0, 0])))
    worker = streams.StreamWorker(2, "0", "usb")
    db = Mock()
    state = SimpleNamespace(db=db, last_db_save=float("-inf"))
    frame = np.zeros((24, 24, 3), dtype=np.uint8)

    # Two frames in the same sampling interval. Neither requests a JPEG.
    for _ in range(2):
        worker._process_frame(frame, (None, None, None), state, time.monotonic())

    assert worker.get_latest_frame() is None
    if mirror_only:
        db.add.assert_not_called()
        db.commit.assert_not_called()
    else:
        db.add.assert_called_once()
        detection = db.add.call_args.args[0]
        assert detection.camera_id == 2 and detection.emotion == "радость"
        db.commit.assert_called_once()

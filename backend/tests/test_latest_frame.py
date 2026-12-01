import threading
import time
import unittest

import numpy as np

from app.services.latest_frame import LatestFrameReader


class _FakeCapture:
    def __init__(self, frame_count: int):
        self.remaining = frame_count
        self.released = False

    def read(self):
        if self.remaining <= 0:
            return False, None
        self.remaining -= 1
        return True, np.zeros((2, 2, 3), dtype=np.uint8)

    def release(self):
        self.released = True


class LatestFrameReaderTests(unittest.TestCase):
    def test_file_source_is_paced_and_stops_at_eof(self):
        capture = _FakeCapture(4)
        reader = LatestFrameReader(
            capture, threading.Event(), target_fps=40.0, max_failures=1,
            eof_is_error=False,
        )
        started = time.monotonic()
        reader.start()
        reader.join(timeout=1.0)
        elapsed = time.monotonic() - started

        self.assertGreaterEqual(elapsed, 0.07)
        self.assertLess(elapsed, 0.5)
        self.assertEqual(reader._sequence, 4)
        self.assertTrue(reader.finished)
        self.assertIsNone(reader.error)
        self.assertTrue(capture.released)


if __name__ == "__main__":
    unittest.main()

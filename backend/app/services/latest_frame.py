"""A continuously drained video source with a one-frame latest-value slot."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class CapturedFrame:
    image: np.ndarray
    sequence: int
    captured_at: float


class LatestFrameReader:
    """Read frames independently and overwrite stale frames instead of queuing."""

    def __init__(
        self,
        capture: cv2.VideoCapture,
        stop_event: threading.Event,
        target_fps: float | None = None,
        max_failures: int = 100,
        eof_is_error: bool = True,
    ):
        self.capture = capture
        self.stop_event = stop_event
        self._condition = threading.Condition()
        self._latest: Optional[CapturedFrame] = None
        self._sequence = 0
        self._reads = 0
        self._started_at = time.monotonic()
        self._consecutive_failures = 0
        self._frame_interval = 1.0 / target_fps if target_fps and target_fps > 0 else None
        self._next_read_at = time.monotonic()
        self._max_failures = max(1, max_failures)
        self._eof_is_error = eof_is_error
        self.error: Optional[str] = None
        self.finished = False
        self._thread = threading.Thread(target=self._run, daemon=True, name="frame-reader")

    def start(self) -> None:
        self._thread.start()

    def join(self, timeout: float = 3.0) -> None:
        self._thread.join(timeout=timeout)

    def get_after(self, sequence: int, timeout: float = 0.5) -> Optional[CapturedFrame]:
        with self._condition:
            self._condition.wait_for(
                lambda: self.stop_event.is_set()
                or self.finished
                or self.error is not None
                or (self._latest is not None and self._latest.sequence > sequence),
                timeout=timeout,
            )
            if self._latest is None or self._latest.sequence <= sequence:
                return None
            return self._latest

    @property
    def input_fps(self) -> float:
        elapsed = max(time.monotonic() - self._started_at, 1e-6)
        return self._reads / elapsed

    def _run(self) -> None:
        try:
            while not self.stop_event.is_set():
                if self._frame_interval is not None:
                    delay = self._next_read_at - time.monotonic()
                    if delay > 0 and self.stop_event.wait(delay):
                        break
                ok, image = self.capture.read()
                captured_at = time.monotonic()
                if not ok:
                    self._consecutive_failures += 1
                    if self._consecutive_failures >= self._max_failures:
                        if self._eof_is_error:
                            self.error = "Camera stream ended or unavailable"
                        break
                    self.stop_event.wait(0.1)
                    continue

                self._consecutive_failures = 0
                if self._frame_interval is not None:
                    self._next_read_at = max(
                        self._next_read_at + self._frame_interval,
                        captured_at,
                    )
                self._reads += 1
                with self._condition:
                    self._sequence += 1
                    self._latest = CapturedFrame(image, self._sequence, captured_at)
                    self._condition.notify_all()
        except Exception as exc:
            self.error = f"Camera read failed: {exc}"
        finally:
            self.finished = True
            self.capture.release()
            with self._condition:
                self._condition.notify_all()

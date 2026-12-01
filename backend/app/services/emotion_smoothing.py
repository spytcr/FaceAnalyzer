"""Lightweight IoU tracking and exponential smoothing for emotion probabilities."""
from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np


def bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


@dataclass
class _Track:
    bbox: tuple[int, int, int, int]
    probs: np.ndarray
    seen_at: float


class EmotionSmoother:
    def __init__(self, alpha: float = 0.35, ttl: float = 1.5, iou_threshold: float = 0.25):
        self.alpha = min(max(alpha, 0.0), 1.0)
        self.ttl = ttl
        self.iou_threshold = iou_threshold
        self._tracks: dict[int, _Track] = {}
        self._next_id = 1

    def update(
        self,
        bbox: tuple[int, int, int, int],
        probs: np.ndarray,
        now: float | None = None,
    ) -> tuple[int, np.ndarray]:
        now = time.monotonic() if now is None else now
        self._tracks = {
            track_id: track for track_id, track in self._tracks.items()
            if now - track.seen_at <= self.ttl
        }
        candidates = [
            (bbox_iou(bbox, track.bbox), track_id)
            for track_id, track in self._tracks.items()
        ]
        best_iou, track_id = max(candidates, default=(0.0, -1))
        probs = np.asarray(probs, dtype=np.float32)
        if best_iou < self.iou_threshold:
            track_id = self._next_id
            self._next_id += 1
            smoothed = probs.copy()
        else:
            previous = self._tracks[track_id].probs
            smoothed = self.alpha * probs + (1.0 - self.alpha) * previous
            smoothed /= max(float(smoothed.sum()), 1e-8)
        self._tracks[track_id] = _Track(bbox, smoothed, now)
        return track_id, smoothed.copy()

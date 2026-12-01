import unittest

import numpy as np

from app.services.emotion_smoothing import EmotionSmoother, bbox_iou


class EmotionSmoothingTests(unittest.TestCase):
    def test_iou(self):
        self.assertAlmostEqual(bbox_iou((0, 0, 10, 10), (5, 5, 15, 15)), 25 / 175)

    def test_same_face_is_smoothed(self):
        smoother = EmotionSmoother(alpha=0.25, ttl=2.0, iou_threshold=0.2)
        track1, first = smoother.update((0, 0, 20, 20), np.array([1.0, 0.0]), now=1.0)
        track2, second = smoother.update((1, 1, 21, 21), np.array([0.0, 1.0]), now=1.1)
        self.assertEqual(track1, track2)
        np.testing.assert_allclose(first, [1.0, 0.0])
        np.testing.assert_allclose(second, [0.75, 0.25])

    def test_expired_track_is_not_reused(self):
        smoother = EmotionSmoother(ttl=0.5)
        first, _ = smoother.update((0, 0, 20, 20), np.array([1.0, 0.0]), now=1.0)
        second, _ = smoother.update((0, 0, 20, 20), np.array([0.0, 1.0]), now=2.0)
        self.assertNotEqual(first, second)


if __name__ == "__main__":
    unittest.main()

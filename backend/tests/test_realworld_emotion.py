import numpy as np

from app.models.emotion_cnn import RealWorldEmotionModel


class _Recognizer:
    def predict_emotions(self, _image, logits=False):
        assert logits is False
        # anger, contempt, disgust, fear, happiness, neutral, sadness, surprise
        return ["Surprise"], np.array([[0.05, 0.20, 0.05, 0.10, 0.10, 0.20, 0.10, 0.20]])


def test_realworld_mapping_drops_contempt_and_calibrates_surprise():
    model = RealWorldEmotionModel.__new__(RealWorldEmotionModel)
    model.recognizer = _Recognizer()
    model.surprise_gain = 1.5

    probabilities = model.predict_proba(np.zeros((32, 32, 3), dtype=np.uint8))

    assert probabilities.shape == (6,)
    assert np.isclose(probabilities.sum(), 1.0)
    assert probabilities.argmax() == 5
    assert probabilities[0] > 0.0  # anger + disgust are merged

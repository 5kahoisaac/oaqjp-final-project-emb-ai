import unittest
from unittest.mock import patch

from EmotionDetection.emotion_detection import emotion_detector


def _response_text(dominant_emotion: str) -> str:
    scores = {
        "anger": 0.01,
        "disgust": 0.01,
        "fear": 0.01,
        "joy": 0.01,
        "sadness": 0.01,
    }
    scores[dominant_emotion] = 0.9
    return (
        '{"emotionPredictions":[{"emotion":{'
        f'"anger":{scores["anger"]},'
        f'"disgust":{scores["disgust"]},'
        f'"fear":{scores["fear"]},'
        f'"joy":{scores["joy"]},'
        f'"sadness":{scores["sadness"]}'
        "}}]}"
    )


class TestEmotionDetection(unittest.TestCase):
    def test_emotion_detector_returns_joy_for_glad_statement(self) -> None:
        self._assert_dominant_emotion("I am glad this happened", "joy")

    def test_emotion_detector_returns_anger_for_mad_statement(self) -> None:
        self._assert_dominant_emotion("I am really mad about this", "anger")

    def test_emotion_detector_returns_disgust_for_disgusted_statement(self) -> None:
        self._assert_dominant_emotion(
            "I feel disgusted just hearing about this",
            "disgust",
        )

    def test_emotion_detector_returns_sadness_for_sad_statement(self) -> None:
        self._assert_dominant_emotion("I am so sad about this", "sadness")

    def test_emotion_detector_returns_fear_for_afraid_statement(self) -> None:
        self._assert_dominant_emotion(
            "I am really afraid that this will happen",
            "fear",
        )

    def _assert_dominant_emotion(
        self,
        text_to_analyze: str,
        dominant_emotion: str,
    ) -> None:
        class Response:
            status_code: int = 200
            text: str = _response_text(dominant_emotion)

        with patch("emotion_detection.requests.post", return_value=Response()):
            result = emotion_detector(text_to_analyze)

        self.assertEqual(result["dominant_emotion"], dominant_emotion)


if __name__ == "__main__":
    _ = unittest.main()

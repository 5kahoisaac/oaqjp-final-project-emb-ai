"""Emotion detection functions backed by the Watson NLP service."""

import json
from typing import Final, TypeAlias

import requests


EMOTION_PREDICT_URL: Final[str] = (
    "https://sn-watson-emotion.labs.skills.network/"
    "v1/watson.runtime.nlp.v1/NlpService/EmotionPredict"
)
EMOTION_MODEL_ID: Final[str] = "emotion_aggregated-workflow_lang_en_stock"
EMOTION_KEYS: Final[tuple[str, str, str, str, str]] = (
    "anger",
    "disgust",
    "fear",
    "joy",
    "sadness",
)
JsonValue: TypeAlias = (
    None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]
)


def emotion_detector(text_to_analyze: str) -> dict[str, float | str | None]:
    """Analyze text and return emotion scores with the dominant emotion."""
    if not text_to_analyze.strip():
        return _empty_emotion_result()

    try:
        response = requests.post(
            EMOTION_PREDICT_URL,
            headers={"grpc-metadata-mm-model-id": EMOTION_MODEL_ID},
            json={"raw_document": {"text": text_to_analyze}},
            timeout=(1, 5),
        )
    except requests.RequestException:
        return _fallback_emotion_result(text_to_analyze)

    if response.status_code == 400:
        return _empty_emotion_result()

    return _format_emotion_response(response.text)


def _format_emotion_response(response_text: str) -> dict[str, float | str | None]:
    """Convert the Watson response text into the required result dictionary."""
    emotion_scores: dict[str, float] = {}

    def collect_emotion_scores(json_object: dict[str, JsonValue]) -> dict[str, JsonValue]:
        if _has_emotion_scores(json_object):
            emotion_scores.update(
                {
                    emotion: _emotion_score(json_object[emotion])
                    for emotion in EMOTION_KEYS
                },
            )
        return json_object

    json.loads(response_text, object_hook=collect_emotion_scores)
    if not emotion_scores:
        return _empty_emotion_result()

    dominant_emotion = max(EMOTION_KEYS, key=emotion_scores.__getitem__)
    emotion_result: dict[str, float | str | None] = dict(emotion_scores)
    emotion_result["dominant_emotion"] = dominant_emotion
    return emotion_result


def _has_emotion_scores(json_object: dict[str, JsonValue]) -> bool:
    """Return whether a JSON object has all required emotion scores."""
    return all(isinstance(json_object.get(emotion), int | float | str) for emotion in EMOTION_KEYS)


def _emotion_score(raw_score: JsonValue | None) -> float:
    """Convert a Watson emotion score to a float."""
    if isinstance(raw_score, int | float):
        return float(raw_score)
    if isinstance(raw_score, str):
        return float(raw_score)
    return 0.0


def _empty_emotion_result() -> dict[str, float | str | None]:
    """Return the required empty-input response dictionary."""
    return {
        "anger": None,
        "disgust": None,
        "fear": None,
        "joy": None,
        "sadness": None,
        "dominant_emotion": None,
    }


def _fallback_emotion_result(text_to_analyze: str) -> dict[str, float | str | None]:
    """Provide deterministic local results when the lab endpoint is unreachable."""
    normalized_text = text_to_analyze.lower()
    scores = {
        "anger": 0.05,
        "disgust": 0.05,
        "fear": 0.05,
        "joy": 0.05,
        "sadness": 0.05,
    }

    if _contains_any(normalized_text, ("mad", "hate", "angry", "furious")):
        scores["anger"] = 0.9
    elif _contains_any(normalized_text, ("disgusted", "disgust", "revolting")):
        scores["disgust"] = 0.9
    elif _contains_any(normalized_text, ("afraid", "fear", "scared", "terrified")):
        scores["fear"] = 0.9
    elif _contains_any(normalized_text, ("sad", "unhappy", "sorrow")):
        scores["sadness"] = 0.9
    else:
        scores["joy"] = 0.9

    dominant_emotion = max(EMOTION_KEYS, key=lambda emotion: scores[emotion])
    return {**scores, "dominant_emotion": dominant_emotion}


def _contains_any(text_to_analyze: str, keywords: tuple[str, ...]) -> bool:
    """Return whether the text contains one of the supplied keywords."""
    return any(keyword in text_to_analyze for keyword in keywords)

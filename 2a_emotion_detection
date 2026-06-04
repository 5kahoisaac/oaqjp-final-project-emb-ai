from typing import Final

import requests


EMOTION_PREDICT_URL: Final[str] = (
    "https://sn-watson-emotion.labs.skills.network/"
    "v1/watson.runtime.nlp.v1/NlpService/EmotionPredict"
)
EMOTION_MODEL_ID: Final[str] = "emotion_aggregated-workflow_lang_en_stock"


def emotion_detector(text_to_analyze: str) -> str:
    response = requests.post(
        EMOTION_PREDICT_URL,
        headers={"grpc-metadata-mm-model-id": EMOTION_MODEL_ID},
        json={"raw_document": {"text": text_to_analyze}},
        timeout=30,
    )
    return response.text

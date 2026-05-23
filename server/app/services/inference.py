from app.services.classifier import (
    FEATURE_FIELDS,
    FEATURE_LENGTH,
    MIN_HAND_DETECTION_RATIO,
    classifier,
    hand_detection_ratio,
)
from app.services.tts_client import tts_client


def describe_lstm_model_input(frame_count: int) -> dict:
    return {
        "shape": [1, classifier.seq_len, FEATURE_LENGTH],
        "sourceFrameCount": frame_count,
        "featureFields": FEATURE_FIELDS,
        "featureOrder": [
            "pose_keypoints_2d[0:75]",
            "hand_left_keypoints_2d[75:138]",
            "hand_right_keypoints_2d[138:201]",
        ],
    }


def run_inference(session_id: str, frames: list) -> dict:
    classification = classifier.classify(frames)
    model_input = describe_lstm_model_input(len(frames))
    hand_ratio = round(hand_detection_ratio(frames), 3)

    if classification is None:
        return {
            "type": "inference:none",
            "sessionId": session_id,
            "frameCount": len(frames),
            "modelInput": model_input,
            "handDetectionRatio": hand_ratio,
            "minHandDetectionRatio": MIN_HAND_DETECTION_RATIO,
            "reason": "no-supported-sign-detected",
        }

    tts_result = tts_client.speak_once(session_id, classification.text)

    return {
        "type": "inference:final",
        "sessionId": session_id,
        "text": classification.text,
        "label": classification.label,
        "confidence": classification.confidence,
        "frameCount": len(frames),
        "modelInput": model_input,
        "handDetectionRatio": hand_ratio,
        "tts": {
            "sent": tts_result.sent,
            "reason": tts_result.reason,
        },
    }

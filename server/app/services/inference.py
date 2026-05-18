from app.services.classifier import classifier
from app.services.model_input import describe_model_input
from app.services.tts_client import tts_client


def run_inference(session_id: str, frames: list) -> dict:
    model_input = describe_model_input(frames)
    classification = classifier.classify(frames)

    if classification is None:
        return {
            "type": "inference:none",
            "sessionId": session_id,
            "frameCount": len(frames),
            "modelInput": model_input,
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
        "tts": {
            "sent": tts_result.sent,
            "reason": tts_result.reason,
        },
    }

import requests

MENTRA_BRIDGE_URL = "http://127.0.0.1:3000/golden-sign/speak"


def run_dummy_inference(frames: list) -> dict:
    result_text = "가슴이 답답해요"

    try:
        requests.post(
            MENTRA_BRIDGE_URL,
            json={"text": result_text},
            timeout=2,
        )
    except Exception as e:
        print("Mentra bridge call failed:", e)

    return {
        "type": "inference:final",
        "text": result_text,
        "confidence": 0.92,
        "frameCount": len(frames),
    }
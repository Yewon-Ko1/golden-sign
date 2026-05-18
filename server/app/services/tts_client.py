import os
import time
from dataclasses import dataclass

import requests

MENTRA_BRIDGE_URL = os.getenv(
    "MENTRA_BRIDGE_URL",
    "http://127.0.0.1:3000/golden-sign/speak",
)
TTS_DEDUPE_SECONDS = float(os.getenv("TTS_DEDUPE_SECONDS", "5"))


@dataclass
class TtsResult:
    sent: bool
    reason: str


class TtsClient:
    def __init__(self):
        self.last_text_by_session = {}
        self.last_sent_at_by_session = {}

    def speak_once(self, session_id: str, text: str) -> TtsResult:
        now = time.monotonic()
        last_text = self.last_text_by_session.get(session_id)
        last_sent_at = self.last_sent_at_by_session.get(session_id, 0)

        if last_text == text and now - last_sent_at < TTS_DEDUPE_SECONDS:
            return TtsResult(sent=False, reason="duplicate-suppressed")

        try:
            response = requests.post(
                MENTRA_BRIDGE_URL,
                json={"sessionId": session_id, "text": text},
                timeout=2,
            )
            response.raise_for_status()
        except Exception as exc:
            print("Mentra bridge call failed:", exc)
            return TtsResult(sent=False, reason="bridge-call-failed")

        self.last_text_by_session[session_id] = text
        self.last_sent_at_by_session[session_id] = now
        return TtsResult(sent=True, reason="sent")


tts_client = TtsClient()

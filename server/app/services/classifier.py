from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _load_env_file() -> None:
    env_path = Path(__file__).resolve().parents[2] / ".env"

    if not env_path.exists():
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()

        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


_load_env_file()

FEATURE_FIELDS = [
    "pose_keypoints_2d",
    "hand_left_keypoints_2d",
    "hand_right_keypoints_2d",
]
FEATURE_LENGTH = 201
DEFAULT_CLASS_NAMES = ["\uB2E4\uB9AC", "\uBA38\uB9AC", "\uBAA9", "\uADC0", "\uD1B5\uC99D"]
MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "lstm_tuned_sign_model.keras"
MODEL_CONFIDENCE_THRESHOLD = float(os.getenv("MODEL_CONFIDENCE_THRESHOLD", "0.0"))
MIN_HAND_DETECTION_RATIO = float(os.getenv("MIN_HAND_DETECTION_RATIO", "0.3"))



@dataclass
class Classification:
    text: str
    confidence: float
    label: str


def _field_to_points(frame: dict, field_name: str) -> np.ndarray:
    values = frame.get("people", {}).get(field_name, [])
    arr = np.array(values, dtype=np.float32)

    if arr.size == 0:
        return np.zeros((0, 3), dtype=np.float32)

    point_count = arr.size // 3
    return arr[: point_count * 3].reshape(point_count, 3)


def _normalize_points(points: np.ndarray) -> np.ndarray:
    result = points.copy()

    if result.size == 0:
        return result

    confidence = result[:, 2]
    visible = confidence > 0

    if visible.sum() == 0:
        return result

    center_x = result[visible, 0].mean()
    center_y = result[visible, 1].mean()

    result[:, 0] = result[:, 0] - center_x
    result[:, 1] = result[:, 1] - center_y

    scale_x = result[visible, 0].std()
    scale_y = result[visible, 1].std()
    scale = max(float(scale_x), float(scale_y), 1.0)

    result[:, 0] = result[:, 0] / scale
    result[:, 1] = result[:, 1] / scale

    return result


def frame_to_lstm_feature(frame: dict) -> np.ndarray:
    points = [_field_to_points(frame, field_name) for field_name in FEATURE_FIELDS]
    all_points = np.concatenate(points, axis=0)
    all_points = _normalize_points(all_points)
    feature = all_points.reshape(-1).astype(np.float32)

    if feature.shape[0] != FEATURE_LENGTH:
        padded = np.zeros((FEATURE_LENGTH,), dtype=np.float32)
        copy_length = min(FEATURE_LENGTH, feature.shape[0])
        padded[:copy_length] = feature[:copy_length]
        return padded

    return feature


def resize_sequence(sequence: np.ndarray, seq_len: int) -> np.ndarray:
    frame_count = len(sequence)

    if frame_count == 0:
        return np.zeros((seq_len, FEATURE_LENGTH), dtype=np.float32)

    if frame_count < seq_len:
        padded = np.zeros((seq_len, FEATURE_LENGTH), dtype=np.float32)
        padded[:frame_count] = sequence
        return padded

    selected_index = np.linspace(0, frame_count - 1, seq_len).astype(np.int32)
    return sequence[selected_index]


def frames_to_lstm_input(frames: list[dict], seq_len: int) -> np.ndarray:
    sequence = np.array([frame_to_lstm_feature(frame) for frame in frames], dtype=np.float32)
    sequence = resize_sequence(sequence, seq_len)
    return np.expand_dims(sequence, axis=0)


def _has_hand_keypoints(frame: dict) -> bool:
    people = frame.get("people", {})

    for field_name in ("hand_left_keypoints_2d", "hand_right_keypoints_2d"):
        points = _field_to_points({"people": people}, field_name)

        if points.size > 0 and np.any(points[:, 2] > 0):
            return True

    return False


def hand_detection_ratio(frames: list[dict]) -> float:
    if not frames:
        return 0.0

    hand_frame_count = sum(1 for frame in frames if _has_hand_keypoints(frame))
    return hand_frame_count / len(frames)


class KeypointClassifier:
    def __init__(self):
        self.model = None
        self.seq_len = 30
        self.class_names = DEFAULT_CLASS_NAMES
        self.model_path = MODEL_PATH

    def _load_model(self):
        if self.model is not None:
            return self.model

        if not self.model_path.exists():
            raise FileNotFoundError(f"Keras model not found: {self.model_path}")

        import tensorflow as tf

        self.model = tf.keras.models.load_model(self.model_path)
        input_shape = self.model.input_shape

        if len(input_shape) >= 3 and input_shape[1] is not None:
            self.seq_len = int(input_shape[1])

        return self.model

    def classify(self, frames: list) -> Classification | None:
        if not frames:
            return None

        if hand_detection_ratio(frames) < MIN_HAND_DETECTION_RATIO:
            return None

        model = self._load_model()
        model_input = frames_to_lstm_input(frames, self.seq_len)
        probabilities = model.predict(model_input, verbose=0)[0]

        class_id = int(np.argmax(probabilities))
        confidence = float(probabilities[class_id])

        if confidence < MODEL_CONFIDENCE_THRESHOLD:
            return None

        label = self.class_names[class_id]
        return Classification(
            text=label,
            confidence=round(confidence, 3),
            label=label,
        )


classifier = KeypointClassifier()

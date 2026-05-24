from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any

import numpy as np

from .path_resolver import LABEL_MAP_CANDIDATES, MODEL_NOT_FOUND_MESSAGE


@dataclass(frozen=True)
class PredictionResult:
    raw_top1: str
    top1_confidence: float
    top2_label: str
    top2_confidence: float
    margin: float
    top_k: list[dict[str, float | int | str]]
    inference_ms: float
    input_shape: tuple[int, ...]


class InferenceRunner:
    def __init__(self, model_path: Path, label_map_paths: list[Path] | None = None) -> None:
        self.model_path = Path(model_path)
        self.label_map_paths = label_map_paths or list(LABEL_MAP_CANDIDATES)
        self.class_names, self.label_map_source = load_label_map(self.label_map_paths)
        self.model = None
        self.load_error: str | None = None
        self.model_input_shape: tuple[Any, ...] | None = None
        self._load_model()

    @property
    def available(self) -> bool:
        return self.model is not None

    @property
    def expected_sequence_length(self) -> int | None:
        if self.model_input_shape and len(self.model_input_shape) >= 3:
            value = self.model_input_shape[1]
            if value is not None:
                return int(value)
        return None

    @property
    def status_text(self) -> str:
        if self.available:
            return f"loaded: {self.model_path}"
        return self.load_error or "model is not loaded"

    def predict(self, model_input: np.ndarray, top_k: int = 5) -> PredictionResult:
        if self.model is None:
            raise RuntimeError(self.load_error or "Model is not loaded")

        self._validate_shape(model_input)
        start = time.perf_counter()
        raw = self.model.predict(model_input, verbose=0)
        inference_ms = (time.perf_counter() - start) * 1000.0

        probabilities = _as_probabilities(np.asarray(raw)[0])
        order = np.argsort(probabilities)[::-1][:top_k]
        top = [
            {
                "rank": rank + 1,
                "index": int(index),
                "label": self._label(int(index)),
                "confidence": float(probabilities[index]),
            }
            for rank, index in enumerate(order)
        ]
        top1 = top[0] if top else {"label": "class_0", "confidence": 0.0}
        top2 = top[1] if len(top) > 1 else {"label": "", "confidence": 0.0}
        return PredictionResult(
            raw_top1=str(top1["label"]),
            top1_confidence=float(top1["confidence"]),
            top2_label=str(top2["label"]),
            top2_confidence=float(top2["confidence"]),
            margin=float(top1["confidence"]) - float(top2["confidence"]),
            top_k=top,
            inference_ms=inference_ms,
            input_shape=tuple(model_input.shape),
        )

    def _load_model(self) -> None:
        if not self.model_path.exists():
            self.load_error = f"{MODEL_NOT_FOUND_MESSAGE} 입력 경로: {self.model_path}"
            return

        try:
            os.environ.setdefault(
                "MPLCONFIGDIR",
                str(Path(tempfile.gettempdir()) / "golden_sign_matplotlib_cache"),
            )
            import tensorflow as tf

            self.model = tf.keras.models.load_model(self.model_path)
            self.model_input_shape = tuple(self.model.input_shape)
        except Exception as exc:
            self.load_error = f"모델 로드 실패: {exc}"
            self.model = None

    def _validate_shape(self, model_input: np.ndarray) -> None:
        if self.model_input_shape is None:
            return

        expected = self.model_input_shape
        current = tuple(model_input.shape)
        if len(expected) != len(current):
            raise ValueError(f"Input rank mismatch: model={expected}, current={current}")

        for exp, cur in zip(expected, current):
            if exp is not None and int(exp) != int(cur):
                raise ValueError(f"Input shape mismatch: model={expected}, current={current}")

    def _label(self, index: int) -> str:
        if 0 <= index < len(self.class_names):
            return self.class_names[index]
        return f"class_{index}"


def load_label_map(paths: list[Path]) -> tuple[list[str], str]:
    for path in paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        class_names = _class_names_from_json(data)
        if class_names:
            return class_names, str(path)
    return [], "fallback class_N"


def _class_names_from_json(data: Any) -> list[str]:
    if isinstance(data, list):
        return [str(item) for item in data]
    if not isinstance(data, dict):
        return []
    if isinstance(data.get("class_names"), list):
        return [str(item) for item in data["class_names"]]
    if isinstance(data.get("label_to_number"), dict):
        pairs = [(int(value), str(key)) for key, value in data["label_to_number"].items()]
        return [label for _, label in sorted(pairs)]
    pairs: list[tuple[int, str]] = []
    for key, value in data.items():
        try:
            pairs.append((int(key), str(value)))
        except (TypeError, ValueError):
            return []
    return [label for _, label in sorted(pairs)]


def _as_probabilities(values: np.ndarray) -> np.ndarray:
    values = values.astype("float64")
    if np.all(values >= 0) and np.isclose(values.sum(), 1.0, atol=1e-3):
        return values
    shifted = values - np.max(values)
    exp = np.exp(shifted)
    return exp / np.sum(exp)

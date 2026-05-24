from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from .config import DEFAULT_CLASS_NAMES


@dataclass(frozen=True)
class PredictionResult:
    label: str
    confidence: float
    top3: list[tuple[str, float]]
    inference_ms: float
    input_shape: tuple[int, ...]


class InferenceAdapter:
    def __init__(self, model_path: Path, config_path: Path) -> None:
        self.model_path = Path(model_path)
        self.config_path = Path(config_path)
        self.class_names = list(DEFAULT_CLASS_NAMES)
        self.feature_fields: list[str] | None = None
        self.model = None
        self.load_error: str | None = None
        self.model_input_shape: tuple[Any, ...] | None = None
        self._load_config()
        self._load_model()

    @property
    def available(self) -> bool:
        return self.model is not None

    def predict(self, model_input: np.ndarray) -> PredictionResult:
        if self.model is None:
            raise RuntimeError(self.load_error or "Model is not loaded")

        self._validate_shape(model_input)
        start = time.perf_counter()
        raw = self.model.predict(model_input, verbose=0)
        inference_ms = (time.perf_counter() - start) * 1000.0
        probabilities = _as_probabilities(np.asarray(raw)[0])
        order = np.argsort(probabilities)[::-1][:3]
        top3 = [(self._label(int(index)), float(probabilities[index])) for index in order]
        label, confidence = top3[0]
        return PredictionResult(
            label=label,
            confidence=confidence,
            top3=top3,
            inference_ms=inference_ms,
            input_shape=tuple(model_input.shape),
        )

    def _load_config(self) -> None:
        if not self.config_path.exists():
            return
        with self.config_path.open("r", encoding="utf-8") as f:
            config = json.load(f)
        self.class_names = list(config.get("class_names", self.class_names))
        self.feature_fields = config.get("feature_fields")

    def _load_model(self) -> None:
        if not self.model_path.exists():
            self.load_error = (
                f"Model file not found: {self.model_path}. "
                "Run lstm_tuning.ipynb and save the model, or update config.py."
            )
            return

        try:
            import tensorflow as tf

            self.model = tf.keras.models.load_model(self.model_path)
            self.model_input_shape = tuple(self.model.input_shape)
        except Exception as exc:
            self.load_error = f"Failed to load model: {exc}"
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


def _as_probabilities(values: np.ndarray) -> np.ndarray:
    values = values.astype("float64")
    if np.all(values >= 0) and np.isclose(values.sum(), 1.0, atol=1e-3):
        return values
    shifted = values - np.max(values)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


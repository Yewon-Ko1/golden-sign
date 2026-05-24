from __future__ import annotations

from collections import deque

import numpy as np


class SequenceBuffer:
    def __init__(self, window_size: int = 30) -> None:
        self.window_size = window_size
        self._frames: deque[np.ndarray] = deque(maxlen=window_size)

    def append(self, feature: np.ndarray) -> None:
        self._frames.append(feature.astype("float32"))

    def clear(self) -> None:
        self._frames.clear()

    def __len__(self) -> int:
        return len(self._frames)

    @property
    def ready(self) -> bool:
        return len(self._frames) == self.window_size

    def as_model_input(self) -> np.ndarray:
        if not self.ready:
            raise ValueError(f"Buffer is not full: {len(self._frames)}/{self.window_size}")
        window = np.array(list(self._frames), dtype="float32")
        return np.expand_dims(window, axis=0)

    def resized_segment(self, segment_features: list[np.ndarray]) -> np.ndarray:
        if not segment_features:
            raise ValueError("Cannot resize an empty segment")

        sequence = np.array(segment_features, dtype="float32")
        selected_index = np.linspace(0, len(sequence) - 1, self.window_size).astype("int32")
        return np.expand_dims(sequence[selected_index], axis=0)


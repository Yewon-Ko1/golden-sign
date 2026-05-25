from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SequenceSampleResult:
    model_input: np.ndarray
    indices: list[int]
    padded_count: int


def sample_sequence(features: list[np.ndarray], sequence_length: int) -> SequenceSampleResult:
    if not features:
        raise ValueError("valid keypoint frame이 없어 추론할 수 없습니다.")

    frame_count = len(features)
    if frame_count >= sequence_length:
        indices = np.linspace(0, frame_count - 1, sequence_length).astype(int)
        sequence = [features[int(index)] for index in indices]
        padded_count = 0
    else:
        indices = list(np.arange(frame_count, dtype=int))
        sequence = list(features)
        last = features[-1]
        padded_count = sequence_length - frame_count
        sequence.extend([last] * padded_count)
        indices.extend([frame_count - 1] * padded_count)

    model_input = np.expand_dims(np.stack(sequence, axis=0).astype("float32"), axis=0)
    return SequenceSampleResult(
        model_input=model_input,
        indices=[int(index) for index in indices],
        padded_count=int(padded_count),
    )

from __future__ import annotations

from typing import Iterable

import numpy as np


UPPER_BODY_ONLY = True
POSE_CONF_THRESHOLD = 0.05
BODY25_LOWER_INDICES = [10, 11, 13, 14, 19, 20, 21, 22, 23, 24]
BODY25_LOWER_INDEX_SET = set(BODY25_LOWER_INDICES)


def zero_out_lower_body_pose2d(pose_keypoints_2d: list[float]) -> list[float]:
    if len(pose_keypoints_2d) != 75:
        raise ValueError(f"pose_keypoints_2d length must be 75, got {len(pose_keypoints_2d)}")

    cleaned = pose_keypoints_2d[:]
    for index in BODY25_LOWER_INDICES:
        base = index * 3
        cleaned[base : base + 3] = [0.0, 0.0, 0.0]
    return cleaned


def zero_out_lower_body_pose3d(pose_keypoints_3d: list[float]) -> list[float]:
    if len(pose_keypoints_3d) != 100:
        raise ValueError(f"pose_keypoints_3d length must be 100, got {len(pose_keypoints_3d)}")

    cleaned = pose_keypoints_3d[:]
    for index in BODY25_LOWER_INDICES:
        base = index * 4
        cleaned[base : base + 4] = [0.0, 0.0, 0.0, 0.0]
    return cleaned


def zero_out_lower_body_pose_points(points: np.ndarray) -> np.ndarray:
    cleaned = points.copy()
    for index in BODY25_LOWER_INDICES:
        if index < len(cleaned):
            cleaned[index, :] = 0.0
    return cleaned


def lower_body_indices_text(indices: Iterable[int] = BODY25_LOWER_INDICES) -> str:
    return ",".join(str(index) for index in indices)

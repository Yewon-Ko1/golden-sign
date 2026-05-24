from __future__ import annotations

from typing import Iterable

import numpy as np


UPPER_BODY_ONLY = True
POSE_CONF_THRESHOLD = 0.05
BODY25_LOWER_INDICES = [10, 11, 13, 14, 19, 20, 21, 22, 23, 24]
BODY25_LOWER_INDEX_SET = set(BODY25_LOWER_INDICES)

BODY25_UPPER_CONNECTIONS = [
    (1, 0),
    (1, 2),
    (2, 3),
    (3, 4),
    (1, 5),
    (5, 6),
    (6, 7),
    (1, 8),
    (8, 9),
    (8, 12),
]


def zero_out_lower_body_pose2d(pose_keypoints_2d: list[float]) -> list[float]:
    """OpenPose BODY_25 pose_keypoints_2d에서 무릎 아래 하체 추정 좌표를 비활성화한다."""
    if len(pose_keypoints_2d) != 75:
        raise ValueError(f"pose_keypoints_2d length must be 75, got {len(pose_keypoints_2d)}")

    cleaned = pose_keypoints_2d[:]
    for index in BODY25_LOWER_INDICES:
        base = index * 3
        cleaned[base : base + 3] = [0.0, 0.0, 0.0]
    return cleaned


def zero_out_lower_body_pose3d(pose_keypoints_3d: list[float]) -> list[float]:
    """OpenPose BODY_25 pose_keypoints_3d에서 무릎 아래 하체 추정 좌표를 비활성화한다."""
    if len(pose_keypoints_3d) != 100:
        raise ValueError(f"pose_keypoints_3d length must be 100, got {len(pose_keypoints_3d)}")

    cleaned = pose_keypoints_3d[:]
    for index in BODY25_LOWER_INDICES:
        base = index * 4
        cleaned[base : base + 4] = [0.0, 0.0, 0.0, 0.0]
    return cleaned


def zero_out_lower_body_pose_points(points: np.ndarray) -> np.ndarray:
    """BODY_25 pose point matrix에서 하체 좌표를 0으로 비활성화하되 shape는 유지한다."""
    cleaned = points.copy()
    for index in BODY25_LOWER_INDICES:
        if index < len(cleaned):
            cleaned[index, :] = 0.0
    return cleaned


def lower_body_indices_text(indices: Iterable[int] = BODY25_LOWER_INDICES) -> str:
    return ",".join(str(index) for index in indices)

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .openpose_converter import get_people_object
from .upper_body_pose import zero_out_lower_body_pose_points


NOTEBOOK_FEATURE_FIELDS = [
    "pose_keypoints_2d",
    "hand_left_keypoints_2d",
    "hand_right_keypoints_2d",
]


@dataclass(frozen=True)
class FeatureBuildResult:
    feature: np.ndarray
    field_order: list[str]
    point_count: int
    preprocess_stats: dict[str, float | int]


class FeatureBuilder:
    def __init__(
        self,
        feature_fields: list[str] | None = None,
        upper_body_only: bool = True,
    ) -> None:
        self.feature_fields = feature_fields or list(NOTEBOOK_FEATURE_FIELDS)
        self.upper_body_only = upper_body_only

    def build(self, frame_json: dict[str, Any]) -> FeatureBuildResult:
        people = get_people_object(frame_json)
        all_points = []
        pose_point_count = 0
        for field_name in self.feature_fields:
            points = _get_one_field(people, field_name)
            if self.upper_body_only and field_name == "pose_keypoints_2d":
                points = zero_out_lower_body_pose_points(points)
                pose_point_count = len(points)
            all_points.append(points)

        points = np.concatenate(all_points, axis=0).astype("float32")
        normalized, stats = _normalize_points(points)
        if self.upper_body_only and pose_point_count:
            normalized[:pose_point_count] = zero_out_lower_body_pose_points(
                normalized[:pose_point_count]
            )
        return FeatureBuildResult(
            feature=normalized.reshape(-1).astype("float32"),
            field_order=list(self.feature_fields),
            point_count=int(normalized.shape[0]),
            preprocess_stats=stats,
        )


def _get_one_field(people: dict[str, Any], field_name: str) -> np.ndarray:
    expected_points = 25 if field_name == "pose_keypoints_2d" else 21
    values = people.get(field_name, [])
    arr = np.array(values, dtype="float32")
    if len(arr) == 0:
        return np.zeros((expected_points, 3), dtype="float32")

    point_count = len(arr) // 3
    points = arr[: point_count * 3].reshape(point_count, 3)
    if point_count >= expected_points:
        return points[:expected_points]

    padded = np.zeros((expected_points, 3), dtype="float32")
    padded[:point_count] = points
    return padded


def _normalize_points(points: np.ndarray) -> tuple[np.ndarray, dict[str, float | int]]:
    result = points.copy()
    stats: dict[str, float | int] = {
        "visible_point_count": 0,
        "center_x": 0.0,
        "center_y": 0.0,
        "scale": 1.0,
    }
    if result.size == 0:
        return result, stats

    confidence = result[:, 2]
    visible = confidence > 0
    visible_count = int(visible.sum())
    stats["visible_point_count"] = visible_count
    if visible_count == 0:
        return result, stats

    center_x = float(result[visible, 0].mean())
    center_y = float(result[visible, 1].mean())
    result[:, 0] = result[:, 0] - center_x
    result[:, 1] = result[:, 1] - center_y

    scale_x = result[visible, 0].std()
    scale_y = result[visible, 1].std()
    scale = max(float(scale_x), float(scale_y), 1.0)

    result[:, 0] = result[:, 0] / scale
    result[:, 1] = result[:, 1] / scale
    stats.update({"center_x": center_x, "center_y": center_y, "scale": scale})
    return result, stats

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import NOTEBOOK_FEATURE_FIELDS
from .schema_inspector import get_people_object
from .upper_body_pose import UPPER_BODY_ONLY, zero_out_lower_body_pose_points


@dataclass(frozen=True)
class FeatureBuildResult:
    feature: np.ndarray
    field_order: list[str]
    point_count: int


class FeatureBuilder:
    """Reproduce the preprocessing in lstm_tuning.ipynb."""

    def __init__(self, feature_fields: list[str] | None = None) -> None:
        self.feature_fields = feature_fields or list(NOTEBOOK_FEATURE_FIELDS)

    def build(self, frame_json: dict[str, Any]) -> FeatureBuildResult:
        people = get_people_object(frame_json)
        all_points = []
        pose_point_count = 0
        for field_name in self.feature_fields:
            points = _get_one_field(people, field_name)
            if UPPER_BODY_ONLY and field_name == "pose_keypoints_2d":
                points = zero_out_lower_body_pose_points(points)
                pose_point_count = len(points)
            all_points.append(points)

        points = np.concatenate(all_points, axis=0).astype("float32")
        normalized = _normalize_points(points)
        if UPPER_BODY_ONLY and pose_point_count:
            normalized[:pose_point_count] = zero_out_lower_body_pose_points(
                normalized[:pose_point_count]
            )
        return FeatureBuildResult(
            feature=normalized.reshape(-1).astype("float32"),
            field_order=list(self.feature_fields),
            point_count=int(normalized.shape[0]),
        )


def _get_one_field(people: dict[str, Any], field_name: str) -> np.ndarray:
    values = people.get(field_name, [])
    arr = np.array(values, dtype="float32")
    if len(arr) == 0:
        return np.zeros((0, 3), dtype="float32")

    point_count = len(arr) // 3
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

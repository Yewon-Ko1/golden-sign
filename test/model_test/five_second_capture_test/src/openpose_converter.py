from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from .mediapipe_extractor import LandmarkResult
from .upper_body_pose import (
    BODY25_LOWER_INDICES,
    zero_out_lower_body_pose2d,
    zero_out_lower_body_pose3d,
)


@dataclass(frozen=True)
class KeypointSchema:
    pose_key: str = "pose_keypoints_2d"
    face_key: str = "face_keypoints_2d"
    left_hand_key: str = "hand_left_keypoints_2d"
    right_hand_key: str = "hand_right_keypoints_2d"
    pose_len: int = 75
    face_len: int = 210
    left_hand_len: int = 63
    right_hand_len: int = 63
    values_per_point: int = 3

    @property
    def all_key_lengths(self) -> dict[str, int]:
        return {
            self.pose_key: self.pose_len,
            self.face_key: self.face_len,
            self.left_hand_key: self.left_hand_len,
            self.right_hand_key: self.right_hand_len,
            "pose_keypoints_3d": 100,
            "face_keypoints_3d": 280,
            "hand_left_keypoints_3d": 84,
            "hand_right_keypoints_3d": 84,
        }


POSE25_FROM_MEDIAPIPE33 = [
    0,
    "neck",
    12,
    14,
    16,
    11,
    13,
    15,
    "mid_hip",
    24,
    26,
    28,
    23,
    25,
    27,
    5,
    2,
    8,
    7,
    31,
    31,
    29,
    32,
    32,
    30,
]

FACE70_FROM_MEDIAPIPE468 = [
    234, 93, 132, 58, 172, 136, 150, 149, 152, 378, 379, 365, 397, 288, 361, 323, 454,
    70, 63, 105, 66, 107,
    336, 296, 334, 293, 300,
    168, 6, 197, 195, 5, 4, 98, 2, 327,
    33, 160, 158, 133, 153, 144,
    362, 385, 387, 263, 373, 380,
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375,
    78, 95, 88, 178, 87, 14, 317, 402,
    None, None,
]


class OpenPoseJsonConverter:
    def __init__(self, upper_body_only: bool = True) -> None:
        self.upper_body_only = upper_body_only
        self.schema = KeypointSchema()
        self.example_json = default_example_json(self.schema)

    def to_openpose_json(
        self,
        landmarks: LandmarkResult,
        frame_shape: tuple[int, int, int],
        mirror_processing: bool = False,
    ) -> dict[str, Any]:
        height, width = frame_shape[:2]
        output = deepcopy(self.example_json)
        people = get_people_object(output)

        pose_points = _build_pose25(landmarks.pose_landmarks, self.upper_body_only)
        face_points = _build_face70(landmarks.face_landmarks)

        pose_keypoints_2d = flatten_landmarks_2d(
            pose_points,
            self.schema.pose_len // 3,
            width,
            height,
            mirror_processing,
        )
        if self.upper_body_only:
            pose_keypoints_2d = zero_out_lower_body_pose2d(pose_keypoints_2d)
        people[self.schema.pose_key] = pose_keypoints_2d
        people[self.schema.face_key] = flatten_landmarks_2d(
            face_points,
            self.schema.face_len // 3,
            width,
            height,
            mirror_processing,
            use_visibility=False,
        )
        people[self.schema.left_hand_key] = flatten_landmarks_2d(
            landmarks.left_hand_landmarks,
            self.schema.left_hand_len // 3,
            width,
            height,
            mirror_processing,
            use_visibility=False,
        )
        people[self.schema.right_hand_key] = flatten_landmarks_2d(
            landmarks.right_hand_landmarks,
            self.schema.right_hand_len // 3,
            width,
            height,
            mirror_processing,
            use_visibility=False,
        )

        pose_keypoints_3d = flatten_landmarks_3d(pose_points, 25)
        if self.upper_body_only:
            pose_keypoints_3d = zero_out_lower_body_pose3d(pose_keypoints_3d)
        people["pose_keypoints_3d"] = pose_keypoints_3d
        people["face_keypoints_3d"] = flatten_landmarks_3d(face_points, 70, use_visibility=False)
        people["hand_left_keypoints_3d"] = flatten_landmarks_3d(
            landmarks.left_hand_landmarks, 21, use_visibility=False
        )
        people["hand_right_keypoints_3d"] = flatten_landmarks_3d(
            landmarks.right_hand_landmarks, 21, use_visibility=False
        )
        return output


def default_example_json(schema: KeypointSchema | None = None) -> dict[str, Any]:
    schema = schema or KeypointSchema()
    people = {
        "person_id": [-1],
        schema.pose_key: [0.0] * schema.pose_len,
        schema.face_key: [0.0] * schema.face_len,
        schema.left_hand_key: [0.0] * schema.left_hand_len,
        schema.right_hand_key: [0.0] * schema.right_hand_len,
        "pose_keypoints_3d": [0.0] * 100,
        "face_keypoints_3d": [0.0] * 280,
        "hand_left_keypoints_3d": [0.0] * 84,
        "hand_right_keypoints_3d": [0.0] * 84,
    }
    return {"version": 1.3, "people": [people]}


def get_people_object(data: dict[str, Any]) -> dict[str, Any]:
    people = data.get("people", {})
    if isinstance(people, list):
        return people[0] if people else {}
    if isinstance(people, dict):
        return people
    return {}


def flatten_landmarks_2d(
    landmarks: list[Any] | None,
    count: int,
    width: int,
    height: int,
    mirror_x: bool = False,
    use_visibility: bool = True,
) -> list[float]:
    values: list[float] = []
    for index in range(count):
        lm = landmarks[index] if landmarks and index < len(landmarks) else None
        if lm is None:
            values.extend([0.0, 0.0, 0.0])
            continue

        x = float(getattr(lm, "x", 0.0)) * width
        y = float(getattr(lm, "y", 0.0)) * height
        if mirror_x:
            x = width - x
        confidence = _landmark_confidence(lm) if use_visibility else 1.0
        values.extend([x, y, confidence])
    return values


def flatten_landmarks_3d(
    landmarks: list[Any] | None,
    count: int,
    use_visibility: bool = True,
) -> list[float]:
    values: list[float] = []
    for index in range(count):
        lm = landmarks[index] if landmarks and index < len(landmarks) else None
        if lm is None:
            values.extend([0.0, 0.0, 0.0, 0.0])
            continue

        confidence = _landmark_confidence(lm) if use_visibility else 1.0
        values.extend(
            [
                float(getattr(lm, "x", 0.0)),
                float(getattr(lm, "y", 0.0)),
                float(getattr(lm, "z", 0.0)),
                confidence,
            ]
        )
    return values


def _build_pose25(
    pose_landmarks: list[Any] | None,
    upper_body_only: bool = True,
) -> list[Any | None] | None:
    if not pose_landmarks:
        return None
    result: list[Any | None] = []
    for body25_index, item in enumerate(POSE25_FROM_MEDIAPIPE33):
        if upper_body_only and body25_index in BODY25_LOWER_INDICES:
            result.append(None)
            continue
        if item == "neck":
            result.append(_average_landmark(pose_landmarks[11], pose_landmarks[12]))
        elif item == "mid_hip":
            result.append(_average_landmark(pose_landmarks[23], pose_landmarks[24]))
        else:
            result.append(pose_landmarks[item] if item < len(pose_landmarks) else None)
    return result


def _build_face70(face_landmarks: list[Any] | None) -> list[Any | None] | None:
    if not face_landmarks:
        return None
    result: list[Any | None] = []
    for openpose_index, mediapipe_index in enumerate(FACE70_FROM_MEDIAPIPE468):
        if mediapipe_index is None:
            if openpose_index == 68:
                result.append(_average_existing_landmarks(face_landmarks, [33, 133, 159, 145]))
            else:
                result.append(_average_existing_landmarks(face_landmarks, [362, 263, 386, 374]))
        elif mediapipe_index < len(face_landmarks):
            result.append(face_landmarks[mediapipe_index])
        else:
            result.append(None)
    return result


def _landmark_confidence(lm: Any) -> float:
    confidence = getattr(lm, "visibility", None)
    if confidence is None:
        confidence = getattr(lm, "presence", None)
    if confidence is None:
        return 1.0
    return float(confidence)


def _average_landmark(a: Any, b: Any) -> Any:
    class AveragedLandmark:
        pass

    lm = AveragedLandmark()
    lm.x = (float(a.x) + float(b.x)) / 2.0
    lm.y = (float(a.y) + float(b.y)) / 2.0
    lm.z = (float(getattr(a, "z", 0.0)) + float(getattr(b, "z", 0.0))) / 2.0
    lm.visibility = min(
        float(getattr(a, "visibility", 1.0)),
        float(getattr(b, "visibility", 1.0)),
    )
    return lm


def _average_existing_landmarks(landmarks: list[Any], indices: list[int]) -> Any | None:
    selected = [landmarks[index] for index in indices if index < len(landmarks)]
    if not selected:
        return None

    class AveragedLandmark:
        pass

    lm = AveragedLandmark()
    count = len(selected)
    lm.x = sum(float(item.x) for item in selected) / count
    lm.y = sum(float(item.y) for item in selected) / count
    lm.z = sum(float(getattr(item, "z", 0.0)) for item in selected) / count
    lm.visibility = 1.0
    return lm

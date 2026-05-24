from __future__ import annotations

from copy import deepcopy
from typing import Any

from .mediapipe_extractor import LandmarkResult
from .schema_inspector import KeypointSchema, get_people_object
from .upper_body_pose import (
    BODY25_LOWER_INDICES,
    UPPER_BODY_ONLY,
    zero_out_lower_body_pose2d,
    zero_out_lower_body_pose3d,
)


# OpenPose BODY_25 and MediaPipe Pose33 use different index systems.
# Only upper body, wrists and hip anchors are trusted for this sign-language test.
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

# OpenPose face70 approximation using MediaPipe FaceMesh indices.
# The strongest guarantees are around eyes, nose and mouth; contour points are approximate.
FACE70_FROM_MEDIAPIPE468 = [
    10,
    338,
    297,
    332,
    284,
    251,
    389,
    356,
    454,
    323,
    361,
    288,
    397,
    365,
    379,
    378,
    400,
    70,
    63,
    105,
    66,
    107,
    336,
    296,
    334,
    293,
    300,
    168,
    197,
    5,
    4,
    75,
    97,
    2,
    326,
    305,
    33,
    160,
    158,
    133,
    153,
    144,
    362,
    385,
    387,
    263,
    373,
    380,
    61,
    39,
    37,
    0,
    267,
    269,
    291,
    405,
    314,
    17,
    84,
    181,
    78,
    82,
    13,
    312,
    308,
    317,
    14,
    87,
    468,
    473,
]


class OpenPoseJsonConverter:
    def __init__(self, example_json: dict[str, Any], schema: KeypointSchema) -> None:
        self.example_json = example_json
        self.schema = schema

    def to_openpose_json(
        self,
        landmarks: LandmarkResult,
        frame_shape: tuple[int, int, int],
        mirror_processing: bool = False,
    ) -> dict[str, Any]:
        height, width = frame_shape[:2]
        output = deepcopy(self.example_json)
        people = get_people_object(output)

        pose_points = _build_pose25(landmarks.pose_landmarks)
        face_points = _build_face70(landmarks.face_landmarks)

        pose_keypoints_2d = flatten_landmarks_2d(
            pose_points,
            self.schema.pose_len // 3,
            width,
            height,
            mirror_processing,
        )
        if UPPER_BODY_ONLY:
            pose_keypoints_2d = zero_out_lower_body_pose2d(pose_keypoints_2d)
        people[self.schema.pose_key] = pose_keypoints_2d

        people[self.schema.face_key] = flatten_landmarks_2d(
            face_points,
            self.schema.face_len // 3,
            width,
            height,
            mirror_processing,
        )
        people[self.schema.left_hand_key] = flatten_landmarks_2d(
            landmarks.left_hand_landmarks,
            self.schema.left_hand_len // 3,
            width,
            height,
            mirror_processing,
        )
        people[self.schema.right_hand_key] = flatten_landmarks_2d(
            landmarks.right_hand_landmarks,
            self.schema.right_hand_len // 3,
            width,
            height,
            mirror_processing,
        )

        for key, length in self.schema.all_key_lengths.items():
            if key.endswith("_3d"):
                source = _source_for_3d_key(key, landmarks, pose_points, face_points)
                values_3d = flatten_landmarks_3d(source, length // 4)
                if UPPER_BODY_ONLY and key == self.schema.pose_key.replace("_2d", "_3d"):
                    values_3d = zero_out_lower_body_pose3d(values_3d)
                people[key] = values_3d

        return output


def flatten_landmarks_2d(
    landmarks: list[Any] | None,
    count: int,
    width: int,
    height: int,
    mirror_x: bool = False,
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
        confidence = float(getattr(lm, "visibility", getattr(lm, "presence", 1.0)))
        values.extend([x, y, confidence])
    return values


def flatten_landmarks_3d(landmarks: list[Any] | None, count: int) -> list[float]:
    values: list[float] = []
    for index in range(count):
        lm = landmarks[index] if landmarks and index < len(landmarks) else None
        if lm is None:
            values.extend([0.0, 0.0, 0.0, 0.0])
            continue

        confidence = float(getattr(lm, "visibility", getattr(lm, "presence", 1.0)))
        values.extend([
            float(getattr(lm, "x", 0.0)),
            float(getattr(lm, "y", 0.0)),
            float(getattr(lm, "z", 0.0)),
            confidence,
        ])
    return values


def _build_pose25(pose_landmarks: list[Any] | None) -> list[Any | None] | None:
    if not pose_landmarks:
        return None
    result: list[Any | None] = []
    for body25_index, item in enumerate(POSE25_FROM_MEDIAPIPE33):
        if UPPER_BODY_ONLY and body25_index in BODY25_LOWER_INDICES:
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
    for index in FACE70_FROM_MEDIAPIPE468:
        result.append(face_landmarks[index] if index < len(face_landmarks) else None)
    return result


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


def _source_for_3d_key(
    key: str,
    landmarks: LandmarkResult,
    pose_points: list[Any | None] | None,
    face_points: list[Any | None] | None,
) -> list[Any] | None:
    if "face" in key:
        return face_points
    if "pose" in key:
        return pose_points
    if "left" in key:
        return landmarks.left_hand_landmarks
    if "right" in key:
        return landmarks.right_hand_landmarks
    return None

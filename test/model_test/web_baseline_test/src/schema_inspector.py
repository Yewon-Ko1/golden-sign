from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class KeypointSchema:
    top_level_keys: list[str]
    person_key: str | None
    pose_key: str
    face_key: str
    left_hand_key: str
    right_hand_key: str
    pose_len: int
    face_len: int
    left_hand_len: int
    right_hand_len: int
    values_per_point: int
    all_key_lengths: dict[str, int]

    @property
    def pose_point_count(self) -> int:
        return self.pose_len // self.values_per_point

    @property
    def hand_point_count(self) -> int:
        return self.left_hand_len // self.values_per_point

    @property
    def face_point_count(self) -> int:
        return self.face_len // self.values_per_point


DEFAULT_SCHEMA_WARNING = (
    "기준 JSON 파일을 찾지 못해 OpenPose 예시 JSON 비교는 건너뜁니다.\n"
    "실시간 MediaPipe 변환 및 모델 추론은 계속 진행됩니다."
)


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def get_people_object(data: dict[str, Any]) -> dict[str, Any]:
    people = data.get("people", {})
    if isinstance(people, list):
        return people[0] if people else {}
    if isinstance(people, dict):
        return people
    return {}


def _pick_key(people: dict[str, Any], candidates: list[str], contains: list[str]) -> str:
    for key in candidates:
        if isinstance(people.get(key), list):
            return key

    lowered = [(key, key.lower()) for key in people if isinstance(people.get(key), list)]
    for key, low in lowered:
        if all(token in low for token in contains):
            return key

    raise ValueError(f"Keypoint key not found for tokens={contains}")


def inspect_schema(path: str | Path) -> KeypointSchema:
    data = load_json(path)
    people = get_people_object(data)

    pose_key = _pick_key(people, ["pose_keypoints_2d"], ["pose", "2d"])
    face_key = _pick_key(people, ["face_keypoints_2d"], ["face", "2d"])
    left_key = _pick_key(
        people,
        ["hand_left_keypoints_2d", "left_hand_keypoints_2d"],
        ["left", "hand", "2d"],
    )
    right_key = _pick_key(
        people,
        ["hand_right_keypoints_2d", "right_hand_keypoints_2d"],
        ["right", "hand", "2d"],
    )

    all_key_lengths = {
        key: len(value) for key, value in people.items() if isinstance(value, list)
    }

    return KeypointSchema(
        top_level_keys=list(data.keys()),
        person_key="people" if "people" in data else None,
        pose_key=pose_key,
        face_key=face_key,
        left_hand_key=left_key,
        right_hand_key=right_key,
        pose_len=len(people.get(pose_key, [])),
        face_len=len(people.get(face_key, [])),
        left_hand_len=len(people.get(left_key, [])),
        right_hand_len=len(people.get(right_key, [])),
        values_per_point=3,
        all_key_lengths=all_key_lengths,
    )


def default_schema() -> KeypointSchema:
    all_key_lengths = {
        "pose_keypoints_2d": 75,
        "face_keypoints_2d": 210,
        "hand_left_keypoints_2d": 63,
        "hand_right_keypoints_2d": 63,
        "pose_keypoints_3d": 100,
        "face_keypoints_3d": 280,
        "hand_left_keypoints_3d": 84,
        "hand_right_keypoints_3d": 84,
    }
    return KeypointSchema(
        top_level_keys=["version", "people"],
        person_key="people",
        pose_key="pose_keypoints_2d",
        face_key="face_keypoints_2d",
        left_hand_key="hand_left_keypoints_2d",
        right_hand_key="hand_right_keypoints_2d",
        pose_len=75,
        face_len=210,
        left_hand_len=63,
        right_hand_len=63,
        values_per_point=3,
        all_key_lengths=all_key_lengths,
    )


def default_example_json() -> dict[str, Any]:
    schema = default_schema()
    people = {
        "person_id": -1,
        schema.pose_key: [0.0] * schema.pose_len,
        schema.face_key: [0.0] * schema.face_len,
        schema.left_hand_key: [0.0] * schema.left_hand_len,
        schema.right_hand_key: [0.0] * schema.right_hand_len,
    }
    for key, length in schema.all_key_lengths.items():
        if key.endswith("_3d"):
            people[key] = [0.0] * length
    return {"version": 1.3, "people": people}


def load_schema_or_default(path: str | Path) -> tuple[KeypointSchema, dict[str, Any], bool, str]:
    reference_path = Path(path)
    if not reference_path.exists():
        return default_schema(), default_example_json(), False, DEFAULT_SCHEMA_WARNING

    data = load_json(reference_path)
    return inspect_schema(reference_path), data, True, f"기준 JSON: {reference_path}"


def schema_report(path: str | Path) -> str:
    reference_path = Path(path)
    if not reference_path.exists():
        schema = default_schema()
        prefix = [
            DEFAULT_SCHEMA_WARNING,
            "",
            "fallback schema: OpenPose BODY_25 + face70 + hand21",
        ]
    else:
        schema = inspect_schema(reference_path)
        prefix = [f"reference JSON: {reference_path}"]

    lines = [
        *prefix,
        f"top-level keys: {schema.top_level_keys}",
        f"person key: {schema.person_key}",
        f"pose: {schema.pose_key} length={schema.pose_len}",
        f"face: {schema.face_key} length={schema.face_len}",
        f"left hand: {schema.left_hand_key} length={schema.left_hand_len}",
        f"right hand: {schema.right_hand_key} length={schema.right_hand_len}",
        f"values per 2D point: {schema.values_per_point}",
    ]
    for key, length in schema.all_key_lengths.items():
        if key not in {
            schema.pose_key,
            schema.face_key,
            schema.left_hand_key,
            schema.right_hand_key,
        }:
            lines.append(f"{key}: length={length}")
    return "\n".join(lines)

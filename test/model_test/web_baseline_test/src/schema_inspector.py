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


def schema_report(path: str | Path) -> str:
    schema = inspect_schema(path)
    lines = [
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


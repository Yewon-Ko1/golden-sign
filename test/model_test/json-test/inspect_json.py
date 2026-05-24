from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


KEYPOINT_FIELDS = [
    "pose_keypoints_2d",
    "face_keypoints_2d",
    "hand_left_keypoints_2d",
    "hand_right_keypoints_2d",
    "pose_keypoints_3d",
    "face_keypoints_3d",
    "hand_left_keypoints_3d",
    "hand_right_keypoints_3d",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI Hub/OpenPose JSON 구조를 확인합니다.")
    parser.add_argument("--input", required=True, help="JSON 파일 또는 JSON 폴더")
    return parser.parse_args()


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def pick_sample_json(path: Path) -> Path:
    if path.is_file():
        return path
    if path.is_dir():
        json_files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".json")
        if not json_files:
            raise FileNotFoundError(f"폴더 안에서 .json 파일을 찾지 못했습니다: {path}")
        return json_files[0]
    raise FileNotFoundError(f"입력 경로를 찾을 수 없습니다: {path}")


def first_frame(data: Any) -> dict[str, Any]:
    if isinstance(data, list):
        return data[0] if data and isinstance(data[0], dict) else {}
    if isinstance(data, dict):
        for key in ("frames", "data", "sequence"):
            value = data.get(key)
            if isinstance(value, list) and value and isinstance(value[0], dict):
                return value[0]
        return data
    return {}


def get_people(frame: dict[str, Any]) -> dict[str, Any]:
    people = frame.get("people", {})
    if isinstance(people, list):
        return people[0] if people and isinstance(people[0], dict) else {}
    if isinstance(people, dict):
        return people
    return {}


def point_size(field_name: str) -> int:
    return 4 if field_name.endswith("_3d") else 3


def main() -> int:
    args = parse_args()
    input_path = Path(args.input)

    try:
        sample_path = pick_sample_json(input_path)
        data = read_json(sample_path)
    except Exception as exc:
        print(f"[ERROR] JSON 로드 실패: {exc}")
        return 1

    frame = first_frame(data)
    people = get_people(frame)

    if input_path.is_dir():
        json_count = len(sorted(p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() == ".json"))
    else:
        json_count = 1

    print("[JSON]")
    print(f"input_path: {input_path}")
    print(f"sample_json: {sample_path}")
    print(f"input_type: {'frame_json_dir' if input_path.is_dir() else 'single_json'}")
    print(f"json_file_count: {json_count}")
    print(f"top_level_type: {type(data).__name__}")
    print(f"json top-level keys: {list(data.keys()) if isinstance(data, dict) else None}")
    print()

    print("[PEOPLE]")
    raw_people = frame.get("people") if isinstance(frame, dict) else None
    print(f"people type: {type(raw_people).__name__}")
    print(f"people length: {len(raw_people) if isinstance(raw_people, list) else (1 if isinstance(raw_people, dict) else 0)}")
    print(f"people keys: {list(people.keys()) if people else []}")
    print()

    print("[KEYPOINTS]")
    for field_name in KEYPOINT_FIELDS:
        values = people.get(field_name, [])
        coord_size = point_size(field_name)
        length = len(values) if isinstance(values, list) else 0
        point_count = length // coord_size if length else 0
        confidence_included = length > 0 and length % coord_size == 0
        print(f"{field_name}: raw_length={length}, point_count={point_count}, confidence_included={confidence_included}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


FEATURE_FIELDS = [
    "pose_keypoints_2d",
    "hand_left_keypoints_2d",
    "hand_right_keypoints_2d",
]

UPPER_BODY_ONLY = True
POSE_CONF_THRESHOLD = 0.05
BODY25_LOWER_INDICES = [10, 11, 13, 14, 19, 20, 21, 22, 23, 24]

NOTEBOOK_CLASS_NAMES = ["귀", "머리", "목", "다리", "통증"]
NOTEBOOK_WORD_ID_LABELS = {
    "0689": "통증",
    "1249": "머리",
    "1370": "귀",
    "1376": "목",
    "1599": "다리",
}


class PreprocessError(RuntimeError):
    pass


def read_json(path: str | Path) -> dict[str, Any] | list[Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def _json_files_in_dir(path: Path) -> list[Path]:
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".json")


def _frames_from_json(data: dict[str, Any] | list[Any]) -> list[dict[str, Any]]:
    if isinstance(data, list):
        return [frame for frame in data if isinstance(frame, dict)]

    if not isinstance(data, dict):
        raise PreprocessError("JSON 최상위 구조가 dict/list가 아닙니다.")

    for key in ("frames", "data", "sequence"):
        value = data.get(key)
        if isinstance(value, list) and value and all(isinstance(item, dict) for item in value):
            return value

    if "people" in data:
        return [data]

    raise PreprocessError("프레임 JSON에서 people 또는 frames/data/sequence를 찾지 못했습니다.")


def load_json_or_json_dir(input_path: str) -> list[dict[str, Any]]:
    """단일 JSON 또는 폴더 내 JSON들을 읽어서 frame dict list로 반환한다."""
    path = Path(input_path)

    if not path.exists():
        raise FileNotFoundError(f"입력 경로를 찾을 수 없습니다: {path}")

    if path.is_file():
        if path.suffix.lower() != ".json":
            raise PreprocessError(f"JSON 파일이 아닙니다: {path}")
        return _frames_from_json(read_json(path))

    json_files = _json_files_in_dir(path)
    if not json_files:
        raise PreprocessError(f"폴더 안에서 .json 파일을 찾지 못했습니다: {path}")

    frames: list[dict[str, Any]] = []
    for json_file in json_files:
        file_frames = _frames_from_json(read_json(json_file))
        frames.extend(file_frames)
    return frames


def detect_input_type(input_path: str, recursive: bool = False) -> str:
    path = Path(input_path)
    if recursive:
        return "recursive_dir"
    if path.is_file():
        return "single_json"
    return "frame_json_dir"


def get_people(frame_json: dict[str, Any]) -> dict[str, Any]:
    people = frame_json.get("people", {})
    if isinstance(people, list):
        if not people:
            return {}
        first = people[0]
        return first if isinstance(first, dict) else {}
    if isinstance(people, dict):
        return people
    return {}


def get_one_field(frame_json: dict[str, Any], field_name: str) -> np.ndarray:
    people = get_people(frame_json)
    values = people.get(field_name, [])
    arr = np.array(values, dtype="float32")

    if len(arr) == 0:
        return np.zeros((0, 3), dtype="float32")

    point_count = len(arr) // 3
    arr = arr[: point_count * 3]
    arr = arr.reshape(point_count, 3)
    if UPPER_BODY_ONLY and field_name == "pose_keypoints_2d":
        arr = zero_out_lower_body_pose_points(arr)
    return arr


def zero_out_lower_body_pose_points(points: np.ndarray) -> np.ndarray:
    """BODY_25 pose points에서 하체 좌표를 0으로 비활성화하되 shape는 유지한다."""
    cleaned = points.copy()
    for index in BODY25_LOWER_INDICES:
        if index < len(cleaned):
            cleaned[index, :] = 0.0
    return cleaned


def normalize_points(points: np.ndarray) -> np.ndarray:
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
    scale = max(scale_x, scale_y, 1.0)

    result[:, 0] = result[:, 0] / scale
    result[:, 1] = result[:, 1] / scale

    return result


def extract_feature_from_frame(frame_json: dict[str, Any]) -> np.ndarray:
    """학습 때 사용한 방식과 동일하게 1프레임 feature vector를 만든다."""
    all_points = []
    pose_point_count = 0

    for field_name in FEATURE_FIELDS:
        points = get_one_field(frame_json, field_name)
        if field_name == "pose_keypoints_2d":
            pose_point_count = len(points)
        all_points.append(points)

    if not all_points:
        raise PreprocessError("사용할 keypoint field가 없습니다.")

    all_points_arr = np.concatenate(all_points, axis=0)
    all_points_arr = normalize_points(all_points_arr)
    if UPPER_BODY_ONLY and pose_point_count:
        all_points_arr[:pose_point_count] = zero_out_lower_body_pose_points(
            all_points_arr[:pose_point_count]
        )
    return all_points_arr.reshape(-1).astype("float32")


def frames_to_features(frames: list[dict[str, Any]]) -> np.ndarray:
    if not frames:
        raise PreprocessError("프레임이 0개입니다.")

    features = [extract_feature_from_frame(frame) for frame in frames]
    dims = {feature.shape[0] for feature in features}
    if len(dims) != 1:
        raise PreprocessError(f"프레임별 feature dimension이 다릅니다: {sorted(dims)}")
    return np.array(features, dtype="float32")


def _pad_short_sequence(
    features: np.ndarray,
    sequence_length: int,
    single_frame_policy: str,
) -> np.ndarray:
    frame_count = len(features)
    if frame_count == 0:
        raise PreprocessError("프레임이 0개입니다.")
    if frame_count >= sequence_length:
        return features[:sequence_length]

    missing = sequence_length - frame_count
    if single_frame_policy == "zero_pad":
        padding = np.zeros((missing, features.shape[1]), dtype="float32")
    elif single_frame_policy == "repeat":
        padding = np.repeat(features[-1:], missing, axis=0)
    else:
        raise PreprocessError(f"지원하지 않는 single-frame-policy입니다: {single_frame_policy}")
    return np.concatenate([features, padding], axis=0)


def resize_sequence(sequence: np.ndarray, seq_len: int) -> np.ndarray:
    """노트북의 resize_sequence와 같은 np.linspace 기반 균등 샘플링."""
    frame_count = len(sequence)
    if frame_count == 0:
        raise PreprocessError("프레임이 0개입니다.")

    selected_index = np.linspace(0, frame_count - 1, seq_len).astype("int32")
    return sequence[selected_index]


def make_sequence(
    frames: list[dict[str, Any]],
    sequence_length: int = 30,
    mode: str = "center_sample",
    single_frame_policy: str = "repeat",
) -> np.ndarray:
    """frame feature들을 30프레임 시퀀스로 만든다."""
    features = frames_to_features(frames)
    return make_sequences_from_features(
        features,
        sequence_length=sequence_length,
        mode=mode,
        single_frame_policy=single_frame_policy,
    )[0]


def make_sequences_from_features(
    features: np.ndarray,
    sequence_length: int = 30,
    mode: str = "center_sample",
    single_frame_policy: str = "repeat",
) -> np.ndarray:
    if sequence_length <= 0:
        raise PreprocessError("sequence_length는 1 이상이어야 합니다.")

    frame_count = len(features)
    if frame_count == 0:
        raise PreprocessError("프레임이 0개입니다.")

    if mode == "center_sample":
        if frame_count < sequence_length and single_frame_policy == "zero_pad":
            return np.array(
                [_pad_short_sequence(features, sequence_length, single_frame_policy)],
                dtype="float32",
            )
        return np.array([resize_sequence(features, sequence_length)], dtype="float32")

    if mode == "first":
        return np.array(
            [_pad_short_sequence(features, sequence_length, single_frame_policy)],
            dtype="float32",
        )

    if mode == "sliding":
        if frame_count < sequence_length:
            return np.array(
                [_pad_short_sequence(features, sequence_length, single_frame_policy)],
                dtype="float32",
            )
        windows = [
            features[start : start + sequence_length]
            for start in range(0, frame_count - sequence_length + 1)
        ]
        return np.array(windows, dtype="float32")

    raise PreprocessError(f"지원하지 않는 window mode입니다: {mode}")


def reliability_for_frame_count(frame_count: int, sequence_length: int) -> str:
    if frame_count == 1:
        return "low_single_frame"
    if frame_count < sequence_length:
        return "padded_short_sequence"
    return "normal"


def debug_stats(x: np.ndarray) -> dict[str, Any]:
    total = int(x.size)
    zero_count = int(np.count_nonzero(x == 0))
    return {
        "x_shape": list(x.shape),
        "x_dtype": str(x.dtype),
        "x_min": float(np.min(x)) if total else None,
        "x_max": float(np.max(x)) if total else None,
        "x_mean": float(np.mean(x)) if total else None,
        "x_std": float(np.std(x)) if total else None,
        "zero_ratio": float(zero_count / total) if total else None,
        "nonzero_ratio": float(1.0 - (zero_count / total)) if total else None,
        "has_nan": bool(np.isnan(x).any()),
        "has_inf": bool(np.isinf(x).any()),
        "first_frame_first_20_values": [
            float(v) for v in x[0, 0, :20].tolist()
        ]
        if x.ndim == 3 and x.shape[0] > 0 and x.shape[1] > 0
        else [],
    }


def preprocess_input(
    input_path: str,
    sequence_length: int = 30,
    window_mode: str = "center_sample",
    single_frame_policy: str = "repeat",
    recursive: bool = False,
    **_: Any,
) -> tuple[np.ndarray, dict[str, Any]]:
    """모델 입력 x와 debug_info를 반환한다."""
    frames = load_json_or_json_dir(input_path)
    features = frames_to_features(frames)
    x = make_sequences_from_features(
        features,
        sequence_length=sequence_length,
        mode=window_mode,
        single_frame_policy=single_frame_policy,
    )

    debug_info = {
        "input_path": str(input_path),
        "input_type": detect_input_type(input_path, recursive=recursive),
        "num_json_files": count_json_files(input_path),
        "num_frames_detected": len(frames),
        "sequence_length_used": sequence_length,
        "input_reliability": reliability_for_frame_count(len(frames), sequence_length),
        "window_mode": window_mode,
        "feature_fields": FEATURE_FIELDS,
        "upper_body_only": UPPER_BODY_ONLY,
        "pose_conf_threshold": POSE_CONF_THRESHOLD,
        "body25_lower_indices_zeroed": BODY25_LOWER_INDICES if UPPER_BODY_ONLY else [],
        "feature_dim": int(features.shape[1]),
        "num_sequences": int(x.shape[0]),
    }
    debug_info.update(debug_stats(x))
    return x, debug_info


def count_json_files(input_path: str) -> int:
    path = Path(input_path)
    if path.is_file() and path.suffix.lower() == ".json":
        return 1
    if path.is_dir():
        return len(_json_files_in_dir(path))
    return 0


def iter_clip_dirs(input_path: str, recursive: bool = False) -> list[Path]:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"입력 경로를 찾을 수 없습니다: {path}")
    if path.is_file():
        return [path]
    if not recursive:
        return [path]

    dirs = sorted(
        p for p in path.rglob("*") if p.is_dir() and any(child.suffix.lower() == ".json" for child in p.iterdir())
    )
    if any(child.suffix.lower() == ".json" for child in path.iterdir() if child.is_file()):
        dirs.insert(0, path)
    if not dirs:
        raise PreprocessError(f"재귀 검색에서 JSON 프레임 폴더를 찾지 못했습니다: {path}")
    return dirs


def infer_expected_label_from_path(input_path: str) -> str | None:
    path = Path(input_path)
    candidates = [path.name, path.parent.name]
    for candidate in candidates:
        if candidate in NOTEBOOK_CLASS_NAMES:
            return candidate
        if "WORD" in candidate:
            marker = candidate.split("WORD", 1)[1][:4]
            if marker in NOTEBOOK_WORD_ID_LABELS:
                return NOTEBOOK_WORD_ID_LABELS[marker]
    return None

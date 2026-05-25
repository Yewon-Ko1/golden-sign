from __future__ import annotations

from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any

from .path_resolver import OUTPUTS_DIR


JSON_SESSIONS_DIR = OUTPUTS_DIR / "json_sessions"


def create_session_dir(outputs_root: Path = JSON_SESSIONS_DIR, session_name: str | None = None) -> Path:
    outputs_root.mkdir(parents=True, exist_ok=True)
    base_name = _safe_session_name(session_name) if session_name else _timestamp_session_name()
    session_dir = outputs_root / base_name
    if not session_dir.exists():
        return _make_session_subdirs(session_dir)

    for index in range(1, 1000):
        candidate = outputs_root / f"{base_name}_{index:02d}"
        if not candidate.exists():
            return _make_session_subdirs(candidate)
    raise RuntimeError(f"Cannot create unique session dir under {outputs_root}")


def save_frame_json(session_dir: Path, frame_index: int, openpose_json: dict[str, Any]) -> Path:
    path = session_dir / "captured_json" / f"frame_{frame_index:06d}_keypoints.json"
    _write_json(path, openpose_json)
    return path


def save_sampled_json(
    session_dir: Path,
    sampled_index: int,
    source_frame_index: int,
    openpose_json: dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> Path:
    payload = deepcopy(openpose_json)
    payload["metadata"] = {
        **dict(payload.get("metadata", {})),
        **(metadata or {}),
        "source_frame_index": int(source_frame_index),
        "sampled_index": int(sampled_index),
    }
    path = session_dir / "sampled_30_json" / f"frame_{sampled_index:06d}_keypoints.json"
    _write_json(path, payload)
    return path


def save_session_meta(session_dir: Path, meta: dict[str, Any]) -> Path:
    path = session_dir / "session_meta.json"
    _write_json(path, meta)
    return path


def save_prediction(session_dir: Path, prediction: dict[str, Any]) -> Path:
    path = session_dir / "prediction.json"
    _write_json(path, prediction)
    return path


def save_quality_report(session_dir: Path, quality_report: dict[str, Any]) -> Path:
    path = session_dir / "quality_report.json"
    _write_json(path, quality_report)
    return path


def _make_session_subdirs(session_dir: Path) -> Path:
    (session_dir / "captured_json").mkdir(parents=True, exist_ok=False)
    (session_dir / "sampled_30_json").mkdir(parents=True, exist_ok=False)
    return session_dir


def _timestamp_session_name() -> str:
    return f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def _safe_session_name(session_name: str | None) -> str:
    value = (session_name or "").strip()
    if not value:
        return _timestamp_session_name()
    value = re.sub(r"[^0-9A-Za-z_.-]+", "_", value)
    if not value.startswith("session_"):
        value = f"session_{value}"
    return value


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(_json_safe(data), f, ensure_ascii=False, indent=2)


def _json_safe(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value

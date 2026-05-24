from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np


class SessionLogger:
    def __init__(self, outputs_dir: Path) -> None:
        self.outputs_dir = Path(outputs_dir)
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S_session")
        self.keypoints_dir = self.outputs_dir / "keypoints_json" / self.session_id
        self.windows_dir = self.outputs_dir / "windows" / self.session_id
        self.logs_dir = self.outputs_dir / "logs"
        self.keypoints_dir.mkdir(parents=True, exist_ok=True)
        self.windows_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.logs_dir / f"{self.session_id}.jsonl"

    def save_keypoints(self, frame_idx: int, data: dict[str, Any]) -> Path:
        path = self.keypoints_dir / f"frame_{frame_idx:06d}_keypoints.json"
        with path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        return path

    def save_window(self, window_idx: int, model_input: np.ndarray, meta: dict[str, Any]) -> Path:
        npy_path = self.windows_dir / f"window_{window_idx:06d}.npy"
        meta_path = self.windows_dir / f"window_{window_idx:06d}_meta.json"
        np.save(npy_path, model_input)
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        return npy_path

    def log(self, event: dict[str, Any]) -> None:
        event = {"timestamp": datetime.now().isoformat(timespec="milliseconds"), **event}
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")


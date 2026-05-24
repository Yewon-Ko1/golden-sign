from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parents[1]
MODEL_TEST_DIR = PACKAGE_DIR.parent
EXAMPLE_JSON_PATH = MODEL_TEST_DIR / "NIA_SL_WORD1501_REAL01_D_000000000000_keypoints.json"
DEFAULT_MODEL_PATH = MODEL_TEST_DIR / "models" / "lstm_tuned_sign_model.keras"
DEFAULT_MODEL_CONFIG_PATH = MODEL_TEST_DIR / "models" / "lstm_tuned_config.json"
OUTPUTS_DIR = PACKAGE_DIR / "outputs"
ASSETS_DIR = PACKAGE_DIR / "assets"
DEFAULT_MEDIAPIPE_TASK_PATH = ASSETS_DIR / "holistic_landmarker.task"
MEDIAPIPE_HOLISTIC_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task"
)

NOTEBOOK_FEATURE_FIELDS = [
    "pose_keypoints_2d",
    "hand_left_keypoints_2d",
    "hand_right_keypoints_2d",
]

DEFAULT_CLASS_NAMES = ["귀", "머리", "목", "다리", "통증"]


@dataclass(frozen=True)
class RuntimeSettings:
    example_json_path: Path = EXAMPLE_JSON_PATH
    model_path: Path = DEFAULT_MODEL_PATH
    model_config_path: Path = DEFAULT_MODEL_CONFIG_PATH
    mediapipe_task_path: Path = DEFAULT_MEDIAPIPE_TASK_PATH
    outputs_dir: Path = OUTPUTS_DIR
    window_size: int = 30
    inference_stride: int = 5
    mirror_display: bool = True
    mirror_processing: bool = False
    save_every_frame_json: bool = True
    save_model_windows: bool = True
    start_hand_detect_frames: int = 3
    end_no_hand_frames: int = 10
    min_segment_frames: int = 15
    still_motion_frames: int = 15
    motion_threshold: float = 4.0

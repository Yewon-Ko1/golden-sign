from __future__ import annotations

from pathlib import Path


CURRENT_TEST_ROOT = Path(__file__).resolve().parents[1]
MODEL_TEST_ROOT = CURRENT_TEST_ROOT.parent
REPO_ROOT = MODEL_TEST_ROOT.parent.parent

DEFAULT_MODEL_PATH = MODEL_TEST_ROOT / "models" / "lstm_tuned_sign_model.keras"
OUTPUTS_DIR = CURRENT_TEST_ROOT / "outputs"
WEB_BASELINE_ASSETS_DIR = MODEL_TEST_ROOT / "web_baseline_test" / "assets"
DEFAULT_MEDIAPIPE_TASK_PATH = WEB_BASELINE_ASSETS_DIR / "holistic_landmarker.task"
MEDIAPIPE_HOLISTIC_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task"
)

LABEL_MAP_CANDIDATES = [
    CURRENT_TEST_ROOT / "label_map.json",
    MODEL_TEST_ROOT / "json-test" / "label_map.json",
    MODEL_TEST_ROOT / "json-test" / "label_map.detected.json",
]

MODEL_NOT_FOUND_MESSAGE = (
    "모델 파일을 찾을 수 없습니다. 현재 인식한 model_test_root와 입력 경로를 확인해 주세요."
)


def resolve_user_path(value: str | Path) -> Path:
    raw = Path(value).expanduser()
    if raw.is_absolute():
        return raw

    candidates = [
        Path.cwd() / raw,
        REPO_ROOT / raw,
        MODEL_TEST_ROOT / raw,
        CURRENT_TEST_ROOT / raw,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return (MODEL_TEST_ROOT / raw).resolve()

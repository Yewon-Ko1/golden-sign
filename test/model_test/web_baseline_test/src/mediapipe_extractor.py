from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
import time
from typing import Any
import urllib.request

import cv2
import numpy as np

from .config import MEDIAPIPE_HOLISTIC_TASK_URL


@dataclass
class LandmarkResult:
    pose_landmarks: list[Any] | None
    face_landmarks: list[Any] | None
    left_hand_landmarks: list[Any] | None
    right_hand_landmarks: list[Any] | None

    @property
    def pose_detected(self) -> bool:
        return bool(self.pose_landmarks)

    @property
    def face_detected(self) -> bool:
        return bool(self.face_landmarks)

    @property
    def left_hand_detected(self) -> bool:
        return bool(self.left_hand_landmarks)

    @property
    def right_hand_detected(self) -> bool:
        return bool(self.right_hand_landmarks)


class MediaPipeHolisticExtractor:
    def __init__(
        self,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.6,
        min_tracking_confidence: float = 0.5,
        task_model_path: str | Path | None = None,
    ) -> None:
        self._mode = ""
        self._timestamp_ms = 0
        self._holistic = None
        self._mp = None

        # MediaPipe imports matplotlib in some distributions. Keep its cache in
        # the writable temp area so Streamlit worker startup does not stall.
        os.environ.setdefault(
            "MPLCONFIGDIR",
            str(Path(tempfile.gettempdir()) / "golden_sign_matplotlib_cache"),
        )

        self._init_legacy_holistic(
            model_complexity,
            min_detection_confidence,
            min_tracking_confidence,
        )
        if self._holistic is None:
            raise RuntimeError(
                "This mediapipe install does not provide mp.solutions.holistic. "
                "Use Python 3.10-3.12 and install mediapipe==0.10.21 for this "
                "Streamlit webcam test. The Python 3.14 mediapipe Tasks-only "
                "package is not used here because its macOS graph can abort at "
                "the native C++ level during video processing."
            )

    def extract(self, frame_bgr) -> LandmarkResult:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        if self._mode == "legacy":
            results = self._holistic.process(rgb)
            return LandmarkResult(
                pose_landmarks=_landmark_list(results.pose_landmarks),
                face_landmarks=_landmark_list(results.face_landmarks),
                left_hand_landmarks=_landmark_list(results.left_hand_landmarks),
                right_hand_landmarks=_landmark_list(results.right_hand_landmarks),
            )

        image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb),
        )
        self._timestamp_ms = max(self._timestamp_ms + 1, int(time.time() * 1000))
        results = self._holistic.detect_for_video(image, self._timestamp_ms)
        return LandmarkResult(
            pose_landmarks=_landmark_list(results.pose_landmarks),
            face_landmarks=_landmark_list(results.face_landmarks),
            left_hand_landmarks=_landmark_list(results.left_hand_landmarks),
            right_hand_landmarks=_landmark_list(results.right_hand_landmarks),
        )

    def close(self) -> None:
        if self._holistic is not None:
            self._holistic.close()

    def _init_legacy_holistic(
        self,
        model_complexity: int,
        min_detection_confidence: float,
        min_tracking_confidence: float,
    ) -> None:
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError(
                "mediapipe is not installed. Install requirements.txt first."
            ) from exc

        holistic_module = getattr(getattr(mp, "solutions", None), "holistic", None)
        if holistic_module is None:
            try:
                from mediapipe.python.solutions import holistic as holistic_module
            except Exception:
                holistic_module = None

        if holistic_module is None:
            return

        self._holistic = holistic_module.Holistic(
            static_image_mode=False,
            model_complexity=model_complexity,
            smooth_landmarks=True,
            enable_segmentation=False,
            refine_face_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._mode = "legacy"

    def _init_tasks_holistic(
        self,
        min_detection_confidence: float,
        min_tracking_confidence: float,
        task_model_path: str | Path | None,
    ) -> None:
        try:
            import mediapipe as mp
            from mediapipe.tasks.python.core.base_options import BaseOptions
            from mediapipe.tasks.python.vision import holistic_landmarker
            from mediapipe.tasks.python.vision.core import vision_task_running_mode
        except Exception as exc:
            raise RuntimeError(
                "This mediapipe install does not expose legacy solutions or the "
                "HolisticLandmarker Tasks API. Use Python 3.10-3.12 with the "
                "legacy mediapipe package, or install a mediapipe build that "
                "includes tasks.python.vision.holistic_landmarker."
            ) from exc

        model_path = Path(task_model_path) if task_model_path else _default_task_path()
        _ensure_task_model(model_path)

        options = holistic_landmarker.HolisticLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=str(model_path),
                delegate=BaseOptions.Delegate.CPU,
            ),
            running_mode=vision_task_running_mode.VisionTaskRunningMode.VIDEO,
            min_face_detection_confidence=min_detection_confidence,
            min_face_landmarks_confidence=min_tracking_confidence,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_landmarks_confidence=min_tracking_confidence,
            min_hand_landmarks_confidence=min_tracking_confidence,
        )
        self._mp = mp
        self._holistic = holistic_landmarker.HolisticLandmarker.create_from_options(options)
        self._mode = "tasks"


def _landmark_list(container) -> list[Any] | None:
    if container is None:
        return None
    if isinstance(container, list):
        return container or None
    return list(container.landmark)


def _default_task_path() -> Path:
    return Path(__file__).resolve().parents[1] / "assets" / "holistic_landmarker.task"


def _ensure_task_model(path: Path) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        urllib.request.urlretrieve(MEDIAPIPE_HOLISTIC_TASK_URL, path)
    except Exception as exc:
        raise RuntimeError(
            "MediaPipe Tasks API needs holistic_landmarker.task, but it could "
            f"not be downloaded to {path}. Download it manually from "
            f"{MEDIAPIPE_HOLISTIC_TASK_URL} or use a legacy mediapipe install."
        ) from exc

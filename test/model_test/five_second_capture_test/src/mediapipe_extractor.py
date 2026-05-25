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

from .path_resolver import DEFAULT_MEDIAPIPE_TASK_PATH, MEDIAPIPE_HOLISTIC_TASK_URL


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

    @property
    def valid_for_inference(self) -> bool:
        return self.pose_detected or self.left_hand_detected or self.right_hand_detected


class MediaPipeHolisticExtractor:
    def __init__(
        self,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        task_model_path: str | Path | None = None,
    ) -> None:
        self._mode = ""
        self._timestamp_ms = 0
        self._holistic = None
        self._mp = None
        self._face_mesh = None
        self._hands = None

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
            self._init_tasks_holistic(
                min_detection_confidence,
                min_tracking_confidence,
                task_model_path,
            )

    def extract(self, frame_bgr) -> LandmarkResult:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        if self._mode == "legacy":
            results = self._holistic.process(rgb)
            face_landmarks = _landmark_list(results.face_landmarks)
            left_hand_landmarks = _landmark_list(results.left_hand_landmarks)
            right_hand_landmarks = _landmark_list(results.right_hand_landmarks)

            if self._face_mesh is not None and not face_landmarks:
                face_results = self._face_mesh.process(rgb)
                face_landmarks = _first_landmark_list(face_results.multi_face_landmarks)

            if self._hands is not None and not (left_hand_landmarks and right_hand_landmarks):
                hand_results = self._hands.process(rgb)
                fallback_left, fallback_right = _split_hands_by_label(hand_results)
                left_hand_landmarks = left_hand_landmarks or fallback_left
                right_hand_landmarks = right_hand_landmarks or fallback_right

            return LandmarkResult(
                pose_landmarks=_landmark_list(results.pose_landmarks),
                face_landmarks=face_landmarks,
                left_hand_landmarks=left_hand_landmarks,
                right_hand_landmarks=right_hand_landmarks,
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
        if self._face_mesh is not None:
            self._face_mesh.close()
        if self._hands is not None:
            self._hands.close()

    def _init_legacy_holistic(
        self,
        model_complexity: int,
        min_detection_confidence: float,
        min_tracking_confidence: float,
    ) -> None:
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError("mediapipe is not installed. Install requirements.txt first.") from exc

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

        face_mesh_module = getattr(getattr(mp, "solutions", None), "face_mesh", None)
        hands_module = getattr(getattr(mp, "solutions", None), "hands", None)
        if face_mesh_module is not None:
            self._face_mesh = face_mesh_module.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        if hands_module is not None:
            self._hands = hands_module.Hands(
                static_image_mode=False,
                max_num_hands=2,
                model_complexity=model_complexity,
                min_detection_confidence=min(0.4, min_detection_confidence),
                min_tracking_confidence=min(0.4, min_tracking_confidence),
            )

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
                "HolisticLandmarker Tasks API. Use Python 3.10-3.12 with mediapipe."
            ) from exc

        model_path = Path(task_model_path) if task_model_path else DEFAULT_MEDIAPIPE_TASK_PATH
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


def _first_landmark_list(containers) -> list[Any] | None:
    if not containers:
        return None
    return _landmark_list(containers[0])


def _split_hands_by_label(results) -> tuple[list[Any] | None, list[Any] | None]:
    if not getattr(results, "multi_hand_landmarks", None):
        return None, None

    left_hand = None
    right_hand = None
    handedness = getattr(results, "multi_handedness", None) or []
    for index, landmarks in enumerate(results.multi_hand_landmarks):
        label = ""
        if index < len(handedness) and handedness[index].classification:
            label = handedness[index].classification[0].label
        points = _landmark_list(landmarks)
        if label == "Left":
            left_hand = points
        elif label == "Right":
            right_hand = points
        elif points:
            center_x = sum(float(point.x) for point in points) / len(points)
            if center_x < 0.5 and right_hand is None:
                right_hand = points
            elif left_hand is None:
                left_hand = points
    return left_hand, right_hand


def _ensure_task_model(path: Path) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        urllib.request.urlretrieve(MEDIAPIPE_HOLISTIC_TASK_URL, path)
    except Exception as exc:
        raise RuntimeError(
            "MediaPipe Tasks API needs holistic_landmarker.task, but it could not "
            f"be downloaded to {path}. Use the existing test/model_test/.venv312 "
            "environment or download the asset manually."
        ) from exc

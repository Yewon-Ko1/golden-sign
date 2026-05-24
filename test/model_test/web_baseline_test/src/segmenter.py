from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mediapipe_extractor import LandmarkResult


IDLE = "IDLE"
SIGNING = "SIGNING"
INFERING = "INFERING"
ENDED = "ENDED"


@dataclass
class SegmentState:
    state: str = IDLE
    start_detect_count: int = 0
    no_hand_count: int = 0
    still_count: int = 0
    segment_len: int = 0
    just_ended: bool = False
    motion_energy: float = 0.0


class HandSegmenter:
    def __init__(
        self,
        start_hand_detect_frames: int = 3,
        end_no_hand_frames: int = 10,
        min_segment_frames: int = 15,
        still_motion_frames: int = 15,
        motion_threshold: float = 4.0,
    ) -> None:
        self.start_hand_detect_frames = start_hand_detect_frames
        self.end_no_hand_frames = end_no_hand_frames
        self.min_segment_frames = min_segment_frames
        self.still_motion_frames = still_motion_frames
        self.motion_threshold = motion_threshold
        self.state = SegmentState()
        self._prev_hand_xy: np.ndarray | None = None

    def update(self, landmarks: LandmarkResult, frame_shape: tuple[int, int, int]) -> SegmentState:
        hand_detected = landmarks.left_hand_detected or landmarks.right_hand_detected
        motion_energy = self._motion_energy(landmarks, frame_shape)
        self.state.just_ended = False
        self.state.motion_energy = motion_energy

        if hand_detected:
            self.state.start_detect_count += 1
            self.state.no_hand_count = 0
        else:
            self.state.start_detect_count = 0
            self.state.no_hand_count += 1

        if self.state.state in {IDLE, ENDED}:
            self.state.segment_len = 0
            self.state.still_count = 0
            if self.state.start_detect_count >= self.start_hand_detect_frames:
                self.state.state = SIGNING

        elif self.state.state == SIGNING:
            self.state.segment_len += 1
            if hand_detected and motion_energy < self.motion_threshold:
                self.state.still_count += 1
            else:
                self.state.still_count = 0

            missing_end = self.state.no_hand_count >= self.end_no_hand_frames
            still_end = self.state.still_count >= self.still_motion_frames
            long_enough = self.state.segment_len >= self.min_segment_frames
            if long_enough and (missing_end or still_end):
                self.state.state = ENDED
                self.state.just_ended = True

        return SegmentState(**self.state.__dict__)

    def mark_infering(self) -> None:
        self.state.state = INFERING

    def reset_after_end(self) -> None:
        self.state.state = IDLE
        self.state.start_detect_count = 0
        self.state.no_hand_count = 0
        self.state.still_count = 0
        self.state.segment_len = 0
        self.state.just_ended = False
        self._prev_hand_xy = None

    def _motion_energy(self, landmarks: LandmarkResult, frame_shape: tuple[int, int, int]) -> float:
        xy = _hand_xy(landmarks, frame_shape)
        if xy.size == 0:
            self._prev_hand_xy = None
            return 0.0
        if self._prev_hand_xy is None or self._prev_hand_xy.shape != xy.shape:
            self._prev_hand_xy = xy
            return 0.0

        motion = float(np.mean(np.linalg.norm(xy - self._prev_hand_xy, axis=1)))
        self._prev_hand_xy = xy
        return motion


def _hand_xy(landmarks: LandmarkResult, frame_shape: tuple[int, int, int]) -> np.ndarray:
    height, width = frame_shape[:2]
    points = []
    for hand in (landmarks.left_hand_landmarks, landmarks.right_hand_landmarks):
        if not hand:
            continue
        for lm in hand:
            points.append([float(lm.x) * width, float(lm.y) * height])
    if not points:
        return np.zeros((0, 2), dtype="float32")
    return np.array(points, dtype="float32")


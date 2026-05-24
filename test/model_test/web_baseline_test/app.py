from __future__ import annotations

from pathlib import Path
import sys
import threading
import time
from typing import Any

import av
import cv2
import numpy as np

PACKAGE_PARENT = Path(__file__).resolve().parents[1]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

from web_baseline_test.src.config import RuntimeSettings, resolve_user_path
from web_baseline_test.src.feature_builder import FeatureBuilder
from web_baseline_test.src.inference_adapter import InferenceAdapter
from web_baseline_test.src.logger import SessionLogger
from web_baseline_test.src.mediapipe_extractor import MediaPipeHolisticExtractor
from web_baseline_test.src.openpose_json_converter import OpenPoseJsonConverter
from web_baseline_test.src.schema_inspector import load_schema_or_default, schema_report
from web_baseline_test.src.segmenter import HandSegmenter
from web_baseline_test.src.sequence_buffer import SequenceBuffer
from web_baseline_test.src.skeleton_drawer import draw_converted_json, draw_status
from web_baseline_test.src.upper_body_pose import (
    BODY25_LOWER_INDICES,
    UPPER_BODY_ONLY,
    lower_body_indices_text,
)


DISPLAY_CONFIDENCE_THRESHOLD = 0.7


class BaselineVideoProcessor(VideoProcessorBase):
    def __init__(self, settings: RuntimeSettings, truth_label: str | None) -> None:
        self.settings = settings
        self.truth_label = truth_label
        (
            self.schema,
            self.example_json,
            self.reference_schema_available,
            self.reference_schema_message,
        ) = load_schema_or_default(settings.example_json_path)
        self.extractor = MediaPipeHolisticExtractor()
        self.converter = OpenPoseJsonConverter(self.example_json, self.schema)
        self.inference = InferenceAdapter(settings.model_path, settings.model_config_path)
        self.feature_builder = FeatureBuilder(self.inference.feature_fields)
        self.buffer = SequenceBuffer(settings.window_size)
        self.segmenter = HandSegmenter(
            start_hand_detect_frames=settings.start_hand_detect_frames,
            end_no_hand_frames=settings.end_no_hand_frames,
            min_segment_frames=settings.min_segment_frames,
            still_motion_frames=settings.still_motion_frames,
            motion_threshold=settings.motion_threshold,
        )
        self.logger = SessionLogger(settings.outputs_dir)
        self.lock = threading.Lock()
        self.frame_idx = 0
        self.window_idx = 0
        self.segment_features: list[np.ndarray] = []
        self.last_frame_time = time.perf_counter()
        self.correct_count = 0
        self.test_count = 0
        self.last_stats: dict[str, Any] = {
            "prediction": "추론 중",
            "confidence": 0.0,
            "raw_prediction": "",
            "top3": [],
            "segment_state": "IDLE",
            "buffer": f"0/{settings.window_size}",
            "fps": 0.0,
            "inference_ms": 0.0,
            "json_path": "",
            "session": self.logger.session_id,
            "model_status": "loaded" if self.inference.available else self.inference.load_error,
            "upper_body_only": UPPER_BODY_ONLY,
            "lower_body_zeroed_indices": lower_body_indices_text(),
            "model_input_shape": "",
            "reference_schema": self.reference_schema_message,
        }

        self.logger.log(
            {
                "type": "config",
                "upper_body_only": UPPER_BODY_ONLY,
                "lower_body_zeroed_indices": BODY25_LOWER_INDICES,
                "frame_buffer": settings.window_size,
            }
        )

    def recv(self, frame):
        frame_bgr = frame.to_ndarray(format="bgr24")
        self.frame_idx += 1
        now = time.perf_counter()
        fps = 1.0 / max(now - self.last_frame_time, 1e-6)
        self.last_frame_time = now

        try:
            landmarks = self.extractor.extract(frame_bgr)
            converted = self.converter.to_openpose_json(
                landmarks,
                frame_bgr.shape,
                mirror_processing=self.settings.mirror_processing,
            )
            feature_result = self.feature_builder.build(converted)
            self.buffer.append(feature_result.feature)

            segment_state = self.segmenter.update(landmarks, frame_bgr.shape)
            if segment_state.state == "SIGNING":
                self.segment_features.append(feature_result.feature)
            elif segment_state.state == "IDLE":
                self.segment_features = []

            json_path = ""
            if self.settings.save_every_frame_json:
                json_path = str(self.logger.save_keypoints(self.frame_idx, converted))

            prediction_payload = self._maybe_predict(segment_state)

            self.logger.log(
                {
                    "type": "frame",
                    "frame_idx": self.frame_idx,
                    "left_hand_detected": landmarks.left_hand_detected,
                    "right_hand_detected": landmarks.right_hand_detected,
                    "face_detected": landmarks.face_detected,
                    "pose_detected": landmarks.pose_detected,
                    "buffer_len": len(self.buffer),
                    "segment_state": segment_state.state,
                    "hands_missing_count": segment_state.no_hand_count,
                    "motion_energy": segment_state.motion_energy,
                    "json_path": json_path,
                }
            )

            annotated = draw_converted_json(frame_bgr.copy(), converted, self.schema)
            if self.settings.mirror_display:
                annotated = cv2.flip(annotated, 1)

            stats = {
                "prediction": prediction_payload.get("label", self.last_stats["prediction"]),
                "confidence": prediction_payload.get("confidence", self.last_stats["confidence"]),
                "top3": prediction_payload.get("top3", self.last_stats["top3"]),
                "segment_state": segment_state.state,
                "left_hand": landmarks.left_hand_detected,
                "right_hand": landmarks.right_hand_detected,
                "buffer": f"{len(self.buffer)}/{self.settings.window_size}",
                "fps": fps,
                "inference_ms": prediction_payload.get(
                    "inference_ms", self.last_stats["inference_ms"]
                ),
                "json_path": json_path,
                "session": self.logger.session_id,
                "model_status": "loaded" if self.inference.available else self.inference.load_error,
                "hands_missing_count": segment_state.no_hand_count,
                "segment_len": segment_state.segment_len,
                "motion_energy": segment_state.motion_energy,
                "test_accuracy": self._accuracy_text(),
                "upper_body_only": UPPER_BODY_ONLY,
                "lower_body_zeroed_indices": lower_body_indices_text(),
                "model_input_shape": prediction_payload.get(
                    "input_shape", self.last_stats.get("model_input_shape", "")
                ),
                "raw_prediction": prediction_payload.get(
                    "raw_label", self.last_stats.get("raw_prediction", "")
                ),
                "reference_schema": self.reference_schema_message,
            }
            with self.lock:
                self.last_stats = stats

            lines = [
                f"[WEB_BASELINE] upper_body_only={str(UPPER_BODY_ONLY).lower()}",
                f"{stats['segment_state']}  L:{int(stats['left_hand'])} R:{int(stats['right_hand'])}",
                f"Buffer {stats['buffer']}  FPS {fps:.1f}",
                f"{stats['prediction']} {float(stats['confidence']):.2f}",
            ]
            annotated = draw_status(annotated, lines)
            return av.VideoFrame.from_ndarray(annotated, format="bgr24")
        except Exception as exc:
            error_frame = frame_bgr.copy()
            draw_status(error_frame, [f"ERROR: {exc}"])
            with self.lock:
                self.last_stats = {**self.last_stats, "error": str(exc)}
            self.logger.log({"type": "error", "frame_idx": self.frame_idx, "message": str(exc)})
            return av.VideoFrame.from_ndarray(error_frame, format="bgr24")

    def _maybe_predict(self, segment_state) -> dict[str, Any]:
        should_predict = (
            self.buffer.ready
            and self.inference.available
            and self.frame_idx % self.settings.inference_stride == 0
        )
        model_input = None

        if segment_state.just_ended and self.inference.available and self.segment_features:
            model_input = self.buffer.resized_segment(self.segment_features)
            self.segment_features = []
            self.segmenter.reset_after_end()
        elif should_predict:
            model_input = self.buffer.as_model_input()

        if model_input is None:
            return {}

        self.window_idx += 1
        prediction = self.inference.predict(model_input)
        display_label = _display_label(prediction.label, prediction.confidence)
        payload = {
            "label": display_label,
            "raw_label": prediction.label,
            "confidence": prediction.confidence,
            "top3": prediction.top3,
            "inference_ms": prediction.inference_ms,
            "input_shape": list(prediction.input_shape),
        }
        if self.truth_label:
            self.test_count += 1
            if display_label == self.truth_label:
                self.correct_count += 1

        if self.settings.save_model_windows:
            self.logger.save_window(self.window_idx, model_input, payload)

        self.logger.log({"type": "prediction", "window_idx": self.window_idx, **payload})
        return payload

    def _accuracy_text(self) -> str:
        if not self.truth_label or self.test_count == 0:
            return "정답 라벨 미선택"
        return f"{self.correct_count}/{self.test_count} ({self.correct_count / self.test_count:.2%})"


def main() -> None:
    st.set_page_config(page_title="Golden Sign Baseline Test", layout="wide")
    st.title("Golden Sign 베이스라인 웹캠 테스트")

    settings = _sidebar_settings()
    schema_text = schema_report(settings.example_json_path)
    reference_schema_available = settings.example_json_path.exists()
    class_names = _load_class_names(settings)
    truth_label = st.sidebar.selectbox("정답 라벨", [""] + class_names, index=0) or None

    col_camera, col_result = st.columns([1.45, 1.0])
    with col_camera:
        st.subheader("카메라")
        ctx = webrtc_streamer(
            key="golden-sign-baseline",
            mode=WebRtcMode.SENDRECV,
            media_stream_constraints={"video": True, "audio": False},
            video_processor_factory=lambda: BaselineVideoProcessor(settings, truth_label),
            async_processing=True,
        )

    with col_result:
        st.subheader("결과")
        stats_box = st.empty()
        schema_box = st.expander("JSON schema 분석", expanded=False)
        schema_box.code(schema_text)
        if not reference_schema_available:
            st.warning(
                "기준 JSON 파일을 찾지 못해 OpenPose 예시 JSON 비교는 건너뜁니다. "
                "실시간 MediaPipe 변환 및 모델 추론은 계속 진행됩니다."
            )
        st.caption(
            "모델 파일이 없으면 추론은 건너뛰고, 카메라/스켈레톤/JSON 저장 흐름만 확인합니다."
        )

    while ctx.state.playing:
        processor = ctx.video_processor
        if processor:
            with processor.lock:
                stats = dict(processor.last_stats)
            stats_box.markdown(_format_stats(stats))
        time.sleep(0.5)


def _sidebar_settings() -> RuntimeSettings:
    st.sidebar.header("설정")
    window_size = st.sidebar.number_input("window size", 10, 120, 30, 1)
    stride = st.sidebar.number_input("inference stride", 1, 30, 5, 1)
    mirror_display = st.sidebar.checkbox("mirror display", value=True)
    mirror_processing = st.sidebar.checkbox("mirror processing", value=False)
    save_json = st.sidebar.checkbox("Save every frame JSON", value=True)
    save_windows = st.sidebar.checkbox("Save model windows", value=True)

    defaults = RuntimeSettings()
    model_path = resolve_user_path(st.sidebar.text_input("model path", str(defaults.model_path)))
    config_path = resolve_user_path(
        st.sidebar.text_input("model config path", str(defaults.model_config_path))
    )
    example_json_path = resolve_user_path(
        st.sidebar.text_input("reference JSON path", str(defaults.example_json_path))
    )
    return RuntimeSettings(
        example_json_path=example_json_path,
        model_path=model_path,
        model_config_path=config_path,
        window_size=int(window_size),
        inference_stride=int(stride),
        mirror_display=mirror_display,
        mirror_processing=mirror_processing,
        save_every_frame_json=save_json,
        save_model_windows=save_windows,
    )


def _load_class_names(settings: RuntimeSettings) -> list[str]:
    adapter = InferenceAdapter(settings.model_path, settings.model_config_path)
    return adapter.class_names


def _display_label(raw_label: str, confidence: float) -> str:
    if float(confidence) <= DISPLAY_CONFIDENCE_THRESHOLD:
        return "추론 중"
    return raw_label


def _format_stats(stats: dict[str, Any]) -> str:
    top3 = stats.get("top3") or []
    top3_text = " / ".join(f"{label} {score:.2f}" for label, score in top3) or "-"
    return f"""
**인식 결과:** {stats.get("prediction", "-")}

**모델 신뢰도:** {float(stats.get("confidence", 0.0)):.3f}

**raw prediction:** {stats.get("raw_prediction", "-")}

**Top-3:** {top3_text}

**왼손/오른손:** {stats.get("left_hand", False)} / {stats.get("right_hand", False)}

**segment state:** {stats.get("segment_state", "-")}

**buffer:** {stats.get("buffer", "-")}

**upper body only:** {stats.get("upper_body_only", "-")}

**lower body zeroed indices:** `{stats.get("lower_body_zeroed_indices", "")}`

**model input shape:** `{stats.get("model_input_shape", "")}`

**FPS:** {float(stats.get("fps", 0.0)):.1f}

**inference ms:** {float(stats.get("inference_ms", 0.0)):.1f}

**hands missing count:** {stats.get("hands_missing_count", 0)}

**segment len:** {stats.get("segment_len", 0)}

**motion energy:** {float(stats.get("motion_energy", 0.0)):.2f}

**누적 테스트 정확도:** {stats.get("test_accuracy", "-")}

**최근 JSON:** `{stats.get("json_path", "")}`

**session:** `{stats.get("session", "")}`

**model:** `{stats.get("model_status", "")}`
"""


if __name__ == "__main__":
    main()

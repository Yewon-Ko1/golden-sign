from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import threading
import time
from typing import Any

import av
import cv2
import numpy as np
import pandas as pd

PACKAGE_PARENT = Path(__file__).resolve().parents[1]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

from five_second_capture_test.src.feature_builder import FeatureBuilder
from five_second_capture_test.src.inference import InferenceRunner
from five_second_capture_test.src.logger import save_debug_summary
from five_second_capture_test.src.mediapipe_extractor import MediaPipeHolisticExtractor
from five_second_capture_test.src.openpose_converter import OpenPoseJsonConverter
from five_second_capture_test.src.path_resolver import (
    DEFAULT_MODEL_PATH,
    MODEL_NOT_FOUND_MESSAGE,
    MODEL_TEST_ROOT,
    OUTPUTS_DIR,
    resolve_user_path,
)
from five_second_capture_test.src.sequence_sampler import sample_sequence
from five_second_capture_test.src.upper_body_pose import lower_body_indices_text


@dataclass(frozen=True)
class CaptureSettings:
    capture_seconds: float
    sequence_length: int
    confidence_threshold: float
    model_path: Path
    mirror_display: bool
    mirror_processing: bool
    save_debug_output: bool


class FiveSecondCaptureProcessor(VideoProcessorBase):
    def __init__(self) -> None:
        self.extractor = MediaPipeHolisticExtractor()
        self.converter = OpenPoseJsonConverter()
        self.feature_builder = FeatureBuilder()
        self.lock = threading.Lock()
        self.frame_idx = 0
        self.capture_active = False
        self.capture_started_at = 0.0
        self.settings: CaptureSettings | None = None
        self.captured_frames: list[dict[str, Any]] = []
        self.valid_features: list[np.ndarray] = []
        self.preprocess_stats: list[dict[str, Any]] = []
        self.final_result: dict[str, Any] | None = None
        self.last_stats: dict[str, Any] = self._idle_stats()

    def start_capture(self, settings: CaptureSettings) -> None:
        with self.lock:
            self.settings = settings
            self.capture_active = True
            self.capture_started_at = time.perf_counter()
            self.captured_frames = []
            self.valid_features = []
            self.preprocess_stats = []
            self.final_result = None
            self.last_stats = {
                **self._idle_stats(),
                "status": "촬영 중",
                "capture_seconds": settings.capture_seconds,
                "sequence_length": settings.sequence_length,
                "model_path": str(settings.model_path),
            }

    def recv(self, frame):
        frame_bgr = frame.to_ndarray(format="bgr24")
        self.frame_idx += 1
        settings = self.settings
        annotated = frame_bgr.copy()

        if settings and self.capture_active:
            elapsed = time.perf_counter() - self.capture_started_at
            if elapsed <= settings.capture_seconds:
                self._capture_frame(frame_bgr, elapsed, settings)
                annotated = self._draw_overlay(frame_bgr.copy())
            else:
                self._finish_capture(settings)
                annotated = self._draw_overlay(frame_bgr.copy())
        else:
            annotated = self._draw_overlay(frame_bgr.copy())

        if settings and settings.mirror_display:
            annotated = cv2.flip(annotated, 1)
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return dict(self.last_stats)

    def _capture_frame(
        self,
        frame_bgr: np.ndarray,
        elapsed: float,
        settings: CaptureSettings,
    ) -> None:
        started_at = self.capture_started_at
        landmarks = self.extractor.extract(frame_bgr)
        converted = self.converter.to_openpose_json(
            landmarks,
            frame_bgr.shape,
            mirror_processing=settings.mirror_processing,
        )
        feature_result = self.feature_builder.build(converted)
        valid = landmarks.valid_for_inference and feature_result.feature.shape == (201,)
        timestamp = time.perf_counter() - started_at

        self.captured_frames.append(
            {
                "timestamp": timestamp,
                "frame_index": self.frame_idx,
                "image_width": int(frame_bgr.shape[1]),
                "image_height": int(frame_bgr.shape[0]),
                "openpose_like_json": converted,
                "feature_201": feature_result.feature,
                "valid": valid,
            }
        )
        if valid:
            self.valid_features.append(feature_result.feature)
            self.preprocess_stats.append(feature_result.preprocess_stats)

        captured = len(self.captured_frames)
        fps = captured / max(elapsed, 1e-6)
        with self.lock:
            self.last_stats = {
                **self.last_stats,
                "status": f"촬영 중: {elapsed:.1f} / {settings.capture_seconds:.1f} sec",
                "elapsed_time": elapsed,
                "captured_frame_count": captured,
                "valid_frame_count": len(self.valid_features),
                "fps": fps,
                "left_hand": landmarks.left_hand_detected,
                "right_hand": landmarks.right_hand_detected,
                "pose": landmarks.pose_detected,
            }

    def _finish_capture(self, settings: CaptureSettings) -> None:
        with self.lock:
            self.capture_active = False
            self.last_stats = {**self.last_stats, "status": "처리 중"}

        captured_count = len(self.captured_frames)
        valid_count = len(self.valid_features)
        elapsed = max(time.perf_counter() - self.capture_started_at, settings.capture_seconds)
        fps = captured_count / max(elapsed, 1e-6)
        summary_base = {
            "capture_seconds": settings.capture_seconds,
            "sequence_length": settings.sequence_length,
            "model_path": str(settings.model_path),
            "captured_frame_count": captured_count,
            "valid_frame_count": valid_count,
            "fps": fps,
            "preprocess_stats": _merge_preprocess_stats(self.preprocess_stats),
        }

        if valid_count == 0:
            result = {
                **summary_base,
                "status": "추론 완료",
                "error": "valid keypoint frame이 없어 추론하지 않았습니다.",
                "final_display": "추론 중",
                "raw_top1": "",
                "top1_confidence": 0.0,
                "top2_label": "",
                "top2_confidence": 0.0,
                "margin": 0.0,
                "top_k": [],
                "input_shape": [],
            }
            self._store_result(result, settings)
            return

        try:
            sample = sample_sequence(self.valid_features, settings.sequence_length)
            runner = InferenceRunner(settings.model_path)
            if not runner.available:
                result = {
                    **summary_base,
                    "status": "추론 완료",
                    "error": runner.load_error or MODEL_NOT_FOUND_MESSAGE,
                    "model_status": runner.status_text,
                    "label_map_source": runner.label_map_source,
                    "final_display": "추론 중",
                    "raw_top1": "",
                    "top1_confidence": 0.0,
                    "top2_label": "",
                    "top2_confidence": 0.0,
                    "margin": 0.0,
                    "top_k": [],
                    "input_shape": list(sample.model_input.shape),
                    "sample_indices": sample.indices,
                    "padded_count": sample.padded_count,
                }
                self._store_result(result, settings)
                return

            warning = ""
            expected_len = runner.expected_sequence_length
            if expected_len and expected_len != settings.sequence_length:
                warning = (
                    f"모델 input sequence length는 {expected_len}입니다. "
                    f"현재 설정값 {settings.sequence_length} 대신 30 사용을 권장합니다."
                )
                result = {
                    **summary_base,
                    "status": "추론 완료",
                    "error": "sequence length가 모델 입력 shape와 맞지 않아 추론하지 않았습니다.",
                    "final_display": "추론 중",
                    "raw_top1": "",
                    "top1_confidence": 0.0,
                    "top2_label": "",
                    "top2_confidence": 0.0,
                    "margin": 0.0,
                    "top_k": [],
                    "input_shape": list(sample.model_input.shape),
                    "sample_indices": sample.indices,
                    "padded_count": sample.padded_count,
                    "model_status": runner.status_text,
                    "model_input_shape": list(runner.model_input_shape or []),
                    "label_map_source": runner.label_map_source,
                    "warning": warning,
                }
                self._store_result(result, settings)
                return

            prediction = runner.predict(sample.model_input, top_k=5)
            final_display = (
                prediction.raw_top1
                if prediction.top1_confidence > settings.confidence_threshold
                else "추론 중"
            )
            result = {
                **summary_base,
                "status": "추론 완료",
                "final_display": final_display,
                "raw_top1": prediction.raw_top1,
                "top1_confidence": prediction.top1_confidence,
                "top2_label": prediction.top2_label,
                "top2_confidence": prediction.top2_confidence,
                "margin": prediction.margin,
                "top_k": prediction.top_k,
                "input_shape": list(prediction.input_shape),
                "inference_ms": prediction.inference_ms,
                "sample_indices": sample.indices,
                "padded_count": sample.padded_count,
                "model_status": runner.status_text,
                "model_input_shape": list(runner.model_input_shape or []),
                "label_map_source": runner.label_map_source,
                "warning": warning,
            }
            self._store_result(result, settings)
        except Exception as exc:
            result = {
                **summary_base,
                "status": "추론 완료",
                "error": str(exc),
                "final_display": "추론 중",
                "raw_top1": "",
                "top1_confidence": 0.0,
                "top2_label": "",
                "top2_confidence": 0.0,
                "margin": 0.0,
                "top_k": [],
                "input_shape": [],
            }
            self._store_result(result, settings)

    def _store_result(self, result: dict[str, Any], settings: CaptureSettings) -> None:
        if settings.save_debug_output:
            path = save_debug_summary(result, OUTPUTS_DIR)
            result = {**result, "debug_path": str(path)}

        self.final_result = result
        with self.lock:
            self.last_stats = {**self.last_stats, **result}

    def _draw_overlay(self, frame_bgr: np.ndarray) -> np.ndarray:
        with self.lock:
            stats = dict(self.last_stats)
        lines = [
            stats.get("status", "대기 중"),
            f"frames {stats.get('captured_frame_count', 0)}  valid {stats.get('valid_frame_count', 0)}",
            f"FPS {float(stats.get('fps', 0.0)):.1f}",
            f"result {stats.get('final_display', '-')}",
        ]
        y = 28
        for line in lines:
            cv2.putText(
                frame_bgr,
                str(line),
                (12, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (20, 230, 120),
                2,
                cv2.LINE_AA,
            )
            y += 30
        return frame_bgr

    @staticmethod
    def _idle_stats() -> dict[str, Any]:
        return {
            "status": "대기 중",
            "elapsed_time": 0.0,
            "captured_frame_count": 0,
            "valid_frame_count": 0,
            "fps": 0.0,
            "final_display": "-",
            "raw_top1": "",
            "top1_confidence": 0.0,
            "top2_label": "",
            "top2_confidence": 0.0,
            "margin": 0.0,
            "input_shape": [],
            "top_k": [],
        }


def main() -> None:
    st.set_page_config(page_title="Golden Sign 5초 단일 동작 테스트", layout="wide")
    st.title("Golden Sign 5초 단일 동작 테스트")
    st.write(
        "5초 동안 하나의 수어 동작을 수행한 뒤, 수집된 프레임을 30프레임 시퀀스로 변환하여 한 번만 추론합니다."
    )

    settings = _sidebar_settings()
    _sidebar_path_status(settings)

    col_camera, col_result = st.columns([1.4, 1.0])
    with col_camera:
        ctx = webrtc_streamer(
            key="golden-sign-five-second-capture",
            mode=WebRtcMode.SENDRECV,
            media_stream_constraints={"video": True, "audio": False},
            video_processor_factory=FiveSecondCaptureProcessor,
            async_processing=True,
        )
        if st.button("5초 촬영 시작", type="primary", use_container_width=True):
            if ctx.video_processor:
                ctx.video_processor.start_capture(settings)
            else:
                st.warning("카메라가 준비된 뒤 다시 눌러 주세요.")

    with col_result:
        st.subheader("결과")
        status_box = st.empty()
        metric_box = st.empty()
        table_box = st.empty()
        detail_box = st.empty()

    while ctx.state.playing:
        processor = ctx.video_processor
        if processor:
            stats = processor.snapshot()
            _render_stats(status_box, metric_box, table_box, detail_box, stats)
        time.sleep(0.25)


def _sidebar_settings() -> CaptureSettings:
    st.sidebar.header("설정")
    capture_seconds = st.sidebar.number_input(
        "capture seconds",
        min_value=1,
        max_value=10,
        value=5,
        step=1,
        help="버튼을 누른 뒤 이 시간 동안 프레임을 수집합니다.",
    )
    sequence_length = st.sidebar.number_input(
        "sequence length",
        min_value=10,
        max_value=60,
        value=30,
        step=1,
        help="수집된 valid frame을 이 길이의 모델 입력 시퀀스로 샘플링합니다.",
    )
    confidence_threshold = st.sidebar.slider(
        "confidence threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        step=0.01,
        help="top1 confidence가 이 값 이하이면 최종 표시 결과를 '추론 중'으로 보여줍니다.",
    )
    model_path = resolve_user_path(
        st.sidebar.text_input("model path", value=str(DEFAULT_MODEL_PATH))
    )
    mirror_display = st.sidebar.checkbox(
        "mirror display",
        value=True,
        help="브라우저에 보이는 영상만 좌우 반전합니다. 모델 입력 좌표는 바꾸지 않습니다.",
    )
    mirror_processing = st.sidebar.checkbox(
        "mirror processing",
        value=False,
        help="모델 입력 좌표까지 좌우 반전합니다. 학습 데이터 방향과 맞출 때만 켜세요.",
    )
    save_debug_output = st.sidebar.checkbox(
        "save debug output",
        value=False,
        help="추론 요약을 five_second_capture_test/outputs/session_*.json에 저장합니다.",
    )
    return CaptureSettings(
        capture_seconds=float(capture_seconds),
        sequence_length=int(sequence_length),
        confidence_threshold=float(confidence_threshold),
        model_path=model_path,
        mirror_display=mirror_display,
        mirror_processing=mirror_processing,
        save_debug_output=save_debug_output,
    )


def _sidebar_path_status(settings: CaptureSettings) -> None:
    st.sidebar.caption(f"model_test_root: {MODEL_TEST_ROOT}")
    if settings.model_path.exists():
        st.sidebar.success(f"model found: {settings.model_path.name}")
    else:
        st.sidebar.error(MODEL_NOT_FOUND_MESSAGE)
        st.sidebar.caption(f"입력 경로: {settings.model_path}")
    if settings.sequence_length != 30:
        st.sidebar.warning("현재 모델이 30프레임 고정이면 sequence length는 30을 권장합니다.")
    st.sidebar.caption(f"lower body zeroed BODY_25 indices: {lower_body_indices_text()}")


def _render_stats(
    status_box,
    metric_box,
    table_box,
    detail_box,
    stats: dict[str, Any],
) -> None:
    status_box.markdown(f"**상태:** {stats.get('status', '대기 중')}")
    with metric_box.container():
        c1, c2, c3 = st.columns(3)
        c1.metric("elapsed time", f"{float(stats.get('elapsed_time', 0.0)):.1f}s")
        c2.metric("captured frame count", int(stats.get("captured_frame_count", 0)))
        c3.metric("valid keypoint frame count", int(stats.get("valid_frame_count", 0)))
        c4, c5, c6 = st.columns(3)
        c4.metric("estimated FPS", f"{float(stats.get('fps', 0.0)):.1f}")
        c5.metric("top1 confidence", f"{float(stats.get('top1_confidence', 0.0)):.3f}")
        c6.metric("margin", f"{float(stats.get('margin', 0.0)):.3f}")

    top_k = stats.get("top_k") or []
    if top_k:
        table_box.dataframe(pd.DataFrame(top_k), hide_index=True, use_container_width=True)
    else:
        table_box.info("촬영 완료 후 top-k 확률이 표시됩니다.")

    detail_box.markdown(_format_detail(stats))


def _format_detail(stats: dict[str, Any]) -> str:
    lines = [
        f"**최종 표시 결과:** {stats.get('final_display', '-')}",
        f"**raw top1 label:** {stats.get('raw_top1', '-')}",
        f"**top1 confidence:** {float(stats.get('top1_confidence', 0.0)):.3f}",
        f"**top2 label:** {stats.get('top2_label', '-')}",
        f"**top2 confidence:** {float(stats.get('top2_confidence', 0.0)):.3f}",
        f"**입력 shape:** `{stats.get('input_shape', [])}`",
        f"**평균 FPS:** {float(stats.get('fps', 0.0)):.2f}",
    ]
    if stats.get("padded_count") is not None:
        lines.append(f"**padding frame count:** {stats.get('padded_count')}")
    if stats.get("label_map_source"):
        lines.append(f"**label map:** `{stats.get('label_map_source')}`")
    if stats.get("model_status"):
        lines.append(f"**model:** `{stats.get('model_status')}`")
    if stats.get("warning"):
        lines.append(f"**경고:** {stats.get('warning')}")
    if stats.get("error"):
        lines.append(f"**오류:** {stats.get('error')}")
    if stats.get("debug_path"):
        lines.append(f"**debug output:** `{stats.get('debug_path')}`")
    return "\n\n".join(lines)


def _merge_preprocess_stats(stats_list: list[dict[str, Any]]) -> dict[str, Any]:
    if not stats_list:
        return {}
    visible_counts = [int(item.get("visible_point_count", 0)) for item in stats_list]
    scales = [float(item.get("scale", 1.0)) for item in stats_list]
    return {
        "visible_point_count_min": int(min(visible_counts)),
        "visible_point_count_max": int(max(visible_counts)),
        "visible_point_count_mean": float(sum(visible_counts) / len(visible_counts)),
        "scale_mean": float(sum(scales) / len(scales)),
    }


if __name__ == "__main__":
    main()

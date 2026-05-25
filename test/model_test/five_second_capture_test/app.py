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
from five_second_capture_test.src.json_session_writer import (
    create_session_dir,
    save_frame_json,
    save_prediction,
    save_quality_report,
    save_sampled_json,
    save_session_meta,
)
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
from five_second_capture_test.src.upper_body_pose import (
    BODY25_LOWER_INDICES,
    lower_body_indices_text,
)


@dataclass(frozen=True)
class CaptureSettings:
    capture_seconds: float
    sequence_length: int
    confidence_threshold: float
    model_path: Path
    mirror_display: bool
    mirror_processing: bool
    save_debug_output: bool
    save_captured_json: bool
    save_sampled_json: bool
    output_session_name: str
    upper_body_only: bool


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
            self.converter = OpenPoseJsonConverter(upper_body_only=settings.upper_body_only)
            self.feature_builder = FeatureBuilder(upper_body_only=settings.upper_body_only)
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
                "json_session_dir": "",
                "saved_frame_json_count": 0,
                "sampled_json_count": 0,
                "upper_body_only": settings.upper_body_only,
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
        quality = _frame_quality(converted)
        timestamp = time.perf_counter() - started_at

        self.captured_frames.append(
            {
                "timestamp": timestamp,
                "processed_frame_index": len(self.captured_frames),
                "frame_index": self.frame_idx,
                "image_width": int(frame_bgr.shape[1]),
                "image_height": int(frame_bgr.shape[0]),
                "openpose_like_json": converted,
                "feature_201": feature_result.feature,
                "valid": valid,
                "pose_detected": landmarks.pose_detected,
                "face_detected": landmarks.face_detected,
                "left_hand_detected": landmarks.left_hand_detected,
                "right_hand_detected": landmarks.right_hand_detected,
                "quality": quality,
            }
        )
        if valid:
            self.valid_features.append(feature_result.feature)
            self.preprocess_stats.append(feature_result.preprocess_stats)

        captured = len(self.captured_frames)
        fps = captured / max(elapsed, 1e-6)
        running_quality = _build_quality_report(
            self.captured_frames,
            [],
            fps,
            upper_body_only=settings.upper_body_only,
        )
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
                "face": landmarks.face_detected,
                "processing_resolution": [int(frame_bgr.shape[1]), int(frame_bgr.shape[0])],
                **running_quality,
            }

    def _finish_capture(self, settings: CaptureSettings) -> None:
        with self.lock:
            self.capture_active = False
            self.last_stats = {**self.last_stats, "status": "처리 중"}

        captured_count = len(self.captured_frames)
        valid_count = len(self.valid_features)
        elapsed = max(time.perf_counter() - self.capture_started_at, settings.capture_seconds)
        fps = captured_count / max(elapsed, 1e-6)
        session_dir = self._create_json_session(settings)
        summary_base = {
            "capture_seconds": settings.capture_seconds,
            "sequence_length": settings.sequence_length,
            "model_path": str(settings.model_path),
            "captured_frame_count": captured_count,
            "valid_frame_count": valid_count,
            "fps": fps,
            "preprocess_stats": _merge_preprocess_stats(self.preprocess_stats),
            "json_session_dir": str(session_dir) if session_dir else "",
            "saved_frame_json_count": 0,
            "sampled_json_count": 0,
            "quality_report": _build_quality_report(
                self.captured_frames,
                [],
                fps,
                upper_body_only=settings.upper_body_only,
            ),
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
            self._save_json_outputs(session_dir, settings, result, None, [])
            self._store_result(result, settings)
            return

        try:
            sample = sample_sequence(self.valid_features, settings.sequence_length)
            sampled_frame_entries = self._sampled_frame_entries(sample.indices)
            result_quality_report = _build_quality_report(
                self.captured_frames,
                sampled_frame_entries,
                fps,
                model_input_shape=list(sample.model_input.shape),
                upper_body_only=settings.upper_body_only,
            )
            runner = InferenceRunner(settings.model_path)
            if not runner.available:
                result = {
                    **summary_base,
                    "quality_report": result_quality_report,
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
                self._save_json_outputs(session_dir, settings, result, sample, sampled_frame_entries)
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
                    "quality_report": result_quality_report,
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
                self._save_json_outputs(session_dir, settings, result, sample, sampled_frame_entries)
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
                "quality_report": result_quality_report,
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
            self._save_json_outputs(session_dir, settings, result, sample, sampled_frame_entries)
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
            self._save_json_outputs(session_dir, settings, result, None, [])
            self._store_result(result, settings)

    def _create_json_session(self, settings: CaptureSettings) -> Path | None:
        if not (settings.save_captured_json or settings.save_sampled_json):
            return None
        return create_session_dir(session_name=settings.output_session_name or None)

    def _sampled_frame_entries(self, sampled_indices: list[int]) -> list[dict[str, Any]]:
        valid_entries = [frame for frame in self.captured_frames if frame.get("valid")]
        return [valid_entries[index] for index in sampled_indices if 0 <= index < len(valid_entries)]

    def _save_json_outputs(
        self,
        session_dir: Path | None,
        settings: CaptureSettings,
        result: dict[str, Any],
        sample,
        sampled_frame_entries: list[dict[str, Any]],
    ) -> None:
        if session_dir is None:
            return

        saved_frame_count = 0
        sampled_json_count = 0
        if settings.save_captured_json:
            for processed_index, frame_data in enumerate(self.captured_frames):
                save_frame_json(
                    session_dir,
                    processed_index,
                    _with_frame_metadata(frame_data["openpose_like_json"], frame_data),
                )
                saved_frame_count += 1

        if settings.save_sampled_json and sample is not None:
            for sampled_index, frame_data in enumerate(sampled_frame_entries):
                save_sampled_json(
                    session_dir,
                    sampled_index,
                    int(frame_data["processed_frame_index"]),
                    frame_data["openpose_like_json"],
                    metadata=_frame_metadata(frame_data),
                )
                sampled_json_count += 1

        sampled_source_indices = [
            int(frame_data["processed_frame_index"]) for frame_data in sampled_frame_entries
        ]
        input_shape = result.get("input_shape") or (
            list(sample.model_input.shape) if sample is not None else []
        )
        quality_report = {
            **_build_quality_report(
                self.captured_frames,
                sampled_frame_entries,
                result.get("fps", 0.0),
                model_input_shape=input_shape,
                upper_body_only=settings.upper_body_only,
            ),
            **dict(result.get("quality_report") or {}),
        }
        meta = {
            "session_id": session_dir.name,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "capture_seconds": settings.capture_seconds,
            "sequence_length": settings.sequence_length,
            "model_path": str(settings.model_path),
            "output_dir": str(session_dir),
            "captured_frame_count": len(self.captured_frames),
            "saved_frame_json_count": saved_frame_count,
            "sampled_json_count": sampled_json_count,
            "sampled_source_indices": sampled_source_indices,
            "estimated_fps": result.get("fps", 0.0),
            "image_width": _first_image_value(self.captured_frames, "image_width"),
            "image_height": _first_image_value(self.captured_frames, "image_height"),
            "processing_resolution": quality_report.get("processing_resolution", [0, 0]),
            "mirror_display": settings.mirror_display,
            "mirror_processing": settings.mirror_processing,
            "upper_body_only": settings.upper_body_only,
            "zeroed_body25_indices": BODY25_LOWER_INDICES,
            "feature_order": self.feature_builder.feature_fields,
            "feature_dim": 201,
            "input_shape": input_shape,
        }
        prediction_payload = {
            "final_display": result.get("final_display", "추론 중"),
            "raw_top1_label": result.get("raw_top1", ""),
            "top1_confidence": result.get("top1_confidence", 0.0),
            "top2_label": result.get("top2_label", ""),
            "top2_confidence": result.get("top2_confidence", 0.0),
            "margin": result.get("margin", 0.0),
            "confidence_threshold": settings.confidence_threshold,
            "top_k": result.get("top_k", []),
            "input_shape": input_shape,
            "error": result.get("error", ""),
        }
        save_session_meta(session_dir, meta)
        save_prediction(session_dir, prediction_payload)
        save_quality_report(session_dir, quality_report)
        result.update(
            {
                "json_session_dir": str(session_dir),
                "saved_frame_json_count": saved_frame_count,
                "sampled_json_count": sampled_json_count,
                "sampled_source_indices": sampled_source_indices,
                "quality_report": quality_report,
                **quality_report,
            }
        )

    def _store_result(self, result: dict[str, Any], settings: CaptureSettings) -> None:
        if result.get("quality_report"):
            result = {**result, **dict(result["quality_report"])}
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
            f"pose {stats.get('pose_detected_frames', 0)} face {stats.get('face_detected_frames', 0)}",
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
        if st.button("5초 촬영 시작", type="primary", width="stretch"):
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
    save_captured_json = st.sidebar.checkbox(
        "save captured JSON",
        value=True,
        help="5초 동안 촬영된 모든 처리 프레임의 OpenPose 호환 JSON을 저장합니다.",
    )
    save_sampled_json = st.sidebar.checkbox(
        "save sampled 30 JSON",
        value=True,
        help="샘플링된 30프레임 JSON은 실제 모델 입력에 사용된 프레임을 재현하기 위한 용도입니다.",
    )
    upper_body_only = st.sidebar.checkbox(
        "upper_body_only",
        value=True,
        help="기본값은 True입니다. 디버깅할 때만 꺼서 하체 zero-out 여부에 따른 confidence를 비교하세요.",
    )
    output_session_name = st.sidebar.text_input(
        "output session name",
        value="",
        help="비워두면 session_YYYYMMDD_HHMMSS 형식으로 자동 생성합니다.",
    )
    return CaptureSettings(
        capture_seconds=float(capture_seconds),
        sequence_length=int(sequence_length),
        confidence_threshold=float(confidence_threshold),
        model_path=model_path,
        mirror_display=mirror_display,
        mirror_processing=mirror_processing,
        save_debug_output=save_debug_output,
        save_captured_json=save_captured_json,
        save_sampled_json=save_sampled_json,
        output_session_name=output_session_name,
        upper_body_only=upper_body_only,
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
    if settings.upper_body_only:
        st.sidebar.caption(f"lower body zeroed BODY_25 indices: {lower_body_indices_text()}")
    else:
        st.sidebar.caption("upper_body_only is off: lower body keypoints are kept.")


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
        q1, q2, q3, q4, q5 = st.columns(5)
        q1.metric("pose frames", int(stats.get("pose_detected_frames", 0)))
        q2.metric("face frames", int(stats.get("face_detected_frames", 0)))
        q3.metric("left hand", int(stats.get("left_hand_detected_frames", 0)))
        q4.metric("right hand", int(stats.get("right_hand_detected_frames", 0)))
        q5.metric("both hands", int(stats.get("both_hands_detected_frames", 0)))

    top_k = stats.get("top_k") or []
    if top_k:
        table_box.dataframe(pd.DataFrame(top_k), hide_index=True, width="stretch")
    else:
        table_box.info("촬영 완료 후 top-k 확률이 표시됩니다.")

    with detail_box.container():
        for warning in stats.get("warnings") or []:
            st.warning(str(warning))
        st.markdown(_format_detail(stats))
        if stats.get("json_session_dir"):
            st.code(str(stats.get("json_session_dir")), language="text")


def _format_detail(stats: dict[str, Any]) -> str:
    lines = [
        f"**최종 표시 결과:** {stats.get('final_display', '-')}",
        f"**raw top1 label:** {stats.get('raw_top1', '-')}",
        f"**top1 confidence:** {float(stats.get('top1_confidence', 0.0)):.3f}",
        f"**top2 label:** {stats.get('top2_label', '-')}",
        f"**top2 confidence:** {float(stats.get('top2_confidence', 0.0)):.3f}",
        f"**입력 shape:** `{stats.get('input_shape', [])}`",
        f"**평균 FPS:** {float(stats.get('fps', 0.0)):.2f}",
        f"**Pose 검출률:** {_rate_text(stats.get('pose_detected_frames', 0), stats.get('processed_frame_count', stats.get('captured_frame_count', 0)))}",
        f"**Face 검출률:** {_rate_text(stats.get('face_detected_frames', 0), stats.get('processed_frame_count', stats.get('captured_frame_count', 0)))}",
        f"**Left hand 검출률:** {_rate_text(stats.get('left_hand_detected_frames', 0), stats.get('processed_frame_count', stats.get('captured_frame_count', 0)))}",
        f"**Right hand 검출률:** {_rate_text(stats.get('right_hand_detected_frames', 0), stats.get('processed_frame_count', stats.get('captured_frame_count', 0)))}",
        f"**Both hands 검출률:** {_rate_text(stats.get('both_hands_detected_frames', 0), stats.get('processed_frame_count', stats.get('captured_frame_count', 0)))}",
        f"**Saved JSON schema:** {'OK' if stats.get('schema_lengths_ok', True) else 'INVALID'}",
        f"**평균 face nonzero points:** {float(stats.get('avg_nonzero_face_points', 0.0)):.1f}",
        f"**평균 left hand nonzero points:** {float(stats.get('avg_nonzero_left_hand_points', 0.0)):.1f}",
        f"**평균 right hand nonzero points:** {float(stats.get('avg_nonzero_right_hand_points', 0.0)):.1f}",
        f"**평균 face confidence positive:** {float(stats.get('avg_face_conf_positive_points', 0.0)):.1f} / 70",
        f"**평균 left hand confidence positive:** {float(stats.get('avg_left_hand_conf_positive_points', 0.0)):.1f} / 21",
        f"**평균 right hand confidence positive:** {float(stats.get('avg_right_hand_conf_positive_points', 0.0)):.1f} / 21",
    ]
    if stats.get("padded_count") is not None:
        lines.append(f"**padding frame count:** {stats.get('padded_count')}")
    if stats.get("json_session_dir"):
        lines.extend(
            [
                f"**JSON 저장 완료:** `{stats.get('json_session_dir')}`",
                f"**전체 프레임 JSON:** {stats.get('saved_frame_json_count', 0)}개",
                f"**모델 입력 sampled JSON:** {stats.get('sampled_json_count', 0)}개",
            ]
        )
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
    if stats.get("processing_resolution"):
        lines.append(f"**처리 해상도:** `{stats.get('processing_resolution')}`")
    warnings = stats.get("warnings") or []
    if warnings:
        lines.append("**좌표 품질 경고:** " + " / ".join(str(item) for item in warnings))
    return "\n\n".join(lines)


def _with_frame_metadata(openpose_json: dict[str, Any], frame_data: dict[str, Any]) -> dict[str, Any]:
    payload = dict(openpose_json)
    payload["metadata"] = _frame_metadata(frame_data)
    return payload


def _frame_metadata(frame_data: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_frame_index": int(frame_data.get("processed_frame_index", 0)),
        "source_global_frame_index": int(frame_data.get("frame_index", 0)),
        "timestamp": float(frame_data.get("timestamp", 0.0)),
        "image_width": int(frame_data.get("image_width", 0)),
        "image_height": int(frame_data.get("image_height", 0)),
        "valid": bool(frame_data.get("valid", False)),
        "pose_detected": bool(frame_data.get("pose_detected", False)),
        "face_detected": bool(frame_data.get("face_detected", False)),
        "left_hand_detected": bool(frame_data.get("left_hand_detected", False)),
        "right_hand_detected": bool(frame_data.get("right_hand_detected", False)),
        "quality": dict(frame_data.get("quality", {})),
    }


def _first_image_value(frames: list[dict[str, Any]], key: str) -> int:
    if not frames:
        return 0
    return int(frames[0].get(key, 0))


def _rate_text(count: Any, total: Any) -> str:
    count_i = int(count or 0)
    total_i = int(total or 0)
    if total_i <= 0:
        return f"{count_i}/0 (0.0%)"
    return f"{count_i}/{total_i} ({count_i / total_i:.1%})"


def _frame_quality(openpose_json: dict[str, Any]) -> dict[str, float]:
    people = _people(openpose_json)
    pose_count = count_conf_positive(people.get("pose_keypoints_2d", []), 3)
    face_count = count_conf_positive(people.get("face_keypoints_2d", []), 3)
    left_count = count_conf_positive(people.get("hand_left_keypoints_2d", []), 3)
    right_count = count_conf_positive(people.get("hand_right_keypoints_2d", []), 3)
    return {
        "pose_conf_positive_points": float(pose_count),
        "face_conf_positive_points": float(face_count),
        "left_hand_conf_positive_points": float(left_count),
        "right_hand_conf_positive_points": float(right_count),
        "pose_conf_positive_ratio": pose_count / 25.0,
        "face_conf_positive_ratio": face_count / 70.0,
        "left_hand_conf_positive_ratio": left_count / 21.0,
        "right_hand_conf_positive_ratio": right_count / 21.0,
        "pose_nonzero_points": float(pose_count),
        "face_nonzero_points": float(face_count),
        "left_hand_nonzero_points": float(left_count),
        "right_hand_nonzero_points": float(right_count),
        "pose_nonzero_ratio": pose_count / 25.0,
        "face_nonzero_ratio": face_count / 70.0,
        "left_hand_nonzero_ratio": left_count / 21.0,
        "right_hand_nonzero_ratio": right_count / 21.0,
    }


def _build_quality_report(
    frames: list[dict[str, Any]],
    sampled_frames: list[dict[str, Any]],
    fps: float,
    model_input_shape: list[int] | None = None,
    upper_body_only: bool = True,
) -> dict[str, Any]:
    captured_count = len(frames)
    sampled_left_ratio = _avg_quality(sampled_frames, "left_hand_nonzero_ratio")
    sampled_right_ratio = _avg_quality(sampled_frames, "right_hand_nonzero_ratio")
    schema_lengths_ok = _schema_lengths_ok(frames) and _schema_lengths_ok(sampled_frames)
    processing_resolution = [
        _first_image_value(frames, "image_width"),
        _first_image_value(frames, "image_height"),
    ]
    pose_frames = _count_flag(frames, "pose_detected")
    face_frames = _count_flag(frames, "face_detected")
    left_hand_frames = _count_flag(frames, "left_hand_detected")
    right_hand_frames = _count_flag(frames, "right_hand_detected")
    both_hands_frames = sum(
        1
        for frame in frames
        if frame.get("left_hand_detected") and frame.get("right_hand_detected")
    )
    warnings = _quality_warnings(
        captured_count,
        pose_frames,
        face_frames,
        left_hand_frames,
        right_hand_frames,
        both_hands_frames,
        sampled_left_ratio,
        sampled_right_ratio,
        len(sampled_frames),
        schema_lengths_ok,
    )
    return {
        "total_frames": captured_count,
        "captured_frame_count": captured_count,
        "processed_frame_count": captured_count,
        "sampled_frame_count": len(sampled_frames),
        "processing_resolution": processing_resolution,
        "estimated_fps": float(fps),
        "pose_detected_frames": pose_frames,
        "face_detected_frames": face_frames,
        "left_hand_detected_frames": left_hand_frames,
        "right_hand_detected_frames": right_hand_frames,
        "both_hands_detected_frames": both_hands_frames,
        "frames_with_both_hands": both_hands_frames,
        "avg_nonzero_face_points": _avg_quality(frames, "face_nonzero_points"),
        "avg_nonzero_left_hand_points": _avg_quality(frames, "left_hand_nonzero_points"),
        "avg_nonzero_right_hand_points": _avg_quality(frames, "right_hand_nonzero_points"),
        "avg_face_conf_positive_points": _avg_quality(frames, "face_conf_positive_points"),
        "avg_left_hand_conf_positive_points": _avg_quality(frames, "left_hand_conf_positive_points"),
        "avg_right_hand_conf_positive_points": _avg_quality(frames, "right_hand_conf_positive_points"),
        "pose_nonzero_ratio_avg": _avg_quality(frames, "pose_nonzero_ratio"),
        "face_nonzero_ratio_avg": _avg_quality(frames, "face_nonzero_ratio"),
        "left_hand_nonzero_ratio_avg": _avg_quality(frames, "left_hand_nonzero_ratio"),
        "right_hand_nonzero_ratio_avg": _avg_quality(frames, "right_hand_nonzero_ratio"),
        "face_nonzero_ratio": _avg_quality(frames, "face_nonzero_ratio"),
        "left_hand_nonzero_ratio": _avg_quality(frames, "left_hand_nonzero_ratio"),
        "right_hand_nonzero_ratio": _avg_quality(frames, "right_hand_nonzero_ratio"),
        "sampled_left_hand_nonzero_ratio": sampled_left_ratio,
        "sampled_right_hand_nonzero_ratio": sampled_right_ratio,
        "sampled_keypoint_preview": _sampled_keypoint_preview(sampled_frames),
        "upper_body_only": bool(upper_body_only),
        "model_input_shape": model_input_shape or [],
        "schema_lengths_ok": schema_lengths_ok,
        "validation": _validation_summary(frames),
        "warnings": warnings,
    }


def _people(openpose_json: dict[str, Any]) -> dict[str, Any]:
    people = openpose_json.get("people", {})
    if isinstance(people, list):
        return people[0] if people else {}
    if isinstance(people, dict):
        return people
    return {}


def _nonzero_point_ratio(values: list[float], stride: int) -> float:
    if not values:
        return 0.0
    point_count = len(values) // stride
    if point_count == 0:
        return 0.0
    nonzero = 0
    for index in range(point_count):
        base = index * stride
        point = values[base : base + stride]
        if any(abs(float(item)) > 1e-6 for item in point):
            nonzero += 1
    return float(nonzero / point_count)


def _count_flag(frames: list[dict[str, Any]], key: str) -> int:
    return sum(1 for frame in frames if frame.get(key))


def _avg_quality(frames: list[dict[str, Any]], key: str) -> float:
    if not frames:
        return 0.0
    return float(sum(float(frame.get("quality", {}).get(key, 0.0)) for frame in frames) / len(frames))


def _sampled_keypoint_preview(sampled_frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not sampled_frames:
        return []
    indexes = sorted({0, len(sampled_frames) // 2, len(sampled_frames) - 1})
    preview = []
    for sampled_index in indexes:
        frame = sampled_frames[sampled_index]
        people = _people(frame.get("openpose_like_json", {}))
        preview.append(
            {
                "sampled_index": sampled_index,
                "source_frame_index": int(frame.get("processed_frame_index", 0)),
                "pose_nonzero_points": _nonzero_point_count(
                    people.get("pose_keypoints_2d", []), 3
                ),
                "face_nonzero_points": _nonzero_point_count(
                    people.get("face_keypoints_2d", []), 3
                ),
                "left_hand_nonzero_points": _nonzero_point_count(
                    people.get("hand_left_keypoints_2d", []), 3
                ),
                "right_hand_nonzero_points": _nonzero_point_count(
                    people.get("hand_right_keypoints_2d", []), 3
                ),
                "face_conf_positive_points": count_conf_positive(
                    people.get("face_keypoints_2d", []), 3
                ),
                "left_hand_conf_positive_points": count_conf_positive(
                    people.get("hand_left_keypoints_2d", []), 3
                ),
                "right_hand_conf_positive_points": count_conf_positive(
                    people.get("hand_right_keypoints_2d", []), 3
                ),
            }
        )
    return preview


def _nonzero_point_count(values: list[float], stride: int) -> int:
    if not values:
        return 0
    point_count = len(values) // stride
    nonzero = 0
    for index in range(point_count):
        base = index * stride
        point = values[base : base + stride]
        if any(abs(float(item)) > 1e-6 for item in point):
            nonzero += 1
    return nonzero


def count_conf_positive(flat_keypoints: list[float], stride: int) -> int:
    if not flat_keypoints:
        return 0
    count = 0
    for index in range(0, len(flat_keypoints), stride):
        if index + stride - 1 < len(flat_keypoints) and float(flat_keypoints[index + stride - 1]) > 0:
            count += 1
    return count


def validate_openpose_like_json(frame_json: dict[str, Any]) -> dict[str, Any]:
    person = _people(frame_json)
    checks = {
        "pose_len_ok": len(person.get("pose_keypoints_2d", [])) == 75,
        "face_len_ok": len(person.get("face_keypoints_2d", [])) == 210,
        "left_hand_len_ok": len(person.get("hand_left_keypoints_2d", [])) == 63,
        "right_hand_len_ok": len(person.get("hand_right_keypoints_2d", [])) == 63,
        "pose3d_len_ok": len(person.get("pose_keypoints_3d", [])) == 100,
        "face3d_len_ok": len(person.get("face_keypoints_3d", [])) == 280,
        "left_hand3d_len_ok": len(person.get("hand_left_keypoints_3d", [])) == 84,
        "right_hand3d_len_ok": len(person.get("hand_right_keypoints_3d", [])) == 84,
        "face_conf_positive": count_conf_positive(person.get("face_keypoints_2d", []), 3),
        "left_hand_conf_positive": count_conf_positive(person.get("hand_left_keypoints_2d", []), 3),
        "right_hand_conf_positive": count_conf_positive(person.get("hand_right_keypoints_2d", []), 3),
    }
    checks["all_lengths_ok"] = all(
        bool(value) for key, value in checks.items() if key.endswith("_ok")
    )
    return checks


def _validation_summary(frames: list[dict[str, Any]]) -> dict[str, Any]:
    if not frames:
        return {}
    first = validate_openpose_like_json(frames[0].get("openpose_like_json", {}))
    last = validate_openpose_like_json(frames[-1].get("openpose_like_json", {}))
    return {"first_frame": first, "last_frame": last}


def _schema_lengths_ok(frames: list[dict[str, Any]]) -> bool:
    expected = {
        "face_keypoints_2d": 210,
        "pose_keypoints_2d": 75,
        "hand_left_keypoints_2d": 63,
        "hand_right_keypoints_2d": 63,
        "face_keypoints_3d": 280,
        "pose_keypoints_3d": 100,
        "hand_left_keypoints_3d": 84,
        "hand_right_keypoints_3d": 84,
    }
    for frame in frames:
        people = _people(frame.get("openpose_like_json", {}))
        for key, length in expected.items():
            if len(people.get(key, [])) != length:
                return False
    return True


def _quality_warnings(
    captured_count: int,
    pose_frames: int,
    face_frames: int,
    left_hand_frames: int,
    right_hand_frames: int,
    both_hands_frames: int,
    sampled_left_ratio: float,
    sampled_right_ratio: float,
    sampled_count: int,
    schema_lengths_ok: bool,
) -> list[str]:
    if captured_count == 0:
        return ["No processed frames were captured."]

    warnings = []
    if not schema_lengths_ok:
        warnings.append("Saved JSON schema lengths are invalid.")
    if pose_frames / captured_count < 0.8:
        warnings.append(f"Pose landmarks detected in only {pose_frames}/{captured_count} frames.")
    if face_frames / captured_count < 0.5:
        warnings.append("face detection rate is low")
        warnings.append(f"Face landmarks detected in only {face_frames}/{captured_count} frames.")
    if left_hand_frames / captured_count < 0.3:
        warnings.append("left hand detection rate is low")
        warnings.append(
            f"Left hand landmarks detected in only {left_hand_frames}/{captured_count} frames."
        )
    if right_hand_frames / captured_count < 0.3:
        warnings.append("right hand detection rate is low")
        warnings.append(
            f"Right hand landmarks detected in only {right_hand_frames}/{captured_count} frames."
        )
    if both_hands_frames / captured_count < 0.2:
        warnings.append("both hands detection rate is low")
    if sampled_count and (sampled_left_ratio < 0.3 or sampled_right_ratio < 0.3):
        warnings.append("sampled model input has too few hand keypoints")
    if both_hands_frames / captured_count < 0.2:
        warnings.append(
            "Current saved JSON may be mostly pose-only or single-hand; prediction may be unreliable."
        )
    return warnings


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

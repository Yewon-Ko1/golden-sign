from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from preprocess import (
    PreprocessError,
    infer_expected_label_from_path,
    iter_clip_dirs,
    preprocess_input,
)


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = SCRIPT_DIR.parent / "models" / "lstm_tuned_sign_model.keras"
DEFAULT_LABEL_MAP = SCRIPT_DIR / "label_map.json"
OUTPUT_DIR = SCRIPT_DIR / "outputs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AI Hub/OpenPose JSON을 LSTM .keras 모델에 직접 넣어 예측합니다."
    )
    parser.add_argument("--input", required=True, help="JSON 파일 또는 JSON 프레임 폴더")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Keras 모델 경로")
    parser.add_argument("--label-map", default=str(DEFAULT_LABEL_MAP), help="label_map.json 경로")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.6)
    parser.add_argument("--margin-threshold", type=float, default=0.15)
    parser.add_argument("--sequence-length", type=int, default=30)
    parser.add_argument("--expected-label", default=None)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument(
        "--window-mode",
        choices=["first", "sliding", "center_sample"],
        default="center_sample",
        help="center_sample은 학습 노트북의 np.linspace 샘플링과 동일합니다.",
    )
    parser.add_argument(
        "--single-frame-policy",
        choices=["repeat", "zero_pad"],
        default="repeat",
    )
    parser.add_argument("--dump-vector", action="store_true")
    parser.add_argument("--save-output", action="store_true")
    return parser.parse_args()


def load_label_map(path: str) -> dict[int, str] | None:
    label_path = Path(path)
    if not label_path.exists():
        print("[WARNING] label_map.json을 찾지 못했습니다.")
        print("[WARNING] 단어명 대신 class index로 출력합니다.")
        print(f"[WARNING] expected path: {label_path}")
        return None

    with label_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        return {i: str(label) for i, label in enumerate(data)}
    if isinstance(data, dict):
        return {int(key): str(value) for key, value in data.items()}

    raise ValueError("label_map은 dict 또는 list 형식이어야 합니다.")


def label_or_index(index: int, label_map: dict[int, str] | None) -> str:
    if label_map is None:
        return f"class_{index}"
    return label_map.get(index, f"class_{index}")


def load_model(model_path: str):
    path = Path(model_path)
    if not path.exists():
        print("[ERROR] 모델 파일을 찾을 수 없습니다.")
        print(f"expected path: {path}")
        print("현재 작업 디렉토리를 model_test로 맞춘 뒤 다시 실행하세요.")
        return None

    try:
        from tensorflow import keras
    except Exception as exc:  # pragma: no cover - environment dependent
        print("[ERROR] TensorFlow/Keras를 import하지 못했습니다.")
        print(str(exc))
        return None

    try:
        return keras.models.load_model(path)
    except Exception as exc:  # pragma: no cover - environment dependent
        print("[ERROR] 모델 로드에 실패했습니다. TensorFlow/Keras 버전 문제일 수 있습니다.")
        print(str(exc))
        return None


def model_shape_matches(model_input_shape: Any, x_shape: tuple[int, ...]) -> bool:
    if isinstance(model_input_shape, list):
        model_input_shape = model_input_shape[0]
    expected = tuple(model_input_shape[1:])
    actual = tuple(x_shape[1:])
    if len(expected) != len(actual):
        return False
    return all(e is None or int(e) == int(a) for e, a in zip(expected, actual))


def print_debug_sections(model_path: str, model: Any, debug_info: dict[str, Any]) -> None:
    print("[MODEL]")
    print(f"model_path: {model_path}")
    print(f"model_input_shape: {model.input_shape}")
    print(f"model_output_shape: {model.output_shape}")
    print()

    print("[INPUT]")
    for key in (
        "input_path",
        "input_type",
        "num_json_files",
        "num_frames_detected",
        "sequence_length_used",
        "input_reliability",
        "window_mode",
        "num_sequences",
    ):
        print(f"{key}: {debug_info.get(key)}")
    print()

    print("[PREPROCESS]")
    for key in (
        "x_shape",
        "x_dtype",
        "x_min",
        "x_max",
        "x_mean",
        "x_std",
        "zero_ratio",
        "nonzero_ratio",
        "has_nan",
        "has_inf",
        "first_frame_first_20_values",
    ):
        print(f"{key}: {debug_info.get(key)}")
    print()

    reliability = debug_info.get("input_reliability")
    if reliability == "low_single_frame":
        print("[WARNING] 입력 JSON은 1프레임짜리로 보입니다.")
        print("[WARNING] LSTM 모델은 30프레임 시퀀스를 기대하므로, 이 결과는 전처리/shape 확인용으로만 사용하세요.")
    elif reliability == "padded_short_sequence":
        print("[WARNING] 입력 프레임 수가 sequence_length보다 적습니다.")
        print("[WARNING] 짧은 시퀀스 보정이 들어갔으므로 예측 신뢰도가 낮을 수 있습니다.")


def prediction_summary(
    probs: np.ndarray,
    label_map: dict[int, str] | None,
    top_k: int,
    threshold: float,
    margin_threshold: float,
) -> dict[str, Any]:
    top_k = max(1, min(top_k, len(probs)))
    order = np.argsort(probs)[::-1][:top_k]
    top = [
        {
            "index": int(index),
            "label": label_or_index(int(index), label_map),
            "confidence": float(probs[index]),
        }
        for index in order
    ]

    top1 = top[0]
    top2 = top[1] if len(top) > 1 else {"label": None, "confidence": 0.0, "index": None}
    margin = float(top1["confidence"] - top2["confidence"])

    if top1["confidence"] < threshold:
        final_decision = "인식 불확실"
        reason = "top1 confidence < threshold"
    elif margin < margin_threshold:
        final_decision = "인식 불확실"
        reason = "top1-top2 margin < margin_threshold"
    else:
        final_decision = top1["label"]
        reason = "accepted"

    return {
        "raw_argmax_index": int(np.argmax(probs)),
        "top": top,
        "top1_label_or_index": top1["label"],
        "top1_confidence": top1["confidence"],
        "top2_label_or_index": top2["label"],
        "top2_confidence": top2["confidence"],
        "margin_top1_top2": margin,
        "final_decision": final_decision,
        "reason": reason,
    }


def evaluate_correctness(summary: dict[str, Any], expected_label: str | None) -> dict[str, Any]:
    if not expected_label:
        return {
            "expected_label": None,
            "top1_matches_expected": None,
            "final_matches_expected": None,
            "correctness_note": "expected_label 없음",
        }

    top1_matches = summary["top1_label_or_index"] == expected_label
    final_matches = summary["final_decision"] == expected_label
    return {
        "expected_label": expected_label,
        "top1_matches_expected": top1_matches,
        "final_matches_expected": final_matches,
        "correctness_note": "checked",
    }


def print_prediction(
    summary: dict[str, Any],
    probs: np.ndarray,
    correctness: dict[str, Any],
) -> None:
    print("[PREDICTION]")
    print(f"raw_probabilities: {probs}")
    print(f"raw_argmax_index: {summary['raw_argmax_index']}")
    print(f"top1_label_or_index: {summary['top1_label_or_index']}")
    print(f"top1_confidence: {summary['top1_confidence']:.6f}")
    print(f"top2_label_or_index: {summary['top2_label_or_index']}")
    print(f"top2_confidence: {summary['top2_confidence']:.6f}")
    print(f"margin_top1_top2: {summary['margin_top1_top2']:.6f}")
    print(f"final_decision: {summary['final_decision']}")
    print(f"reason: {summary['reason']}")
    print(f"expected_label: {correctness['expected_label']}")
    print(f"top1_matches_expected: {correctness['top1_matches_expected']}")
    print(f"final_matches_expected: {correctness['final_matches_expected']}")
    print(f"correctness_note: {correctness['correctness_note']}")
    print()

    print("[TOP-K]")
    for rank, item in enumerate(summary["top"], start=1):
        print(f"{rank}. {item['label']} {item['confidence']:.6f}")
    print()


def append_outputs(row: dict[str, Any], debug_record: dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "predictions.csv"
    jsonl_path = OUTPUT_DIR / "prediction_debug.jsonl"

    columns = [
        "timestamp",
        "input_path",
        "input_type",
        "expected_label",
        "top1_matches_expected",
        "final_matches_expected",
        "final_decision",
        "top1_label",
        "top1_confidence",
        "top2_label",
        "top2_confidence",
        "margin",
        "zero_ratio",
        "x_shape",
        "input_reliability",
    ]

    existing_rows: list[dict[str, Any]] = []
    write_header = True
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            existing_header = reader.fieldnames or []
            if existing_header == columns:
                write_header = False
            else:
                existing_rows = list(reader)

    if existing_rows:
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            for existing_row in existing_rows:
                writer.writerow({column: existing_row.get(column) for column in columns})
        write_header = False

    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if write_header:
            writer.writeheader()
        writer.writerow({column: row.get(column) for column in columns})

    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(debug_record, ensure_ascii=False) + "\n")


def run_one(
    input_path: str,
    args: argparse.Namespace,
    model: Any,
    label_map: dict[int, str] | None,
) -> int:
    try:
        x, debug_info = preprocess_input(
            input_path,
            sequence_length=args.sequence_length,
            window_mode=args.window_mode,
            single_frame_policy=args.single_frame_policy,
            recursive=args.recursive,
        )
    except (FileNotFoundError, PreprocessError, ValueError) as exc:
        print(f"[ERROR] 전처리 실패: {exc}")
        return 1

    print_debug_sections(args.model, model, debug_info)

    if args.dump_vector:
        print("[DUMP_VECTOR]")
        print(x[0, 0].tolist())
        print()

    if debug_info.get("has_nan") or debug_info.get("has_inf"):
        print("[ERROR] 모델 입력에 NaN 또는 Inf가 포함되어 있어 예측하지 않습니다.")
        return 1

    if not model_shape_matches(model.input_shape, x.shape):
        print("[ERROR] model input shape과 전처리 결과 shape이 일치하지 않습니다.")
        print(f"model expects: {model.input_shape}")
        print(f"preprocess gives: {x.shape}")
        return 1

    probs_batch = model.predict(x, verbose=0)
    if probs_batch.ndim != 2:
        print(f"[ERROR] 예상하지 못한 모델 출력 shape입니다: {probs_batch.shape}")
        return 1

    expected_label = args.expected_label or infer_expected_label_from_path(input_path)
    exit_code = 0

    for seq_index, probs in enumerate(probs_batch):
        summary = prediction_summary(
            probs,
            label_map=label_map,
            top_k=args.top_k,
            threshold=args.threshold,
            margin_threshold=args.margin_threshold,
        )
        if len(probs_batch) > 1:
            print(f"[SEQUENCE {seq_index + 1}/{len(probs_batch)}]")
        correctness = evaluate_correctness(summary, expected_label)
        print_prediction(summary, probs, correctness)

        if args.save_output:
            row = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "input_path": input_path,
                "input_type": debug_info.get("input_type"),
                "expected_label": expected_label,
                "top1_matches_expected": correctness["top1_matches_expected"],
                "final_matches_expected": correctness["final_matches_expected"],
                "final_decision": summary["final_decision"],
                "top1_label": summary["top1_label_or_index"],
                "top1_confidence": summary["top1_confidence"],
                "top2_label": summary["top2_label_or_index"],
                "top2_confidence": summary["top2_confidence"],
                "margin": summary["margin_top1_top2"],
                "zero_ratio": debug_info.get("zero_ratio"),
                "x_shape": debug_info.get("x_shape"),
                "input_reliability": debug_info.get("input_reliability"),
            }
            debug_record = {
                "row": row,
                "debug_info": debug_info,
                "prediction": summary,
                "correctness": correctness,
                "raw_probabilities": [float(v) for v in probs.tolist()],
            }
            append_outputs(row, debug_record)

    return exit_code


def main() -> int:
    np.set_printoptions(precision=6, suppress=False)
    args = parse_args()

    model = load_model(args.model)
    if model is None:
        return 1

    try:
        label_map = load_label_map(args.label_map)
    except Exception as exc:
        print(f"[ERROR] label_map 로드 실패: {exc}")
        return 1

    paths = iter_clip_dirs(args.input, recursive=args.recursive)
    final_code = 0
    for index, path in enumerate(paths, start=1):
        if len(paths) > 1:
            print(f"========== INPUT {index}/{len(paths)}: {path} ==========")
        code = run_one(str(path), args, model, label_map)
        final_code = max(final_code, code)

    if args.save_output:
        print(f"[SAVED] {OUTPUT_DIR / 'predictions.csv'}")
        print(f"[SAVED] {OUTPUT_DIR / 'prediction_debug.jsonl'}")
    return final_code


if __name__ == "__main__":
    sys.exit(main())

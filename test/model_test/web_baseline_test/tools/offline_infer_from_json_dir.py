from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from web_baseline_test.src.config import DEFAULT_MODEL_CONFIG_PATH, DEFAULT_MODEL_PATH
from web_baseline_test.src.feature_builder import FeatureBuilder
from web_baseline_test.src.inference_adapter import InferenceAdapter
from web_baseline_test.src.schema_inspector import load_json
from web_baseline_test.src.sequence_buffer import SequenceBuffer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-dir", required=True)
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--config", default=str(DEFAULT_MODEL_CONFIG_PATH))
    parser.add_argument("--window-size", type=int, default=30)
    args = parser.parse_args()

    adapter = InferenceAdapter(Path(args.model), Path(args.config))
    if not adapter.available:
        raise SystemExit(adapter.load_error)

    builder = FeatureBuilder(adapter.feature_fields)
    files = sorted(Path(args.json_dir).glob("*_keypoints.json"))
    if not files:
        raise SystemExit(f"No keypoint JSON files found: {args.json_dir}")

    features = [builder.build(load_json(path)).feature for path in files]
    buffer = SequenceBuffer(args.window_size)
    model_input = buffer.resized_segment(features)
    prediction = adapter.predict(model_input.astype(np.float32))
    print(f"input_shape: {prediction.input_shape}")
    print(f"predicted_label: {prediction.label}")
    print(f"confidence: {prediction.confidence:.4f}")
    print("top3:")
    for label, score in prediction.top3:
        print(f"  {label}: {score:.4f}")


if __name__ == "__main__":
    main()


from __future__ import annotations

import argparse
import io
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = SCRIPT_DIR.parent / "models" / "lstm_tuned_sign_model.keras"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Keras 모델 구조와 입출력 shape을 확인합니다.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Keras 모델 경로")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model_path = Path(args.model)

    print("[MODEL]")
    print(f"model_path: {model_path}")

    if not model_path.exists():
        print("[ERROR] 모델 파일을 찾을 수 없습니다.")
        print(f"expected path: {model_path}")
        return 1

    try:
        from tensorflow import keras
    except Exception as exc:  # pragma: no cover - environment dependent
        print("[ERROR] TensorFlow/Keras를 import하지 못했습니다.")
        print(str(exc))
        return 1

    try:
        model = keras.models.load_model(model_path)
    except Exception as exc:  # pragma: no cover - environment dependent
        print("[ERROR] 모델 로드에 실패했습니다. TensorFlow/Keras 버전 문제일 수 있습니다.")
        print(str(exc))
        return 1

    print(f"input_shape: {model.input_shape}")
    print(f"output_shape: {model.output_shape}")
    outputs = model.outputs if isinstance(model.outputs, list) else [model.outputs]
    print(f"number_of_outputs: {len(outputs)}")
    print()

    print("[SUMMARY]")
    stream = io.StringIO()
    model.summary(print_fn=lambda line: stream.write(line + "\n"))
    print(stream.getvalue())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

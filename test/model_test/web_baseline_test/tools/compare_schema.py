from __future__ import annotations

import argparse
from typing import Any

from web_baseline_test.src.schema_inspector import get_people_object, load_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--example", required=True)
    parser.add_argument("--generated", required=True)
    args = parser.parse_args()

    example = load_json(args.example)
    generated = load_json(args.generated)
    ok = compare(example, generated)
    raise SystemExit(0 if ok else 1)


def compare(example: dict[str, Any], generated: dict[str, Any]) -> bool:
    passed = True
    if list(example.keys()) == list(generated.keys()):
        print("[PASS] top-level keys match")
    else:
        print(f"[FAIL] top-level keys mismatch: example={list(example.keys())}, generated={list(generated.keys())}")
        passed = False

    example_people = get_people_object(example)
    generated_people = get_people_object(generated)

    for key, value in example_people.items():
        if not isinstance(value, list):
            continue
        if key not in generated_people:
            print(f"[FAIL] missing key: {key}")
            passed = False
            continue
        generated_value = generated_people[key]
        if not isinstance(generated_value, list):
            print(f"[FAIL] {key} is not a list in generated JSON")
            passed = False
            continue
        if len(value) == len(generated_value):
            print(f"[PASS] {key} length: {len(value)}")
        else:
            print(f"[FAIL] {key} length mismatch: example={len(value)}, generated={len(generated_value)}")
            passed = False

    return passed


if __name__ == "__main__":
    main()


from __future__ import annotations

import argparse

from web_baseline_test.src.schema_inspector import schema_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    args = parser.parse_args()
    print(schema_report(args.path))


if __name__ == "__main__":
    main()


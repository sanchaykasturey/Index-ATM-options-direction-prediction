from __future__ import annotations

import argparse
import json
from pathlib import Path

from feature_dataset_v2 import (
    CANONICAL_FEATURE_V2_DATASET_ROOT,
    verify_feature_dataset_v2,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify the V2 fractal state-feature dataset."
    )
    parser.add_argument(
        "--output-root",
        default=str(CANONICAL_FEATURE_V2_DATASET_ROOT),
        help="V2 feature dataset root to verify.",
    )
    parser.add_argument(
        "--expected-day-count",
        type=int,
        default=488,
        help="Expected number of trading-day folders in the dataset root.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    output_root = Path(args.output_root)
    report = verify_feature_dataset_v2(
        output_root=output_root,
        expected_day_count=args.expected_day_count,
    )
    print(json.dumps(report["summary"], indent=2))
    return 1 if report["issues"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

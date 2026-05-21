from __future__ import annotations

import argparse
from pathlib import Path

from feature_dataset import CANONICAL_INDICATOR_DATASET_ROOT
from feature_dataset_v2 import (
    CANONICAL_FEATURE_V2_DATASET_ROOT,
    LABEL_MODES,
    build_feature_dataset_v2,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the V2 fractal state-feature dataset from the corrected indicator dataset."
    )
    parser.add_argument(
        "--input-root",
        default=str(CANONICAL_INDICATOR_DATASET_ROOT),
        help="Corrected indicator dataset root containing YYYY-MM-DD folders.",
    )
    parser.add_argument(
        "--output-root",
        default=str(CANONICAL_FEATURE_V2_DATASET_ROOT),
        help="Processed output root for the V2 feature dataset.",
    )
    parser.add_argument(
        "--expected-day-count",
        type=int,
        default=488,
        help="Expected number of trading-day folders after the build completes.",
    )
    parser.add_argument(
        "--label-mode",
        choices=LABEL_MODES,
        default="fixed",
        help="V2 label mode. Use fixed for V2a, dynamic modes for V2b experiments.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    result = build_feature_dataset_v2(
        input_root=input_root,
        output_root=output_root,
        expected_day_count=args.expected_day_count,
        label_mode=args.label_mode,
    )
    summary = result["summary"]
    print(
        f"[DONE] Built V2 feature dataset with {summary['days']} days, "
        f"{summary['total_rows']} rows, {summary['total_columns']} columns "
        f"at {output_root}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

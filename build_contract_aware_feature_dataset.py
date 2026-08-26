from __future__ import annotations

import argparse
from pathlib import Path

from feature_dataset import CANONICAL_CONTRACT_BAR_ROOT, CANONICAL_INDICATOR_DATASET_ROOT
from feature_dataset_v2 import (
    CANONICAL_FEATURE_V3_CONTRACT_AWARE_DATASET_ROOT,
    LABEL_MODES,
    build_feature_dataset_v2,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the contract-aware V3 option feature dataset without training a model."
    )
    parser.add_argument(
        "--input-root",
        default=str(CANONICAL_INDICATOR_DATASET_ROOT),
        help="Indicator dataset containing YYYY-MM-DD folders.",
    )
    parser.add_argument(
        "--contract-bar-root",
        default=str(CANONICAL_CONTRACT_BAR_ROOT),
        help="Per-contract option bars and switch manifests.",
    )
    parser.add_argument(
        "--output-root",
        default=str(CANONICAL_FEATURE_V3_CONTRACT_AWARE_DATASET_ROOT),
        help="New V3 output directory; existing feature datasets are not overwritten by default.",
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
        help="Use fixed labels for V2a or a dynamic mode for V2b datasets.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = build_feature_dataset_v2(
        input_root=Path(args.input_root),
        output_root=Path(args.output_root),
        expected_day_count=args.expected_day_count,
        label_mode=args.label_mode,
        contract_bar_root=Path(args.contract_bar_root),
    )
    summary = result["summary"]
    print(
        f"[DONE] Built contract-aware dataset with {summary['days']} days, "
        f"{summary['total_rows']} rows, and no model training at {args.output_root}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

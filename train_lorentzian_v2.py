from __future__ import annotations

import argparse
from pathlib import Path

from feature_dataset_v2 import CANONICAL_V2_REPAIRED_DATASET_ROOT
from lorentzian_v2 import (
    CANONICAL_LC_V2_OUTPUT_ROOT,
    train_lorentzian_suite_v2,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the repaired V2 Lorentzian suite."
    )
    parser.add_argument(
        "--dataset-root",
        default=str(CANONICAL_V2_REPAIRED_DATASET_ROOT),
        help="Repaired V2 feature dataset root.",
    )
    parser.add_argument(
        "--output-root",
        default=str(CANONICAL_LC_V2_OUTPUT_ROOT),
        help="Root folder where repaired V2 training runs will be written.",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional explicit run id. Defaults to a UTC timestamp.",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--smoke",
        action="store_true",
        help="Run a reduced-scope repaired V2 pass for quick verification.",
    )
    mode_group.add_argument(
        "--full",
        action="store_true",
        help="Run the full repaired V2 suite. This is the default when --smoke is not set.",
    )
    parser.add_argument(
        "--smoke-days-per-split",
        type=int,
        default=2,
        help="Days per split to keep when --smoke is enabled.",
    )
    parser.add_argument(
        "--train-eval-rows",
        type=int,
        default=None,
        help="Optional cap on train walk-forward rows for diagnostics.",
    )
    parser.add_argument(
        "--query-batch-size",
        type=int,
        default=32,
        help="Query batch size for static distance evaluation.",
    )
    parser.add_argument(
        "--reference-chunk-size",
        type=int,
        default=512,
        help="Reference chunk size for exact distance evaluation.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Optional worker count for exact-distance evaluation. Defaults to auto for --full and 1 for --smoke.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    result = train_lorentzian_suite_v2(
        dataset_root=Path(args.dataset_root),
        output_root=Path(args.output_root),
        run_id=args.run_id,
        smoke=args.smoke,
        smoke_days_per_split=args.smoke_days_per_split,
        train_eval_rows=args.train_eval_rows,
        query_batch_size=args.query_batch_size,
        reference_chunk_size=args.reference_chunk_size,
        max_workers=args.max_workers,
    )
    run_root = result["run_root"]
    metrics = result["metrics"]
    print(
        f"[DONE] Wrote repaired V2 run at {run_root} "
        f"with {len(metrics.index)} metric rows"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

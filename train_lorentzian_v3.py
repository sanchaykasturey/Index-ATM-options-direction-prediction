from __future__ import annotations

import argparse
from pathlib import Path

from feature_dataset_v2 import CANONICAL_FEATURE_V3_CONTRACT_AWARE_DATASET_ROOT
from lorentzian_v2 import (
    EXPERIMENT_STAGE_CHOICES,
    PIPELINE_MODE_CHOICES,
    VOTE_RULE_CHOICES,
    train_lorentzian_suite_v2,
)

DEFAULT_OUTPUT_ROOT = Path("output_results")
DEFAULT_BENCHMARK_ROOT = DEFAULT_OUTPUT_ROOT / "v1-full-l4"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the V3 same-contract Lorentzian suite."
    )
    parser.add_argument(
        "--dataset-root",
        default=str(CANONICAL_FEATURE_V3_CONTRACT_AWARE_DATASET_ROOT),
        help="Frozen V3 same-contract feature dataset root.",
    )
    parser.add_argument(
        "--output-root",
        default=str(DEFAULT_OUTPUT_ROOT),
        help="Root folder where V3 training runs will be written.",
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
        help="Run a reduced-scope training/evaluation pass for cloud verification.",
    )
    mode_group.add_argument(
        "--full",
        action="store_true",
        help="Run the full V3 training/evaluation suite. This is the default.",
    )
    parser.add_argument("--smoke-days-per-split", type=int, default=5)
    parser.add_argument("--train-eval-rows", type=int, default=10000)
    parser.add_argument("--query-batch-size", type=int, default=None)
    parser.add_argument("--reference-chunk-size", type=int, default=None)
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument(
        "--distance-device",
        choices=("cpu", "cuda", "auto"),
        default="cuda",
        help="CUDA is required by default; use --allow-cpu only for diagnostics.",
    )
    parser.add_argument(
        "--gpu-profile",
        choices=("t4", "l4", "l40s", "custom"),
        default="l4",
        help="L4 is the recommended Lightning AI Studio profile.",
    )
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--with-baselines", action="store_true")
    parser.add_argument("--with-ablations", action="store_true")
    parser.add_argument("--experiment-stage", choices=EXPERIMENT_STAGE_CHOICES, default="auto")
    parser.add_argument("--pipeline-mode", choices=PIPELINE_MODE_CHOICES, default="auto")
    parser.add_argument("--model-families", default=None)
    parser.add_argument("--feature-bundles", default=None)
    parser.add_argument("--vote-rule", choices=VOTE_RULE_CHOICES, default="auto")
    parser.add_argument("--use-idx-stack", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    model_families = (
        tuple(part.strip() for part in str(args.model_families).split(",") if part.strip())
        if args.model_families
        else None
    )
    feature_bundles = (
        tuple(part.strip() for part in str(args.feature_bundles).split(",") if part.strip())
        if args.feature_bundles
        else None
    )
    result = train_lorentzian_suite_v2(
        dataset_root=Path(args.dataset_root),
        output_root=Path(args.output_root),
        benchmark_run_root=DEFAULT_BENCHMARK_ROOT,
        run_id=args.run_id,
        smoke=args.smoke,
        smoke_days_per_split=args.smoke_days_per_split,
        train_eval_rows=args.train_eval_rows,
        query_batch_size=args.query_batch_size,
        reference_chunk_size=args.reference_chunk_size,
        max_workers=args.max_workers,
        distance_device=args.distance_device,
        gpu_profile=args.gpu_profile,
        require_gpu=not args.allow_cpu,
        include_baselines=args.with_baselines,
        include_ablations=args.with_ablations,
        experiment_stage=args.experiment_stage,
        pipeline_mode=args.pipeline_mode,
        model_families=model_families,
        feature_bundles=feature_bundles,
        vote_rule=args.vote_rule,
        use_idx_stack=args.use_idx_stack,
    )
    print(f"[DONE] Wrote V3 run at {result['run_root']} with {len(result['metrics'].index)} metric rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

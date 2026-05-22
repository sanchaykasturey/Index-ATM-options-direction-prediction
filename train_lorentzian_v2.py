from __future__ import annotations

import argparse
from pathlib import Path

from feature_dataset_v2 import CANONICAL_FEATURE_V2_DATASET_ROOT
from lorentzian_v2 import (
    CANONICAL_LC_V2_OUTPUT_ROOT,
    DEFAULT_V1_BENCHMARK_RUN_ROOT,
    EXPERIMENT_STAGE_CHOICES,
    PIPELINE_MODE_CHOICES,
    VOTE_RULE_CHOICES,
    train_lorentzian_suite_v2,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the V2 Lorentzian-Mandelbrot classification suite."
    )
    parser.add_argument(
        "--dataset-root",
        default=str(CANONICAL_FEATURE_V2_DATASET_ROOT),
        help="Frozen V2 fractal feature dataset root.",
    )
    parser.add_argument(
        "--output-root",
        default=str(CANONICAL_LC_V2_OUTPUT_ROOT),
        help="Root folder where V2 training runs will be written.",
    )
    parser.add_argument(
        "--benchmark-run-root",
        default=str(DEFAULT_V1_BENCHMARK_RUN_ROOT),
        help="Frozen V1 benchmark run used for held-out V1 vs V2 comparison.",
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
        help="Run a reduced-scope training/evaluation pass for quick verification.",
    )
    mode_group.add_argument(
        "--full",
        action="store_true",
        help="Run the full V2 training/evaluation suite. This is the default when --smoke is not set.",
    )
    parser.add_argument(
        "--smoke-days-per-split",
        type=int,
        default=5,
        help="Days per split to keep when --smoke is enabled.",
    )
    parser.add_argument(
        "--train-eval-rows",
        type=int,
        default=10000,
        help="Optional cap on train walk-forward rows for diagnostics. Defaults to 10000 for cloud GPU efficiency.",
    )
    parser.add_argument(
        "--query-batch-size",
        type=int,
        default=None,
        help="Query batch size for exact distance evaluation. Defaults come from --gpu-profile.",
    )
    parser.add_argument(
        "--reference-chunk-size",
        type=int,
        default=None,
        help="Reference chunk size for exact distance evaluation. Defaults come from --gpu-profile.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Optional worker count for exact-distance evaluation. Defaults to auto for --full and 1 for --smoke.",
    )
    parser.add_argument(
        "--distance-device",
        choices=("cpu", "cuda", "auto"),
        default="cuda",
        help="Distance backend for exact kNN evaluation. Defaults to cuda for V2 cloud training.",
    )
    parser.add_argument(
        "--gpu-profile",
        choices=("t4", "l4", "l40s", "custom"),
        default="l4",
        help="GPU batch preset. L4 is tuned for a 24GB Lightning AI Studio instance.",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow CPU fallback. By default, V2 cloud training requires CUDA.",
    )
    parser.add_argument(
        "--with-baselines",
        action="store_true",
        help="Also run CPU-side majority/persistence/logistic baselines. Disabled by default for cloud full training.",
    )
    parser.add_argument(
        "--with-ablations",
        action="store_true",
        help="Also run V2 feature ablations. Disabled by default for cloud full training.",
    )
    parser.add_argument(
        "--experiment-stage",
        choices=EXPERIMENT_STAGE_CHOICES,
        default="auto",
        help="Pipeline stage to run: V2a=fixed labels/no regime penalty, V2b=dynamic labels/no regime penalty, V2c=dynamic labels with regime-aware search. Auto selects from dataset label_mode.",
    )
    parser.add_argument(
        "--pipeline-mode",
        choices=PIPELINE_MODE_CHOICES,
        default="auto",
        help="Execution path to use. Auto keeps legacy V2a behavior unless recovery controls or V2b/V2c staging are requested.",
    )
    parser.add_argument(
        "--model-families",
        default=None,
        help="Comma-separated recovery model families to evaluate, for example lorentzian_knn,manhattan_knn,sklearn_knn_manhattan,hgb,rf.",
    )
    parser.add_argument(
        "--feature-bundles",
        default=None,
        help="Comma-separated recovery feature bundles to evaluate, for example compact_cross_rel_v1,compact_fractal_v1,compact_hybrid_v1,stacked_hybrid_v1,full_v2_default.",
    )
    parser.add_argument(
        "--vote-rule",
        choices=VOTE_RULE_CHOICES,
        default="auto",
        help="Neighbor voting rule. Auto keeps legacy signed-sum in legacy mode and switches to true class voting in recovery mode.",
    )
    parser.add_argument(
        "--use-idx-stack",
        action="store_true",
        help="Enable leakage-safe auxiliary idx_label stacking for recovery bundles.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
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
        benchmark_run_root=Path(args.benchmark_run_root),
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
    run_root = result["run_root"]
    metrics = result["metrics"]
    print(
        f"[DONE] Wrote Lorentzian V2 run at {run_root} "
        f"with {len(metrics.index)} metric rows"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
Fast verification of saved Lorentzian V1 models on a subset of unseen test data.
Runs inference on a small random sample to prove saved models reproduce training-run outputs,
then reports full test-set metrics from existing artifacts.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from lorentzian_v1 import (
    _load_model_artifact,
    _static_distance_predictions,
    CANONICAL_FEATURE_DATASET_ROOT,
)


def _load_test_rows_for_target(dataset_root: Path, target: str, feature_columns: list[str]) -> pd.DataFrame:
    from feature_dataset import _split_for_date
    from datetime import date

    day_dirs = sorted(
        d for d in dataset_root.iterdir() if d.is_dir() and d.name[:4].isdigit()
    )
    test_frames = []
    for day_dir in day_dirs:
        if _split_for_date(date.fromisoformat(day_dir.name)) != "test":
            continue
        df = pd.read_csv(day_dir / "features.csv", parse_dates=["DateTime"], dtype={"trade_date": str})
        test_frames.append(df)
    combined = pd.concat(test_frames, ignore_index=True)
    label_col = {"call": "call_label", "put": "put_label"}[target]
    combined = combined.rename(columns={label_col: "y_true"})
    # Keep only rows with valid labels (same filter used during training)
    combined = combined[combined["y_true"].notna()].reset_index(drop=True)
    return combined


def verify_saved_models(
    run_root: Path,
    distance_device: str,
    sample_size: int = 200,
    seed: int = 42,
) -> int:
    dataset_root = CANONICAL_FEATURE_DATASET_ROOT
    if not dataset_root.exists():
        dataset_root = Path("data/processed/atm-options-state-features-v1")

    print(f"Run: {run_root}")
    print(f"Dataset: {dataset_root}")
    print(f"Distance device: {distance_device}")
    print(f"Sample size: {sample_size} rows per target")
    print()

    all_ok = True

    for target in ("call", "put"):
        model_filename = {"call": "model_call.joblib", "put": "model_put.joblib"}[target]
        model_path = run_root / model_filename
        print(f"{'=' * 50}")
        print(f"Target: {target.upper()}")
        print(f"{'=' * 50}")

        # 1. Load model
        model = _load_model_artifact(model_path)
        config = model["selected_config"]
        feature_columns = model["feature_columns"]
        ref_matrix = model["reference_matrix"]
        ref_labels = model["reference_labels"].astype(np.int64)

        print(f"Model loaded: k={config['k']}, vote_threshold={config['vote_threshold']}, "
              f"spacing={config['candidate_spacing']}, distance_mode={config.get('distance_mode', 'lorentzian')}")
        print(f"Reference matrix shape: {ref_matrix.shape}")
        print(f"Feature columns count: {len(feature_columns)}")
        neg1_count = int((ref_labels == -1).sum())
        zero_count = int((ref_labels == 0).sum())
        pos1_count = int((ref_labels == 1).sum())
        print(f"Reference labels distribution: -1={neg1_count}, 0={zero_count}, +1={pos1_count}")

        # 2. Load test rows that have valid predictions
        print("Loading test split rows with valid labels...")
        test_frame = _load_test_rows_for_target(dataset_root, target, feature_columns)
        print(f"Valid test rows: {len(test_frame)}")

        # 3. Load stored predictions to know the exact intersection
        pred_file = run_root / "predictions_test_primary.csv"
        stored = pd.read_csv(pred_file, parse_dates=["DateTime"], dtype={"trade_date": str})
        stored_model = stored[
            (stored["target"] == target) & (stored["model"] == "lorentzian_knn")
        ].copy()

        # Intersection: test rows that also appear in stored predictions
        valid_datetimes = set(stored_model["DateTime"])
        test_frame = test_frame[test_frame["DateTime"].isin(valid_datetimes)].reset_index(drop=True)
        print(f"Rows with stored predictions: {len(test_frame)}")

        # 4. Sample for fast inference verification
        random.seed(seed)
        sample_indices = sorted(random.sample(range(len(test_frame)), min(sample_size, len(test_frame))))
        sample_frame = test_frame.iloc[sample_indices].reset_index(drop=True)

        # 5. Run inference on sample
        X_test = sample_frame[feature_columns].to_numpy(dtype=np.float32)
        print(f"Running inference on {len(sample_frame)} sample rows...")
        t0 = time.perf_counter()
        y_pred_new, score_new = _static_distance_predictions(
            ref_matrix,
            ref_labels,
            X_test,
            k=config["k"],
            vote_threshold=config["vote_threshold"],
            candidate_spacing=config["candidate_spacing"],
            mode=config.get("distance_mode", "lorentzian"),
            query_batch_size=8,
            reference_chunk_size=512,
            max_workers=4,
            distance_device=distance_device,
        )
        elapsed = time.perf_counter() - t0
        print(f"Inference done in {elapsed:.2f}s")
        print(f"  Non-neutral predictions: {(y_pred_new != 0).sum()}/{len(y_pred_new)} "
              f"({(y_pred_new != 0).mean():.1%})")

        # 6. Compare against stored predictions for the same rows
        match = pd.merge(
            sample_frame[["DateTime"]],
            stored_model,
            on="DateTime",
            how="left",
        )

        if match["y_pred"].isna().any():
            missing = match["y_pred"].isna().sum()
            print(f"WARNING: {missing} sample rows not found in stored predictions")
            all_ok = False
            continue

        y_pred_stored = match["y_pred"].to_numpy(dtype=np.float64)
        score_stored = match["score"].to_numpy(dtype=np.float64)

        pred_equal = np.allclose(y_pred_new, y_pred_stored, equal_nan=True)
        score_equal = np.allclose(score_new, score_stored, equal_nan=True)

        print(f"  y_pred match: {'PASS' if pred_equal else 'FAIL'}")
        print(f"  score match: {'PASS' if score_equal else 'FAIL'}")

        if not pred_equal:
            mismatches = (y_pred_new != y_pred_stored).sum()
            print(f"  Mismatched predictions: {mismatches}")
            all_ok = False

        if not score_equal:
            diff = np.abs(score_new - score_stored)
            max_diff = diff.max()
            print(f"  Max score difference: {max_diff:.6f}")
            # Small floating-point differences are expected across devices; check tolerance
            if max_diff > 1e-5:
                all_ok = False

        # 7. Report full test-set metrics from artifacts
        metrics_file = run_root / "metrics.csv"
        if metrics_file.exists():
            metrics = pd.read_csv(metrics_file, low_memory=False)
            subset = metrics[
                (metrics["stage"] == "test_primary")
                & (metrics["target"] == target)
                & (metrics["model"] == "lorentzian_knn")
                & (metrics["feature_set"] == config["feature_set"])
                & metrics["metric_name"].isin(
                    ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "mcc", "cohen_kappa", "non_neutral_prediction_rate"]
                )
            ]
            print(f"\nFull test_primary metrics (from training artifacts):")
            for _, row in subset.iterrows():
                print(f"  {row['metric_name']}: {row['metric_value']:.6f}")

            # Per-class precision/recall/f1
            class_metrics = metrics[
                (metrics["stage"] == "test_primary")
                & (metrics["target"] == target)
                & (metrics["model"] == "lorentzian_knn")
                & (metrics["feature_set"] == config["feature_set"])
                & metrics["metric_name"].str.startswith("class_")
            ]
            print(f"\nPer-class test_primary metrics:")
            for _, row in class_metrics.iterrows():
                print(f"  {row['metric_name']}: {row['metric_value']:.4f}")

    # 8. Summary comparison vs baselines (using metrics loaded inside loop if available)
    metrics_file = run_root / "metrics.csv"
    if metrics_file.exists():
        metrics = pd.read_csv(metrics_file, low_memory=False)
        print("\n" + "=" * 50)
        print("Headline Comparison: test_primary macro_f1")
        print("=" * 50)
        for target in ("call", "put"):
            baseline_metrics = metrics[
                (metrics["stage"] == "test_primary")
                & (metrics["target"] == target)
                & (metrics["metric_name"] == "macro_f1")
            ]
            print(f"\n{target.upper()}:")
            for _, row in baseline_metrics.iterrows():
                print(f"  {row['model']}: {row['metric_value']:.4f}")

    # 9. Final verdict
    print(f"\n{'=' * 50}")
    if all_ok:
        print("VERDICT: SAVED MODEL VERIFICATION PASSED")
        print("The loaded models produce predictions identical to training run artifacts.")
    else:
        print("VERDICT: SAVED MODEL VERIFICATION FAILED")
    print(f"{'=' * 50}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    result = verify_saved_models(
        run_root=Path("output_results/v1-full-l4"),
        distance_device="cpu",
        sample_size=200,
        seed=42,
    )
    raise SystemExit(result)

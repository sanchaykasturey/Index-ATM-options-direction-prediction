"""
Verify saved Lorentzian V1 models produce identical predictions to training run artifacts.

Loads model_call.joblib and model_put.joblib, runs inference on the test split,
and compares against predictions_test_primary.csv from the same run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from lorentzian_v1 import (
    _load_model_artifact,
    _static_distance_predictions,
    _prepare_target_frame,
    _vote_from_neighbor_labels,
    _static_topk_neighbors,
)

INSTRUMENTS = ["idx", "call", "put"]


def load_model_and_predict(
    model_path: Path,
    dataset_root: Path,
    target: str,
    *,
    query_batch_size: int = 32,
    reference_chunk_size: int = 512,
    max_workers: int = 1,
    distance_device: str = "cpu",
) -> pd.DataFrame:
    model = _load_model_artifact(model_path)
    config = model["selected_config"]
    feature_columns = model["feature_columns"]
    reference_matrix = model["reference_matrix"]
    reference_labels = model["reference_labels"].astype(np.int64)

    print(f"  [{target}] k={config['k']} vote_threshold={config['vote_threshold']} "
          f"spacing={config['candidate_spacing']} "
          f"reference_matrix={reference_matrix.shape}")

    frame = _load_test_frame(dataset_root, feature_columns, target)
    if frame.empty:
        raise RuntimeError(f"No test rows found for target={target}")

    X_test = frame[feature_columns].to_numpy(dtype=np.float32)

    y_pred, score = _static_distance_predictions(
        reference_matrix,
        reference_labels,
        X_test,
        k=config["k"],
        vote_threshold=config["vote_threshold"],
        candidate_spacing=config["candidate_spacing"],
        mode="lorentzian",
        query_batch_size=query_batch_size,
        reference_chunk_size=reference_chunk_size,
        max_workers=max_workers,
        distance_device=distance_device,
    )

    result = pd.DataFrame(
        {
            "DateTime": frame["DateTime"].values,
            "trade_date": frame["trade_date"].values,
            "minute_index": frame["minute_index"].values,
            "y_pred": y_pred,
            "score": score,
            "target": target,
        }
    )
    return result


def _load_test_frame(
    dataset_root: Path,
    feature_columns: list[str],
    target: str,
) -> pd.DataFrame:
    from feature_dataset import _split_for_date
    from datetime import date

    day_dirs = sorted(
        d for d in (dataset_root).iterdir()
        if d.is_dir() and d.name[:4].isdigit()
    )

    frames = []
    for day_dir in day_dirs:
        if _split_for_date(date.fromisoformat(day_dir.name)) != "test":
            continue
        day_frame = pd.read_csv(
            day_dir / "features.csv",
            parse_dates=["DateTime"],
            dtype={"trade_date": str},
        )
        frames.append(day_frame)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)

    label_col = {"call": "call_label", "put": "put_label"}[target]
    combined = combined.rename(columns={label_col: "y_true"})

    return combined


def verify_predictions(
    run_root: Path,
    distance_device: str,
    query_batch_size: int,
    reference_chunk_size: int,
    max_workers: int,
) -> int:
    import time

    t_total = time.perf_counter()
    run_config_path = run_root / "run_config.json"
    if not run_config_path.exists():
        print(f"ERROR: run_config.json not found at {run_config_path}")
        return 1

    config = json.loads(run_config_path.read_text(encoding="utf-8"))
    dataset_root = Path(config["dataset_root"])

    print(f"Run: {run_root}")
    print(f"Dataset: {dataset_root}")
    print(f"Distance device: {distance_device}, workers: {max_workers}")
    print()

    all_issues = []
    for target in ("call", "put"):
        model_filename = {"call": "model_call.joblib", "put": "model_put.joblib"}[target]
        model_path = run_root / model_filename
        if not model_path.exists():
            print(f"ERROR: {model_path} not found")
            return 1

        print(f"Loading {model_filename}...")
        t_model = time.perf_counter()

        new_preds = load_model_and_predict(
            model_path,
            dataset_root,
            target,
            query_batch_size=query_batch_size,
            reference_chunk_size=reference_chunk_size,
            max_workers=max_workers,
            distance_device=distance_device,
        )

        print(f"  inference done ({time.perf_counter() - t_model:.1f}s)")
        print(f"  predicted {len(new_preds)} rows, "
              f"non-neutral rate: {(new_preds['y_pred'] != 0).mean():.3f}")

        artifact_path = run_root / "predictions_test_primary.csv"
        if not artifact_path.exists():
            print(f"  WARNING: {artifact_path} not found, cannot compare")
            continue

        original = pd.read_csv(artifact_path, parse_dates=["DateTime"], dtype={"trade_date": str})
        original_target = original[original["target"] == target].copy()

        if len(original_target) != len(new_preds):
            issue = (f"[{target}] Row count mismatch: "
                     f"artifact={len(original_target)}, new={len(new_preds)}")
            print(f"  {issue}")
            all_issues.append(issue)
            continue

        original_target = original_target.sort_values("DateTime").reset_index(drop=True)
        new_preds = new_preds.sort_values("DateTime").reset_index(drop=True)

        if not original_target["DateTime"].equals(new_preds["DateTime"]):
            issue = f"[{target}] DateTime mismatch"
            print(f"  {issue}")
            all_issues.append(issue)
            continue

        y_pred_match = np.allclose(
            original_target["y_pred"].to_numpy(dtype=np.float64),
            new_preds["y_pred"].to_numpy(dtype=np.float64),
            equal_nan=True,
        )
        score_match = np.allclose(
            original_target["score"].to_numpy(dtype=np.float64),
            new_preds["score"].to_numpy(dtype=np.float64),
            equal_nan=True,
        )

        print(f"  y_pred match: {y_pred_match}")
        print(f"  score match: {score_match}")

        if not y_pred_match:
            mismatches = (original_target["y_pred"].to_numpy(dtype=np.float64)
                          != new_preds["y_pred"].to_numpy(dtype=np.float64)).sum()
            issue = f"[{target}] y_pred mismatch: {mismatches} rows differ"
            print(f"  {issue}")
            all_issues.append(issue)

        if not score_match:
            diff_mask = ~np.isclose(
                original_target["score"].to_numpy(dtype=np.float64),
                new_preds["score"].to_numpy(dtype=np.float64),
                equal_nan=True,
            )
            issue = f"[{target}] score mismatch: {diff_mask.sum()} rows differ"
            print(f"  {issue}")
            all_issues.append(issue)

        # Verify chosen model config matches selected_models.json
        model = _load_model_artifact(model_path)
        selected_path = run_root / "selected_models.json"
        if selected_path.exists():
            selected = json.loads(selected_path.read_text(encoding="utf-8"))
            cfg = model["selected_config"]
            sel = selected[target]
            for param in ("k", "vote_threshold", "candidate_spacing", "feature_set"):
                if cfg.get(param) != sel.get(param):
                    issue = f"[{target}] {param} mismatch: model={cfg.get(param)}, selected={sel.get(param)}"
                    print(f"  {issue}")
                    all_issues.append(issue)

    print()
    if all_issues:
        print(f"{len(all_issues)} ISSUES FOUND:")
        for issue in all_issues:
            print(f"  - {issue}")
        return 1
    else:
        print(f"SUCCESS: Predictions match training run artifacts")
        print(f"Total time: {time.perf_counter() - t_total:.1f}s")
        return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify saved model predictions against training run artifacts."
    )
    parser.add_argument(
        "run_root",
        help="Training run folder containing model_*.joblib and predictions_*.csv",
    )
    parser.add_argument(
        "--distance-device",
        choices=("cpu", "cuda", "auto"),
        default="cpu",
        help="Distance backend for kNN inference.",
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
        default=4,
        help="Worker count for parallel distance evaluation.",
    )
    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    result = verify_predictions(
        run_root=Path(args.run_root),
        distance_device=args.distance_device,
        query_batch_size=args.query_batch_size,
        reference_chunk_size=args.reference_chunk_size,
        max_workers=args.max_workers,
    )
    raise SystemExit(result)

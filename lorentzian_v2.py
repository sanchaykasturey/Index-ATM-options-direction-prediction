from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from feature_dataset_v2 import (
    CANONICAL_V2_REPAIRED_DATASET_ROOT,
    DYNAMIC_LABEL_PERCENTILE,
    DatasetBundleV2,
    load_repaired_feature_dataset,
)
from lorentzian_v1 import (
    CONFUSION_MATRICES_DIRNAME,
    CONFUSION_MATRIX_FILENAME,
    FREEZE_REPORT_FILENAME,
    METRICS_FILENAME,
    METRICS_TEST_FILENAME,
    METRICS_TRAIN_FILENAME,
    METRICS_VALIDATION_FILENAME,
    MODEL_CALL_FILENAME,
    MODEL_PUT_FILENAME,
    PREDICTIONS_FILENAME,
    PREDICTIONS_TEST_PRIMARY_FILENAME,
    PREDICTIONS_TEST_TRAIN_ONLY_FILENAME,
    PREDICTIONS_TRAIN_FILENAME,
    PREDICTIONS_VALIDATION_FILENAME,
    RETURN_DIAGNOSTICS_FILENAME,
    RUN_CONFIG_FILENAME,
    RUN_SUMMARY_FILENAME,
    SEGMENT_DIAGNOSTICS_FILENAME,
    SELECTED_MODELS_FILENAME,
    TRAINING_VERIFICATION_FILENAME,
    VALIDATION_GRID_FILENAME,
    _append_generalization_gap_metrics,
    _default_training_workers,
    _dump_model_artifact,
    _load_model_artifact,
    _metric_value,
    _metrics_to_frame,
    _prediction_frame,
    _resolve_max_workers,
    _sanitize_filename_part,
    _smoke_subset,
    _update_topk,
    _write_stage_sliced_artifacts,
    compute_classification_metrics,
)

CANONICAL_LC_V2_OUTPUT_ROOT = (
    Path("data") / "processed" / "atm-options-lorentzian-v2-repaired"
)

TARGETS = ("call", "put")
SPLIT_ORDER = ("train", "validation", "test")
WEIGHT_PRESETS: dict[str, dict[str, float]] = {
    "uniform": {},
    "multiscale_focus": {
        "multiscale": 1.25,
        "acf_cluster": 1.10,
        "cross_instability": 1.10,
        "calendar": 0.50,
        "formal_fractal": 0.50,
        "legacy_roughness": 0.40,
        "repaired_roughness": 0.75,
        "regime": 0.85,
    },
    "stability_focus": {
        "multiscale": 1.15,
        "acf_cluster": 1.20,
        "cross_instability": 1.20,
        "calendar": 0.50,
        "formal_fractal": 0.35,
        "legacy_roughness": 0.30,
        "repaired_roughness": 0.60,
        "regime": 1.00,
    },
}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _feature_set_columns(bundle: DatasetBundleV2, feature_set_name: str) -> list[str]:
    pruning = bundle.manifest["feature_set_pruning"][feature_set_name]
    return list(pruning["pruned_columns"])


def _label_column_name(target: str, label_mode: str) -> str:
    if label_mode == "fixed":
        return f"{target}_label_fixed"
    if label_mode in ("dynamic_dte_time", "dynamic_rv", "dynamic_combined"):
        return f"{target}_label_{label_mode}"
    raise ValueError(f"Unsupported label_mode: {label_mode}")


def _tau_column_name(target: str, label_mode: str) -> str | None:
    if label_mode == "fixed":
        return None
    if label_mode in ("dynamic_dte_time", "dynamic_rv", "dynamic_combined"):
        return f"{target}_tau_{label_mode}"
    raise ValueError(f"Unsupported label_mode: {label_mode}")


def _fixed_tau(bundle: DatasetBundleV2, target: str) -> float:
    mapping = bundle.manifest["fixed_labeling"]
    key = f"tau_{target}_fixed"
    if key not in mapping:
        raise KeyError(f"Missing fixed tau for target {target}")
    return float(mapping[key])


def _prepare_target_frame_v2(
    frame: pd.DataFrame,
    *,
    feature_columns: list[str],
    regime_columns: list[str],
    target: str,
    label_mode: str,
    bundle: DatasetBundleV2,
) -> pd.DataFrame:
    label_column = _label_column_name(target, label_mode)
    tau_column = _tau_column_name(target, label_mode)
    next_ret_column = f"{target}_next_ret"
    unique_feature_columns = list(dict.fromkeys(feature_columns))
    unique_regime_columns = [
        column for column in dict.fromkeys(regime_columns) if column not in set(unique_feature_columns)
    ]
    required = [
        "DateTime",
        "trade_date",
        "minute_index",
        "split",
        "dte_numeric",
        "weekday_numeric",
        next_ret_column,
        label_column,
        *unique_feature_columns,
        *unique_regime_columns,
    ]
    if tau_column is not None:
        required.append(tau_column)
    work = frame.loc[:, required].copy()
    work = work.loc[work[label_column].notna()].reset_index(drop=True)
    work = work.rename(
        columns={
            label_column: "y_true",
            next_ret_column: "next_ret",
        }
    )
    if tau_column is None:
        work["tau_active"] = _fixed_tau(bundle, target)
    else:
        work["tau_active"] = pd.to_numeric(work[tau_column], errors="coerce")
    for column in [*unique_feature_columns, *unique_regime_columns]:
        work[column] = pd.to_numeric(work[column], errors="coerce").fillna(0.0)
    work["y_true"] = work["y_true"].astype(int)
    return work


def _apply_clip_thresholds(frame: pd.DataFrame, clip_thresholds: dict[str, Any]) -> pd.DataFrame:
    work = frame.copy()
    for column, payload in clip_thresholds.items():
        if column not in work.columns:
            continue
        work[column] = pd.to_numeric(work[column], errors="coerce").clip(
            lower=float(payload["lower"]),
            upper=float(payload["upper"]),
        )
    return work


def _feature_family_indices(
    feature_columns: list[str],
    family_map: dict[str, str],
) -> dict[str, np.ndarray]:
    groups: dict[str, list[int]] = {}
    for index, column in enumerate(feature_columns):
        family = family_map.get(column, "texture_core")
        groups.setdefault(family, []).append(index)
    return {
        family: np.asarray(indices, dtype=np.int64)
        for family, indices in groups.items()
    }


def _resolved_family_weights(
    feature_groups: dict[str, np.ndarray],
    preset_name: str,
) -> dict[str, float]:
    preset = WEIGHT_PRESETS.get(preset_name, {})
    return {
        family: float(preset.get(family, 1.0))
        for family in feature_groups
    }


def _distance_chunk_v2(
    query_chunk: np.ndarray,
    reference_chunk: np.ndarray,
    *,
    distance_mode: str,
    distance_variant: str,
    feature_groups: dict[str, np.ndarray],
    family_weights: dict[str, float],
    query_regime_chunk: np.ndarray | None,
    reference_regime_chunk: np.ndarray | None,
    regime_lambda: float,
) -> np.ndarray:
    delta = np.abs(
        query_chunk[:, np.newaxis, :] - reference_chunk[np.newaxis, :, :]
    ).astype(np.float32, copy=False)

    if distance_variant == "plain":
        if distance_mode == "lorentzian":
            base_distance = np.log1p(delta).sum(axis=2, dtype=np.float64)
        elif distance_mode == "manhattan":
            base_distance = delta.sum(axis=2, dtype=np.float64)
        else:
            raise ValueError(f"Unsupported distance_mode: {distance_mode}")
    else:
        base_distance = np.zeros((query_chunk.shape[0], reference_chunk.shape[0]), dtype=np.float64)
        for family, indices in feature_groups.items():
            group_delta = delta[:, :, indices]
            if distance_mode == "lorentzian":
                transformed = np.log1p(group_delta)
            elif distance_mode == "manhattan":
                transformed = group_delta
            else:
                raise ValueError(f"Unsupported distance_mode: {distance_mode}")
            base_distance += family_weights.get(family, 1.0) * transformed.mean(
                axis=2,
                dtype=np.float64,
            )

    if (
        regime_lambda > 0.0
        and query_regime_chunk is not None
        and reference_regime_chunk is not None
        and query_regime_chunk.shape[1] > 0
    ):
        regime_delta = np.abs(
            query_regime_chunk[:, np.newaxis, :] - reference_regime_chunk[np.newaxis, :, :]
        ).astype(np.float32, copy=False)
        base_distance += float(regime_lambda) * regime_delta.mean(axis=2, dtype=np.float64)

    return base_distance


def _batched_topk_neighbors_v2(
    query_matrix: np.ndarray,
    reference_matrix: np.ndarray,
    reference_indices: np.ndarray,
    *,
    max_k: int,
    distance_mode: str,
    distance_variant: str,
    feature_groups: dict[str, np.ndarray],
    family_weights: dict[str, float],
    query_batch_size: int,
    reference_chunk_size: int,
    query_regime_matrix: np.ndarray | None = None,
    reference_regime_matrix: np.ndarray | None = None,
    regime_lambda: float = 0.0,
    max_workers: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    if reference_matrix.shape[0] == 0:
        return (
            np.full((query_matrix.shape[0], 0), -1, dtype=np.int64),
            np.full((query_matrix.shape[0], 0), np.nan, dtype=np.float64),
        )

    max_workers = _resolve_max_workers(max_workers)
    all_indices = np.full((query_matrix.shape[0], max_k), -1, dtype=np.int64)
    all_distances = np.full((query_matrix.shape[0], max_k), np.inf, dtype=np.float64)
    effective_k = min(max_k, reference_matrix.shape[0])

    query_ranges = [
        (start, min(start + query_batch_size, query_matrix.shape[0]))
        for start in range(0, query_matrix.shape[0], query_batch_size)
    ]

    def process_query_range(query_range: tuple[int, int]) -> tuple[int, int, np.ndarray, np.ndarray]:
        query_start, query_end = query_range
        query_chunk = query_matrix[query_start:query_end]
        query_regime_chunk = None
        if query_regime_matrix is not None:
            query_regime_chunk = query_regime_matrix[query_start:query_end]
        best_distances = np.full((query_chunk.shape[0], effective_k), np.inf, dtype=np.float64)
        best_indices = np.full((query_chunk.shape[0], effective_k), -1, dtype=np.int64)

        for reference_start in range(0, reference_matrix.shape[0], reference_chunk_size):
            reference_end = min(reference_start + reference_chunk_size, reference_matrix.shape[0])
            reference_chunk = reference_matrix[reference_start:reference_end]
            reference_regime_chunk = None
            if reference_regime_matrix is not None:
                reference_regime_chunk = reference_regime_matrix[reference_start:reference_end]
            chunk_distances = _distance_chunk_v2(
                query_chunk,
                reference_chunk,
                distance_mode=distance_mode,
                distance_variant=distance_variant,
                feature_groups=feature_groups,
                family_weights=family_weights,
                query_regime_chunk=query_regime_chunk,
                reference_regime_chunk=reference_regime_chunk,
                regime_lambda=regime_lambda,
            )
            chunk_indices = np.broadcast_to(
                reference_indices[reference_start:reference_end],
                chunk_distances.shape,
            )
            best_distances, best_indices = _update_topk(
                best_distances,
                best_indices,
                chunk_distances,
                chunk_indices,
                effective_k,
            )
        return query_start, query_end, best_indices, best_distances

    if max_workers == 1 or len(query_ranges) <= 1:
        results = list(map(process_query_range, query_ranges))
    else:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(query_ranges))) as executor:
            results = list(executor.map(process_query_range, query_ranges))

    for query_start, query_end, best_indices, best_distances in results:
        all_indices[query_start:query_end, :effective_k] = best_indices
        all_distances[query_start:query_end, :effective_k] = best_distances

    return all_indices[:, :effective_k], all_distances[:, :effective_k]


def _vote_from_neighbors_v2(
    neighbor_labels: np.ndarray,
    neighbor_distances: np.ndarray,
    *,
    k: int,
    vote_threshold: float,
    vote_mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    if neighbor_labels.shape[1] == 0:
        return (
            np.full(neighbor_labels.shape[0], np.nan, dtype=np.float64),
            np.full(neighbor_labels.shape[0], np.nan, dtype=np.float64),
        )

    k_eff = min(k, neighbor_labels.shape[1])
    labels = neighbor_labels[:, :k_eff].astype(np.float64, copy=False)
    distances = neighbor_distances[:, :k_eff].astype(np.float64, copy=False)

    if vote_mode == "uniform":
        score = labels.sum(axis=1, dtype=np.float64)
        prediction = np.where(score > vote_threshold, 1, np.where(score < -vote_threshold, -1, 0))
        return prediction.astype(np.float64), score

    if vote_mode == "inverse_distance":
        weights = 1.0 / np.clip(distances, 1e-6, None)
        weighted_score = np.sum(weights * labels, axis=1, dtype=np.float64) / np.clip(
            weights.sum(axis=1, dtype=np.float64),
            1e-6,
            None,
        )
        prediction = np.where(
            weighted_score > vote_threshold,
            1,
            np.where(weighted_score < -vote_threshold, -1, 0),
        )
        return prediction.astype(np.float64), weighted_score

    raise ValueError(f"Unsupported vote_mode: {vote_mode}")


def _static_distance_predictions_v2(
    X_reference: np.ndarray,
    y_reference: np.ndarray,
    X_query: np.ndarray,
    *,
    k: int,
    vote_threshold: float,
    vote_mode: str,
    candidate_spacing: int,
    distance_mode: str,
    distance_variant: str,
    feature_groups: dict[str, np.ndarray],
    family_weights: dict[str, float],
    query_batch_size: int,
    reference_chunk_size: int,
    query_regime_matrix: np.ndarray | None = None,
    reference_regime_matrix: np.ndarray | None = None,
    regime_lambda: float = 0.0,
    max_workers: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    if candidate_spacing <= 0:
        raise ValueError("candidate_spacing must be positive")
    candidate_reference_indices = np.arange(X_reference.shape[0], dtype=np.int64)[::candidate_spacing]
    reference_matrix = X_reference[candidate_reference_indices]
    reference_regime = None
    if reference_regime_matrix is not None:
        reference_regime = reference_regime_matrix[candidate_reference_indices]
    top_indices, top_distances = _batched_topk_neighbors_v2(
        X_query,
        reference_matrix,
        candidate_reference_indices,
        max_k=k,
        distance_mode=distance_mode,
        distance_variant=distance_variant,
        feature_groups=feature_groups,
        family_weights=family_weights,
        query_batch_size=query_batch_size,
        reference_chunk_size=reference_chunk_size,
        query_regime_matrix=query_regime_matrix,
        reference_regime_matrix=reference_regime,
        regime_lambda=regime_lambda,
        max_workers=max_workers,
    )
    if top_indices.shape[1] == 0:
        return (
            np.full(X_query.shape[0], np.nan, dtype=np.float64),
            np.full(X_query.shape[0], np.nan, dtype=np.float64),
        )
    neighbor_labels = y_reference[top_indices]
    return _vote_from_neighbors_v2(
        neighbor_labels,
        top_distances,
        k=k,
        vote_threshold=vote_threshold,
        vote_mode=vote_mode,
    )


def _walkforward_distance_predictions_v2(
    X: np.ndarray,
    y: np.ndarray,
    *,
    eval_positions: np.ndarray,
    k: int,
    vote_threshold: float,
    vote_mode: str,
    candidate_spacing: int,
    distance_mode: str,
    distance_variant: str,
    feature_groups: dict[str, np.ndarray],
    family_weights: dict[str, float],
    reference_chunk_size: int,
    regime_matrix: np.ndarray | None = None,
    regime_lambda: float = 0.0,
    max_workers: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    max_workers = _resolve_max_workers(max_workers)
    if max_workers == 1 or eval_positions.shape[0] <= 1:
        predictions = np.full(eval_positions.shape[0], np.nan, dtype=np.float64)
        scores = np.full(eval_positions.shape[0], np.nan, dtype=np.float64)
        for offset, position in enumerate(eval_positions):
            candidate_positions = np.arange(position, dtype=np.int64)[::candidate_spacing]
            if candidate_positions.size == 0:
                continue
            query_matrix = X[position : position + 1]
            query_regime = None
            reference_regime = None
            if regime_matrix is not None:
                query_regime = regime_matrix[position : position + 1]
                reference_regime = regime_matrix[candidate_positions]
            top_indices, top_distances = _batched_topk_neighbors_v2(
                query_matrix,
                X[candidate_positions],
                candidate_positions,
                max_k=k,
                distance_mode=distance_mode,
                distance_variant=distance_variant,
                feature_groups=feature_groups,
                family_weights=family_weights,
                query_batch_size=1,
                reference_chunk_size=reference_chunk_size,
                query_regime_matrix=query_regime,
                reference_regime_matrix=reference_regime,
                regime_lambda=regime_lambda,
                max_workers=1,
            )
            neighbor_labels = y[top_indices]
            prediction, score = _vote_from_neighbors_v2(
                neighbor_labels,
                top_distances,
                k=k,
                vote_threshold=vote_threshold,
                vote_mode=vote_mode,
            )
            predictions[offset] = prediction[0]
            scores[offset] = score[0]
        return predictions, scores

    chunks = [
        chunk
        for chunk in np.array_split(eval_positions, min(max_workers, eval_positions.shape[0]))
        if chunk.size > 0
    ]

    def process_chunk(chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return _walkforward_distance_predictions_v2(
            X,
            y,
            eval_positions=chunk,
            k=k,
            vote_threshold=vote_threshold,
            vote_mode=vote_mode,
            candidate_spacing=candidate_spacing,
            distance_mode=distance_mode,
            distance_variant=distance_variant,
            feature_groups=feature_groups,
            family_weights=family_weights,
            reference_chunk_size=reference_chunk_size,
            regime_matrix=regime_matrix,
            regime_lambda=regime_lambda,
            max_workers=1,
        )

    with ThreadPoolExecutor(max_workers=min(max_workers, len(chunks))) as executor:
        results = list(executor.map(process_chunk, chunks))
    predictions = np.concatenate([prediction for prediction, _ in results])
    scores = np.concatenate([score for _, score in results])
    return predictions, scores


def _return_diagnostics_v2(
    frame: pd.DataFrame,
    *,
    stage: str,
    target: str,
    model: str,
    feature_set: str,
    label_mode: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    covered = frame.loc[frame["y_pred"].notna()].copy()
    if covered.empty:
        return [], []

    covered["gross_signal_return"] = covered["y_pred"].astype(float) * covered["next_ret"].astype(float)
    covered["month"] = covered["trade_date"].astype(str).str.slice(0, 7)
    covered["dte_bucket"] = np.where(
        pd.to_numeric(covered["dte_numeric"], errors="coerce") <= 0,
        "0",
        np.where(pd.to_numeric(covered["dte_numeric"], errors="coerce") <= 1, "1", "2+"),
    )
    covered["time_bucket"] = np.where(
        pd.to_numeric(covered["minute_index"], errors="coerce") <= 59,
        "open",
        np.where(pd.to_numeric(covered["minute_index"], errors="coerce") <= 179, "mid", "late"),
    )
    covered["weekday_bucket"] = covered["weekday_numeric"].astype(int).astype(str)

    base = {
        "stage": stage,
        "target": target,
        "model": model,
        "feature_set": feature_set,
        "label_mode": label_mode,
    }

    by_prediction: list[dict[str, Any]] = []
    for predicted_label, group in covered.groupby("y_pred", sort=True):
        non_neutral = group[group["y_pred"] != 0]
        directional_hit = (
            float((np.sign(non_neutral["y_pred"]) == np.sign(non_neutral["next_ret"])).mean())
            if not non_neutral.empty
            else float("nan")
        )
        neutral_group = group[group["y_pred"] == 0]
        neutral_hit = (
            float((neutral_group["next_ret"].abs() <= neutral_group["tau_active"]).mean())
            if not neutral_group.empty
            else float("nan")
        )
        by_prediction.append(
            {
                **base,
                "diagnostic_type": "predicted_class",
                "segment_value": str(int(predicted_label)),
                "rows": int(len(group.index)),
                "avg_next_ret": float(group["next_ret"].mean()),
                "median_next_ret": float(group["next_ret"].median()),
                "avg_gross_signal_return": float(group["gross_signal_return"].mean()),
                "directional_hit_rate": directional_hit,
                "neutral_hit_rate": neutral_hit,
            }
        )

    segment_rows: list[dict[str, Any]] = []
    for segment_name in ("dte_bucket", "weekday_bucket", "time_bucket", "month"):
        for segment_value, group in covered.groupby(segment_name, sort=True):
            y_true = group["y_true"].astype(int).to_numpy()
            y_pred = group["y_pred"].astype(int).to_numpy()
            segment_rows.append(
                {
                    **base,
                    "diagnostic_type": segment_name,
                    "segment_value": str(segment_value),
                    "rows": int(len(group.index)),
                    "accuracy": _metric_value("accuracy", y_true, y_pred),
                    "macro_f1": _metric_value("macro_f1", y_true, y_pred),
                    "avg_gross_signal_return": float(group["gross_signal_return"].mean()),
                    "non_neutral_prediction_rate": float((y_pred != 0).mean()),
                }
            )
    return by_prediction, segment_rows


def _candidate_vote_thresholds(smoke: bool, vote_mode: str) -> list[float]:
    if vote_mode == "uniform":
        return [0.0, 1.0] if smoke else [0.0, 1.0, 2.0]
    return [0.0, 0.05] if smoke else [0.0, 0.05, 0.10]


def _retrieval_candidates(smoke: bool) -> list[dict[str, Any]]:
    candidates = [
        {
            "distance_mode": "lorentzian",
            "distance_variant": "plain",
            "weight_preset": "uniform",
            "vote_mode": "uniform",
        },
        {
            "distance_mode": "manhattan",
            "distance_variant": "plain",
            "weight_preset": "uniform",
            "vote_mode": "uniform",
        },
        {
            "distance_mode": "lorentzian",
            "distance_variant": "group_weighted",
            "weight_preset": "multiscale_focus",
            "vote_mode": "uniform",
        },
        {
            "distance_mode": "manhattan",
            "distance_variant": "group_weighted",
            "weight_preset": "multiscale_focus",
            "vote_mode": "uniform",
        },
    ]
    if not smoke:
        candidates.extend(
            [
                {
                    "distance_mode": "manhattan",
                    "distance_variant": "group_weighted",
                    "weight_preset": "multiscale_focus",
                    "vote_mode": "inverse_distance",
                },
                {
                    "distance_mode": "lorentzian",
                    "distance_variant": "group_weighted",
                    "weight_preset": "stability_focus",
                    "vote_mode": "uniform",
                },
            ]
        )
    return candidates


def _validation_grid_rows_for_config(
    bundle: DatasetBundleV2,
    frame: pd.DataFrame,
    *,
    target: str,
    feature_set_name: str,
    label_mode: str,
    retrieval_config: dict[str, Any],
    candidate_spacing_grid: list[int],
    k_grid: list[int],
    query_batch_size: int,
    reference_chunk_size: int,
    regime_lambda: float,
    max_workers: int,
) -> pd.DataFrame:
    feature_columns = _feature_set_columns(bundle, feature_set_name)
    regime_columns = list(bundle.manifest["feature_groups"]["regime_features"])
    target_frame = _prepare_target_frame_v2(
        frame,
        feature_columns=feature_columns,
        regime_columns=regime_columns,
        target=target,
        label_mode=label_mode,
        bundle=bundle,
    )
    target_frame = _apply_clip_thresholds(
        target_frame,
        {
            column: bundle.manifest["train_only_clipping"][column]
            for column in feature_columns
            if column in bundle.manifest["train_only_clipping"]
        },
    )
    train_frame = target_frame.loc[target_frame["split"] == "train"].reset_index(drop=True)
    validation_frame = target_frame.loc[target_frame["split"] == "validation"].reset_index(drop=True)
    if train_frame.empty or validation_frame.empty:
        raise ValueError(f"Training and validation rows are required for target {target}")

    family_map = bundle.manifest["feature_family_map"]
    feature_groups = _feature_family_indices(feature_columns, family_map)
    family_weights = _resolved_family_weights(feature_groups, retrieval_config["weight_preset"])
    X_train = train_frame[feature_columns].to_numpy(dtype=np.float32)
    y_train = train_frame["y_true"].to_numpy(dtype=np.int64)
    X_validation = validation_frame[feature_columns].to_numpy(dtype=np.float32)
    regime_train = train_frame[regime_columns].to_numpy(dtype=np.float32)
    regime_validation = validation_frame[regime_columns].to_numpy(dtype=np.float32)

    rows: list[dict[str, Any]] = []
    vote_threshold_grid = _candidate_vote_thresholds(False, retrieval_config["vote_mode"])
    for candidate_spacing in candidate_spacing_grid:
        candidate_indices = np.arange(X_train.shape[0], dtype=np.int64)[::candidate_spacing]
        top_indices, top_distances = _batched_topk_neighbors_v2(
            X_validation,
            X_train[candidate_indices],
            candidate_indices,
            max_k=max(k_grid),
            distance_mode=retrieval_config["distance_mode"],
            distance_variant=retrieval_config["distance_variant"],
            feature_groups=feature_groups,
            family_weights=family_weights,
            query_batch_size=query_batch_size,
            reference_chunk_size=reference_chunk_size,
            query_regime_matrix=regime_validation,
            reference_regime_matrix=regime_train[candidate_indices],
            regime_lambda=regime_lambda,
            max_workers=max_workers,
        )
        neighbor_labels = y_train[top_indices]
        for k in k_grid:
            for vote_threshold in vote_threshold_grid:
                y_pred, score = _vote_from_neighbors_v2(
                    neighbor_labels,
                    top_distances,
                    k=k,
                    vote_threshold=vote_threshold,
                    vote_mode=retrieval_config["vote_mode"],
                )
                covered = ~np.isnan(y_pred)
                if not covered.any():
                    macro_f1 = float("nan")
                    balanced_accuracy = float("nan")
                else:
                    macro_f1 = _metric_value(
                        "macro_f1",
                        validation_frame.loc[covered, "y_true"].astype(int).to_numpy(),
                        y_pred[covered].astype(int),
                    )
                    balanced_accuracy = _metric_value(
                        "balanced_accuracy",
                        validation_frame.loc[covered, "y_true"].astype(int).to_numpy(),
                        y_pred[covered].astype(int),
                    )
                rows.append(
                    {
                        "target": target,
                        "feature_set": feature_set_name,
                        "label_mode": label_mode,
                        "distance_mode": retrieval_config["distance_mode"],
                        "distance_variant": retrieval_config["distance_variant"],
                        "weight_preset": retrieval_config["weight_preset"],
                        "vote_mode": retrieval_config["vote_mode"],
                        "candidate_spacing": candidate_spacing,
                        "k": k,
                        "vote_threshold": vote_threshold,
                        "regime_lambda": regime_lambda,
                        "macro_f1": macro_f1,
                        "balanced_accuracy": balanced_accuracy,
                        "feature_count": len(feature_columns),
                    }
                )
    return pd.DataFrame.from_records(rows)


def _select_best_grid_row(grid: pd.DataFrame) -> dict[str, Any]:
    ordered = grid.sort_values(
        by=[
            "macro_f1",
            "balanced_accuracy",
            "feature_count",
            "k",
            "candidate_spacing",
            "regime_lambda",
        ],
        ascending=[False, False, True, True, True, True],
        kind="stable",
    ).reset_index(drop=True)
    if ordered.empty:
        raise ValueError("Validation grid is empty")
    return ordered.iloc[0].to_dict()


def _evaluate_config(
    bundle: DatasetBundleV2,
    frame: pd.DataFrame,
    *,
    target: str,
    config: dict[str, Any],
    train_eval_rows: int | None,
    query_batch_size: int,
    reference_chunk_size: int,
    max_workers: int,
) -> tuple[list[pd.DataFrame], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    feature_set_name = str(config["feature_set"])
    feature_columns = _feature_set_columns(bundle, feature_set_name)
    regime_columns = list(bundle.manifest["feature_groups"]["regime_features"])
    target_frame = _prepare_target_frame_v2(
        frame,
        feature_columns=feature_columns,
        regime_columns=regime_columns,
        target=target,
        label_mode=str(config["label_mode"]),
        bundle=bundle,
    )
    target_frame = _apply_clip_thresholds(
        target_frame,
        {
            column: bundle.manifest["train_only_clipping"][column]
            for column in feature_columns
            if column in bundle.manifest["train_only_clipping"]
        },
    )
    train_frame = target_frame.loc[target_frame["split"] == "train"].reset_index(drop=True)
    validation_frame = target_frame.loc[target_frame["split"] == "validation"].reset_index(drop=True)
    train_validation_frame = target_frame.loc[
        target_frame["split"].isin(["train", "validation"])
    ].reset_index(drop=True)
    test_frame = target_frame.loc[target_frame["split"] == "test"].reset_index(drop=True)

    X_train = train_frame[feature_columns].to_numpy(dtype=np.float32)
    y_train = train_frame["y_true"].to_numpy(dtype=np.int64)
    X_validation = validation_frame[feature_columns].to_numpy(dtype=np.float32)
    X_train_validation = train_validation_frame[feature_columns].to_numpy(dtype=np.float32)
    y_train_validation = train_validation_frame["y_true"].to_numpy(dtype=np.int64)
    X_test = test_frame[feature_columns].to_numpy(dtype=np.float32)

    regime_train = train_frame[regime_columns].to_numpy(dtype=np.float32)
    regime_validation = validation_frame[regime_columns].to_numpy(dtype=np.float32)
    regime_train_validation = train_validation_frame[regime_columns].to_numpy(dtype=np.float32)
    regime_test = test_frame[regime_columns].to_numpy(dtype=np.float32)

    family_map = bundle.manifest["feature_family_map"]
    feature_groups = _feature_family_indices(feature_columns, family_map)
    family_weights = _resolved_family_weights(feature_groups, str(config["weight_preset"]))

    eval_positions = np.arange(X_train.shape[0], dtype=np.int64)
    if train_eval_rows is not None and 0 < train_eval_rows < eval_positions.shape[0]:
        eval_positions = eval_positions[-train_eval_rows:]

    prediction_frames: list[pd.DataFrame] = []
    metrics_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    return_rows: list[dict[str, Any]] = []
    segment_rows: list[dict[str, Any]] = []

    y_pred_train, score_train = _walkforward_distance_predictions_v2(
        X_train,
        y_train,
        eval_positions=eval_positions,
        k=int(config["k"]),
        vote_threshold=float(config["vote_threshold"]),
        vote_mode=str(config["vote_mode"]),
        candidate_spacing=int(config["candidate_spacing"]),
        distance_mode=str(config["distance_mode"]),
        distance_variant=str(config["distance_variant"]),
        feature_groups=feature_groups,
        family_weights=family_weights,
        reference_chunk_size=reference_chunk_size,
        regime_matrix=regime_train,
        regime_lambda=float(config["regime_lambda"]),
        max_workers=max_workers,
    )
    train_eval_frame = train_frame.iloc[eval_positions].reset_index(drop=True)
    prediction_frame = _prediction_frame(
        train_eval_frame,
        stage="train_walkforward",
        target=target,
        model="repaired_v2_knn",
        feature_set=feature_set_name,
        evaluation_mode="walkforward",
        y_pred=y_pred_train,
        score=score_train,
        candidate_spacing=int(config["candidate_spacing"]),
        k=int(config["k"]),
        vote_threshold=float(config["vote_threshold"]),
    )
    prediction_frame = _attach_prediction_context(
        prediction_frame,
        train_eval_frame,
        label_mode=str(config["label_mode"]),
    )
    prediction_frames.append(prediction_frame)
    metrics, confusion = compute_classification_metrics(
        prediction_frame,
        stage="train_walkforward",
        target=target,
        model="repaired_v2_knn",
        feature_set=feature_set_name,
        evaluation_mode="walkforward",
    )
    metrics_rows.extend(metrics)
    confusion_rows.extend(confusion)
    grouped_returns, grouped_segments = _return_diagnostics_v2(
        prediction_frame,
        stage="train_walkforward",
        target=target,
        model="repaired_v2_knn",
        feature_set=feature_set_name,
        label_mode=str(config["label_mode"]),
    )
    return_rows.extend(grouped_returns)
    segment_rows.extend(grouped_segments)

    for stage_name, reference_X, reference_y, query_frame, query_X, reference_regime, query_regime, evaluation_mode in (
        (
            "validation",
            X_train,
            y_train,
            validation_frame,
            X_validation,
            regime_train,
            regime_validation,
            "static_train_only",
        ),
        (
            "test_primary",
            X_train_validation,
            y_train_validation,
            test_frame,
            X_test,
            regime_train_validation,
            regime_test,
            "static_train_plus_validation",
        ),
        (
            "test_train_only",
            X_train,
            y_train,
            test_frame,
            X_test,
            regime_train,
            regime_test,
            "static_train_only",
        ),
    ):
        y_pred_stage, score_stage = _static_distance_predictions_v2(
            reference_X,
            reference_y,
            query_X,
            k=int(config["k"]),
            vote_threshold=float(config["vote_threshold"]),
            vote_mode=str(config["vote_mode"]),
            candidate_spacing=int(config["candidate_spacing"]),
            distance_mode=str(config["distance_mode"]),
            distance_variant=str(config["distance_variant"]),
            feature_groups=feature_groups,
            family_weights=family_weights,
            query_batch_size=query_batch_size,
            reference_chunk_size=reference_chunk_size,
            query_regime_matrix=query_regime,
            reference_regime_matrix=reference_regime,
            regime_lambda=float(config["regime_lambda"]),
            max_workers=max_workers,
        )
        prediction_frame = _prediction_frame(
            query_frame,
            stage=stage_name,
            target=target,
            model="repaired_v2_knn",
            feature_set=feature_set_name,
            evaluation_mode=evaluation_mode,
            y_pred=y_pred_stage,
            score=score_stage,
            candidate_spacing=int(config["candidate_spacing"]),
            k=int(config["k"]),
            vote_threshold=float(config["vote_threshold"]),
        )
        prediction_frame = _attach_prediction_context(
            prediction_frame,
            query_frame,
            label_mode=str(config["label_mode"]),
        )
        prediction_frames.append(prediction_frame)
        metrics, confusion = compute_classification_metrics(
            prediction_frame,
            stage=stage_name,
            target=target,
            model="repaired_v2_knn",
            feature_set=feature_set_name,
            evaluation_mode=evaluation_mode,
        )
        metrics_rows.extend(metrics)
        confusion_rows.extend(confusion)
        grouped_returns, grouped_segments = _return_diagnostics_v2(
            prediction_frame,
            stage=stage_name,
            target=target,
            model="repaired_v2_knn",
            feature_set=feature_set_name,
            label_mode=str(config["label_mode"]),
        )
        return_rows.extend(grouped_returns)
        segment_rows.extend(grouped_segments)

    model_artifact = {
        "selected_config": config,
        "feature_columns": feature_columns,
        "clip_thresholds": {
            column: bundle.manifest["train_only_clipping"][column]
            for column in feature_columns
            if column in bundle.manifest["train_only_clipping"]
        },
        "feature_family_map": {
            column: family_map.get(column, "texture_core")
            for column in feature_columns
        },
        "regime_columns": regime_columns,
        "reference_matrix": X_train_validation.astype(np.float32, copy=True),
        "reference_labels": y_train_validation.astype(np.int8, copy=True),
        "reference_regime_matrix": regime_train_validation.astype(np.float32, copy=True),
        "reference_metadata": train_validation_frame[
            ["DateTime", "trade_date", "minute_index", "split"]
        ].to_dict("records"),
    }
    return prediction_frames, metrics_rows, confusion_rows, return_rows, segment_rows, model_artifact


def _controls_from_stage_a(grid: pd.DataFrame) -> dict[str, Any]:
    controls: dict[str, Any] = {}
    for feature_set_name in ("legacy_v2_default", "v1_subset_only", "full_gated_default"):
        subset = grid.loc[grid["feature_set"] == feature_set_name].copy()
        if subset.empty:
            continue
        controls[feature_set_name] = _select_best_grid_row(subset)
    return controls


def _attach_prediction_context(
    prediction_frame: pd.DataFrame,
    source_frame: pd.DataFrame,
    *,
    label_mode: str,
) -> pd.DataFrame:
    work = prediction_frame.copy()
    work["label_mode"] = label_mode
    work["tau_active"] = pd.to_numeric(
        source_frame["tau_active"],
        errors="coerce",
    ).to_numpy(dtype=np.float64, copy=False)
    return work


def _run_summary_markdown_v2(
    *,
    run_id: str,
    selected_models: dict[str, Any],
    metrics_frame: pd.DataFrame,
) -> str:
    lines = [
        f"# Repaired V2 Lorentzian Run `{run_id}`",
        "",
        "## Selected Models",
    ]
    for target in TARGETS:
        selected = selected_models[target]["stage_c"]
        lines.append(
            f"- `{target}`: feature_set=`{selected['feature_set']}`, label_mode=`{selected['label_mode']}`, "
            f"distance=`{selected['distance_mode']}/{selected['distance_variant']}`, "
            f"vote=`{selected['vote_mode']}`, k=`{int(selected['k'])}`, "
            f"vote_threshold=`{selected['vote_threshold']}`, spacing=`{int(selected['candidate_spacing'])}`, "
            f"regime_lambda=`{selected['regime_lambda']}`"
        )
    lines.append("")
    lines.append("## Headline Metrics")
    for stage in ("validation", "test_primary"):
        for target in TARGETS:
            subset = metrics_frame[
                (metrics_frame["stage"] == stage)
                & (metrics_frame["target"] == target)
                & (metrics_frame["model"] == "repaired_v2_knn")
                & (metrics_frame["metric_name"].isin(["macro_f1", "balanced_accuracy", "accuracy"]))
            ]
            if subset.empty:
                continue
            pieces = ", ".join(
                f"{row.metric_name}={row.metric_value:.6f}"
                for row in subset.itertuples()
            )
            lines.append(f"- `{stage}` / `{target}`: {pieces}")
    lines.append("")
    lines.append("## Controls")
    for target in TARGETS:
        controls = selected_models[target].get("controls", {})
        for feature_set_name, payload in controls.items():
            lines.append(
                f"- `{target}` control `{feature_set_name}`: validation_macro_f1={float(payload['macro_f1']):.6f}"
            )
    return "\n".join(lines) + "\n"


def verify_training_run_v2(run_root: Path) -> dict[str, Any]:
    issues: list[str] = []
    required_files = [
        FREEZE_REPORT_FILENAME,
        RUN_CONFIG_FILENAME,
        VALIDATION_GRID_FILENAME,
        SELECTED_MODELS_FILENAME,
        METRICS_FILENAME,
        METRICS_TRAIN_FILENAME,
        METRICS_VALIDATION_FILENAME,
        METRICS_TEST_FILENAME,
        CONFUSION_MATRIX_FILENAME,
        PREDICTIONS_FILENAME,
        PREDICTIONS_TRAIN_FILENAME,
        PREDICTIONS_VALIDATION_FILENAME,
        PREDICTIONS_TEST_PRIMARY_FILENAME,
        PREDICTIONS_TEST_TRAIN_ONLY_FILENAME,
        RETURN_DIAGNOSTICS_FILENAME,
        SEGMENT_DIAGNOSTICS_FILENAME,
        RUN_SUMMARY_FILENAME,
        MODEL_CALL_FILENAME,
        MODEL_PUT_FILENAME,
    ]
    for filename in required_files:
        if not (run_root / filename).exists():
            issues.append(f"Missing artifact: {filename}")

    metrics_frame = pd.DataFrame()
    predictions_frame = pd.DataFrame()
    if (run_root / METRICS_FILENAME).exists():
        metrics_frame = pd.read_csv(run_root / METRICS_FILENAME)
    if (run_root / PREDICTIONS_FILENAME).exists():
        predictions_frame = pd.read_csv(run_root / PREDICTIONS_FILENAME, dtype={"DateTime": "string"})

    for target in TARGETS:
        subset = metrics_frame[
            (metrics_frame["stage"] == "test_primary")
            & (metrics_frame["target"] == target)
            & (metrics_frame["model"] == "repaired_v2_knn")
        ]
        if subset.empty:
            issues.append(f"Missing test_primary repaired V2 metrics for target {target}")
        gap_subset = metrics_frame[
            (metrics_frame["stage"] == "test_primary")
            & (metrics_frame["target"] == target)
            & (metrics_frame["metric_name"] == "macro_f1_gap_vs_train_walkforward")
        ]
        if gap_subset.empty:
            issues.append(f"Missing macro-F1 generalization gap metric for target {target}")

    for filename in (MODEL_CALL_FILENAME, MODEL_PUT_FILENAME):
        path = run_root / filename
        if path.exists():
            try:
                payload = _load_model_artifact(path)
                for key in ("feature_columns", "reference_matrix", "reference_regime_matrix"):
                    if key not in payload:
                        issues.append(f"{filename} missing expected key {key}")
            except Exception as exc:
                issues.append(f"Failed to load {filename}: {exc}")

    confusion_dir = run_root / CONFUSION_MATRICES_DIRNAME
    if not confusion_dir.exists() or not any(confusion_dir.glob("*.csv")):
        issues.append("Missing confusion matrix csv artifacts")

    report = {
        "summary": {
            "run_root": str(run_root),
            "issues_count": len(issues),
            "metrics_rows": int(len(metrics_frame.index)),
            "prediction_rows": int(len(predictions_frame.index)),
        },
        "issues": issues,
    }
    _write_json(run_root / TRAINING_VERIFICATION_FILENAME, report)
    return report


def train_lorentzian_suite_v2(
    *,
    dataset_root: Path = CANONICAL_V2_REPAIRED_DATASET_ROOT,
    output_root: Path = CANONICAL_LC_V2_OUTPUT_ROOT,
    run_id: str | None = None,
    smoke: bool = False,
    smoke_days_per_split: int = 2,
    train_eval_rows: int | None = None,
    query_batch_size: int = 32,
    reference_chunk_size: int = 512,
    max_workers: int | None = None,
) -> dict[str, Any]:
    bundle = load_repaired_feature_dataset(dataset_root)
    frame = bundle.frame.copy()
    if smoke:
        frame = _smoke_subset(frame, smoke_days_per_split)

    resolved_max_workers = (
        _default_training_workers(smoke=smoke)
        if max_workers is None
        else _resolve_max_workers(max_workers)
    )
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_root = output_root / run_id
    run_root.mkdir(parents=True, exist_ok=True)

    feature_set_candidates = (
        ["legacy_v2_default", "v1_subset_only", "compact_base", "full_gated_default"]
        if smoke
        else list(bundle.manifest["feature_set_columns"].keys())
    )
    candidate_spacing_grid = [1, 4] if smoke else [1, 2, 4]
    k_grid = [8, 16] if smoke else [8, 16, 32, 64]
    label_mode_candidates = (
        ["fixed", "dynamic_combined"] if smoke else ["fixed", "dynamic_dte_time", "dynamic_rv", "dynamic_combined"]
    )
    regime_lambda_grid = [0.0, 1.0] if smoke else [0.0, 0.5, 1.0, 2.0]
    retrieval_candidates = _retrieval_candidates(smoke)

    validation_frames: list[pd.DataFrame] = []
    selected_models: dict[str, Any] = {}

    metrics_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    return_rows: list[dict[str, Any]] = []
    segment_rows: list[dict[str, Any]] = []

    for target in TARGETS:
        stage_a_grids: list[pd.DataFrame] = []
        for feature_set_name in feature_set_candidates:
            for retrieval_config in retrieval_candidates:
                stage_a_grids.append(
                    _validation_grid_rows_for_config(
                        bundle,
                        frame,
                        target=target,
                        feature_set_name=feature_set_name,
                        label_mode="fixed",
                        retrieval_config=retrieval_config,
                        candidate_spacing_grid=candidate_spacing_grid,
                        k_grid=k_grid,
                        query_batch_size=query_batch_size,
                        reference_chunk_size=reference_chunk_size,
                        regime_lambda=0.0,
                        max_workers=resolved_max_workers,
                    )
                )
        stage_a_grid = pd.concat(stage_a_grids, ignore_index=True)
        stage_a_grid["selection_stage"] = "v2a"
        validation_frames.append(stage_a_grid)
        stage_a_best = _select_best_grid_row(stage_a_grid)

        stage_b_grids: list[pd.DataFrame] = []
        for label_mode in label_mode_candidates:
            stage_b_grids.append(
                _validation_grid_rows_for_config(
                    bundle,
                    frame,
                    target=target,
                    feature_set_name=str(stage_a_best["feature_set"]),
                    label_mode=label_mode,
                    retrieval_config={
                        "distance_mode": str(stage_a_best["distance_mode"]),
                        "distance_variant": str(stage_a_best["distance_variant"]),
                        "weight_preset": str(stage_a_best["weight_preset"]),
                        "vote_mode": str(stage_a_best["vote_mode"]),
                    },
                    candidate_spacing_grid=[int(stage_a_best["candidate_spacing"])],
                    k_grid=[int(stage_a_best["k"])],
                    query_batch_size=query_batch_size,
                    reference_chunk_size=reference_chunk_size,
                    regime_lambda=0.0,
                    max_workers=resolved_max_workers,
                )
            )
        stage_b_grid = pd.concat(stage_b_grids, ignore_index=True)
        stage_b_grid["selection_stage"] = "v2b"
        validation_frames.append(stage_b_grid)
        stage_b_best = _select_best_grid_row(stage_b_grid)

        stage_c_grids: list[pd.DataFrame] = []
        for regime_lambda in regime_lambda_grid:
            stage_c_grids.append(
                _validation_grid_rows_for_config(
                    bundle,
                    frame,
                    target=target,
                    feature_set_name=str(stage_b_best["feature_set"]),
                    label_mode=str(stage_b_best["label_mode"]),
                    retrieval_config={
                        "distance_mode": str(stage_b_best["distance_mode"]),
                        "distance_variant": str(stage_b_best["distance_variant"]),
                        "weight_preset": str(stage_b_best["weight_preset"]),
                        "vote_mode": str(stage_b_best["vote_mode"]),
                    },
                    candidate_spacing_grid=[int(stage_b_best["candidate_spacing"])],
                    k_grid=[int(stage_b_best["k"])],
                    query_batch_size=query_batch_size,
                    reference_chunk_size=reference_chunk_size,
                    regime_lambda=regime_lambda,
                    max_workers=resolved_max_workers,
                )
            )
        stage_c_grid = pd.concat(stage_c_grids, ignore_index=True)
        stage_c_grid["selection_stage"] = "v2c"
        validation_frames.append(stage_c_grid)
        stage_c_best = _select_best_grid_row(stage_c_grid)

        selected_models[target] = {
            "stage_a": stage_a_best,
            "stage_b": stage_b_best,
            "stage_c": stage_c_best,
            "controls": _controls_from_stage_a(stage_a_grid),
        }

        (
            target_prediction_frames,
            target_metrics_rows,
            target_confusion_rows,
            target_return_rows,
            target_segment_rows,
            model_artifact,
        ) = _evaluate_config(
            bundle,
            frame,
            target=target,
            config=stage_c_best,
            train_eval_rows=train_eval_rows,
            query_batch_size=query_batch_size,
            reference_chunk_size=reference_chunk_size,
            max_workers=resolved_max_workers,
        )
        prediction_frames.extend(target_prediction_frames)
        metrics_rows.extend(target_metrics_rows)
        confusion_rows.extend(target_confusion_rows)
        return_rows.extend(target_return_rows)
        segment_rows.extend(target_segment_rows)
        artifact_path = run_root / (MODEL_CALL_FILENAME if target == "call" else MODEL_PUT_FILENAME)
        _dump_model_artifact(artifact_path, model_artifact)

    validation_grid = pd.concat(validation_frames, ignore_index=True)
    metrics_frame = _metrics_to_frame(metrics_rows)
    metrics_frame = _append_generalization_gap_metrics(metrics_frame)
    predictions_frame = pd.concat(prediction_frames, ignore_index=True)
    confusion_frame = pd.DataFrame.from_records(confusion_rows)
    return_diagnostics_frame = pd.DataFrame.from_records(return_rows)
    segment_diagnostics_frame = pd.DataFrame.from_records(segment_rows)

    run_config = {
        "run_id": run_id,
        "dataset_root": str(dataset_root),
        "output_root": str(output_root),
        "smoke": smoke,
        "smoke_days_per_split": smoke_days_per_split,
        "train_eval_rows": train_eval_rows,
        "query_batch_size": query_batch_size,
        "reference_chunk_size": reference_chunk_size,
        "max_workers": resolved_max_workers,
        "feature_set_candidates": feature_set_candidates,
        "label_mode_candidates": label_mode_candidates,
        "candidate_spacing_grid": candidate_spacing_grid,
        "k_grid": k_grid,
        "regime_lambda_grid": regime_lambda_grid,
        "retrieval_candidates": retrieval_candidates,
    }

    _write_json(
        run_root / FREEZE_REPORT_FILENAME,
        {
            "dataset_root": str(dataset_root),
            "manifest_default_columns": len(bundle.manifest["default_model_feature_columns"]),
            "clip_threshold_columns": len(bundle.manifest["train_only_clipping"]),
            "rows": int(frame.shape[0]),
            "split_counts": {
                split: int((frame["split"] == split).sum())
                for split in SPLIT_ORDER
            },
        },
    )
    _write_json(run_root / RUN_CONFIG_FILENAME, run_config)
    validation_grid.to_csv(run_root / VALIDATION_GRID_FILENAME, index=False)
    _write_json(run_root / SELECTED_MODELS_FILENAME, selected_models)
    metrics_frame.to_csv(run_root / METRICS_FILENAME, index=False)
    confusion_frame.to_csv(run_root / CONFUSION_MATRIX_FILENAME, index=False)
    predictions_frame.to_csv(run_root / PREDICTIONS_FILENAME, index=False)
    return_diagnostics_frame.to_csv(run_root / RETURN_DIAGNOSTICS_FILENAME, index=False)
    segment_diagnostics_frame.to_csv(run_root / SEGMENT_DIAGNOSTICS_FILENAME, index=False)
    _write_stage_sliced_artifacts(run_root, metrics_frame, predictions_frame, confusion_frame)
    (run_root / RUN_SUMMARY_FILENAME).write_text(
        _run_summary_markdown_v2(
            run_id=run_id,
            selected_models=selected_models,
            metrics_frame=metrics_frame,
        ),
        encoding="utf-8",
    )
    verification_report = verify_training_run_v2(run_root)
    if verification_report["issues"]:
        raise RuntimeError(
            f"Repaired V2 training verification failed: {verification_report['summary']}"
        )

    return {
        "run_root": run_root,
        "validation_grid": validation_grid,
        "selected_models": selected_models,
        "metrics": metrics_frame,
        "verification_report": verification_report,
    }

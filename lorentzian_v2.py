from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError

from feature_dataset import (
    FEATURE_MANIFEST_FILENAME,
    FEATURES_FILENAME,
    LABEL_THRESHOLDS_FILENAME,
    VERIFICATION_REPORT_FILENAME,
    _get_default_model_feature_columns as _get_v1_default_model_feature_columns,
)
from feature_dataset_v2 import (
    CANONICAL_FEATURE_V2_DATASET_ROOT,
    REGIME_THRESHOLDS_FILENAME,
    verify_feature_dataset_v2,
)
from lorentzian_v1 import (
    CLASS_LABELS,
    CONFUSION_MATRICES_DIRNAME,
    CONFUSION_MATRIX_FILENAME,
    FORBIDDEN_DEFAULT_FEATURES,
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
    REQUIRED_METRIC_COLUMNS,
    REQUIRED_PREDICTION_COLUMNS,
    RETURN_DIAGNOSTICS_FILENAME,
    RUN_CONFIG_FILENAME,
    RUN_SUMMARY_FILENAME,
    SEGMENT_DIAGNOSTICS_FILENAME,
    SELECTED_MODELS_FILENAME,
    TARGET_CONFIG,
    TRAINING_VERIFICATION_FILENAME,
    VALIDATION_GRID_FILENAME,
    _append_generalization_gap_metrics,
    _default_training_workers,
    _distance_backend_to_config,
    _dump_model_artifact,
    _feature_day_dirs,
    _git_info,
    _load_model_artifact,
    _majority_class,
    _metrics_to_frame,
    _ordered_subset,
    _persistence_predictions,
    _prediction_frame,
    _prepare_target_frame,
    _read_json_file,
    _resolve_distance_backend,
    _resolve_max_workers,
    _root_artifact_hashes,
    _same_row_identity,
    _sha256_file,
    _sha256_json_payload,
    _smoke_subset,
    _static_distance_predictions,
    _train_log,
    _vote_from_neighbor_labels,
    _walkforward_distance_predictions,
    _write_json_file,
    _write_stage_sliced_artifacts,
    compute_classification_metrics,
    compute_return_diagnostics,
    fit_logistic_regression_baseline,
    load_feature_dataset,
    predict_logistic_regression_baseline,
    validate_feature_columns,
)

CANONICAL_LC_V2_OUTPUT_ROOT = Path("data") / "processed" / "atm-options-lorentzian-v2"
DEFAULT_V1_BENCHMARK_RUN_ROOT = Path("output_results") / "v1-full-l4"

V2_VS_V1_COMPARISON_FILENAME = "v2_vs_v1_comparison.csv"
REGIME_FILTER_DIAGNOSTICS_FILENAME = "regime_filter_diagnostics.csv"
FEATURE_ABLATION_SUMMARY_FILENAME = "feature_ablation_summary.csv"
STATISTICAL_CHECKS_FILENAME = "statistical_checks.csv"
V2_TEST_ANALYSIS_FILENAME = "V2_TEST_RESULTS_ANALYSIS.md"
BENCHMARK_COMPARISON_COLUMNS = [
    "target",
    "metric_name",
    "v1_value",
    "v2_value",
    "delta_v2_minus_v1",
]
STATISTICAL_CHECK_COLUMNS = [
    "target",
    "metric_name",
    "days",
    "mean_delta",
    "bootstrap_ci_low",
    "bootstrap_ci_high",
]

REGIME_BUCKET_COLUMNS = [
    f"{instrument}_{signal_name}_bucket"
    for instrument in ("idx", "call", "put")
    for signal_name in ("roughness", "cluster", "multiscale")
]
COMBINED_REGIME_COLUMNS = [
    "regime_roughness_bucket",
    "regime_cluster_bucket",
    "regime_multiscale_bucket",
]
REGIME_COLUMNS = [*REGIME_BUCKET_COLUMNS, *COMBINED_REGIME_COLUMNS, "regime_code"]
FORMAL_FRACTAL_MARKERS = ("hurst_", "delta_h_", "dfa_alpha", "mfdfa_width")
RELATIONAL_CLUSTERING_MARKERS = (
    "abs_delta_acf_mean_1_5",
    "abs_delta_acf_mean_1_8",
    "abs_delta_acf_mean_1_20",
    "high_change_share_20",
    "high_change_run_length_20",
    "top3_abs_delta_share_20",
)
PRIMARY_COMPARISON_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "class_0_recall",
    "non_neutral_prediction_rate",
)
GPU_BATCH_PRESETS = {
    "t4": {"query_batch_size": 64, "reference_chunk_size": 1024},
    "l4": {"query_batch_size": 128, "reference_chunk_size": 2048},
    "l40s": {"query_batch_size": 256, "reference_chunk_size": 4096},
}
EXPERIMENT_STAGE_CHOICES = ("auto", "v2a", "v2b", "v2c")
PIPELINE_MODE_CHOICES = ("auto", "legacy", "recovery")
VOTE_RULE_CHOICES = ("auto", "legacy_signed_sum", "class_vote")
RECOVERY_MODEL_FAMILY_CHOICES = (
    "lorentzian_knn",
    "manhattan_knn",
    "sklearn_knn_manhattan",
    "hgb",
    "rf",
)
RECOVERY_DEFAULT_MODEL_FAMILIES = (
    "lorentzian_knn",
    "manhattan_knn",
    "sklearn_knn_manhattan",
    "hgb",
    "rf",
)
RECOVERY_DEFAULT_FEATURE_BUNDLES = (
    "compact_cross_rel_v1",
    "compact_fractal_v1",
    "compact_hybrid_v1",
    "stacked_hybrid_v1",
    "full_v2_default",
)
GROUP_WEIGHT_PROFILES: dict[str, dict[str, float]] = {
    "group_weighted": {},
    "group_v1_core_emphasis": {"v1_core_state": 1.5},
    "group_multiscale_emphasis": {"multiscale_volatility": 1.5},
    "group_clustering_emphasis": {"clustering_relational": 1.5},
    "group_cross_relational_emphasis": {"cross_relational": 1.5},
}


def _load_v1_default_feature_columns() -> list[str]:
    manifest_path = CANONICAL_FEATURE_V2_DATASET_ROOT.parent / "atm-options-state-features-v1" / FEATURE_MANIFEST_FILENAME
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return list(manifest["default_model_feature_columns"])
    return list(_get_v1_default_model_feature_columns())


def _feature_family_name(column: str) -> str:
    raw = column[2:] if column.startswith("z_") else column
    if raw.startswith("weekday_") or raw in {"is_expiry_day", "is_near_expiry", "dte_numeric", "dte_inverse"}:
        return "calendar_expiry"
    if "rv_scale" in raw or "rv_8_to_24" in raw or "rv_3_to_24" in raw or "log_rv_24" in raw:
        return "multiscale_volatility"
    if "acf_mean" in raw or "high_change" in raw or "top3_abs_delta" in raw:
        return "clustering_relational"
    if (
        "minus" in raw
        or "corr" in raw
        or "same_sign" in raw
        or "opposite_sign" in raw
        or "beta" in raw
        or "resid_vs_idx" in raw
        or "common_shock" in raw
        or "directional_spread" in raw
        or raw.startswith("p_idx_")
        or raw == "idx_pred_class"
    ):
        return "cross_relational"
    return "v1_core_state"


def _try_read_csv(
    path: Path,
    *,
    issues: list[str],
    dtype: dict[str, Any] | None = None,
) -> pd.DataFrame:
    try:
        return pd.read_csv(path, dtype=dtype)
    except EmptyDataError:
        issues.append(f"{path.name} is empty")
        return pd.DataFrame()


def _resolve_v2_batch_sizes(
    *,
    gpu_profile: str,
    query_batch_size: int | None,
    reference_chunk_size: int | None,
) -> tuple[int, int]:
    profile = str(gpu_profile).lower()
    if profile not in {*GPU_BATCH_PRESETS, "custom"}:
        raise ValueError(f"gpu_profile must be one of: {sorted([*GPU_BATCH_PRESETS, 'custom'])}")
    preset = GPU_BATCH_PRESETS.get(profile, {})
    resolved_query_batch_size = (
        int(query_batch_size)
        if query_batch_size is not None
        else int(preset.get("query_batch_size", 32))
    )
    resolved_reference_chunk_size = (
        int(reference_chunk_size)
        if reference_chunk_size is not None
        else int(preset.get("reference_chunk_size", 512))
    )
    if resolved_query_batch_size <= 0 or resolved_reference_chunk_size <= 0:
        raise ValueError("query_batch_size and reference_chunk_size must be positive")
    return resolved_query_batch_size, resolved_reference_chunk_size


def freeze_v2_dataset(
    dataset_root: Path = CANONICAL_FEATURE_V2_DATASET_ROOT,
    *,
    write_report: bool = True,
    expected_day_count: int = 488,
) -> dict[str, Any]:
    verification_report = verify_feature_dataset_v2(
        output_root=dataset_root,
        expected_day_count=expected_day_count,
    )
    if verification_report["issues"]:
        raise RuntimeError(
            f"V2 feature dataset verification failed and cannot be frozen: {verification_report['summary']}"
        )

    bundle = load_feature_dataset(dataset_root)
    day_dirs = _feature_day_dirs(dataset_root)
    root_hashes = _root_artifact_hashes(dataset_root)
    root_hashes[REGIME_THRESHOLDS_FILENAME] = _sha256_file(dataset_root / REGIME_THRESHOLDS_FILENAME)
    report = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_root": str(dataset_root),
        "git": _git_info(Path(__file__).resolve().parent),
        "summary": {
            "days": int(bundle.frame["trade_date"].nunique()),
            "rows": int(len(bundle.frame.index)),
            "train_rows": int((bundle.frame["split"] == "train").sum()),
            "validation_rows": int((bundle.frame["split"] == "validation").sum()),
            "test_rows": int((bundle.frame["split"] == "test").sum()),
            "default_model_feature_columns": int(
                len(bundle.manifest["default_model_feature_columns"])
            ),
        },
        "label_thresholds": bundle.thresholds,
        "verification_summary": verification_report["summary"],
        "manifest_sha256": _sha256_file(dataset_root / FEATURE_MANIFEST_FILENAME),
        "default_model_feature_columns_sha256": _sha256_json_payload(
            bundle.manifest["default_model_feature_columns"]
        ),
        "thresholds_sha256": _sha256_file(dataset_root / LABEL_THRESHOLDS_FILENAME),
        "regime_thresholds_sha256": _sha256_file(dataset_root / REGIME_THRESHOLDS_FILENAME),
        "verification_sha256": _sha256_file(dataset_root / VERIFICATION_REPORT_FILENAME),
        "root_artifact_hashes": root_hashes,
        "day_hashes": {
            day_dir.name: _sha256_file(day_dir / FEATURES_FILENAME)
            for day_dir in day_dirs
        },
    }
    if write_report:
        _write_json_file(dataset_root / FREEZE_REPORT_FILENAME, report)
    return report


def build_feature_sets_v2(manifest: dict[str, Any]) -> dict[str, list[str]]:
    default_columns = list(manifest["default_model_feature_columns"])
    unpruned_columns = list(manifest.get("unpruned_default_model_feature_columns", default_columns))
    v1_default_columns = set(_load_v1_default_feature_columns())
    market_texture_features = list(manifest["feature_groups"]["market_texture_features"])
    cross_relation_features = list(manifest["feature_groups"].get("cross_relation_features", []))
    calendar_features = list(manifest["feature_groups"].get("calendar_expiry_features", []))
    regime_features = list(manifest["feature_groups"].get("regime_features", []))
    all_zscore_features = set(manifest["feature_groups"].get("zscore_features", []))
    available_columns = {
        column
        for columns in manifest.get("feature_groups", {}).values()
        if isinstance(columns, list)
        for column in columns
    }

    formal_raw = {
        column
        for column in market_texture_features
        if any(marker in column for marker in FORMAL_FRACTAL_MARKERS)
    }
    relational_clustering_raw = {
        column
        for column in market_texture_features
        if any(marker in column for marker in RELATIONAL_CLUSTERING_MARKERS)
    }
    formal_z = {f"z_{column}" for column in formal_raw}
    roughness_z = {f"z_{column}" for column in market_texture_features if "roughness" in column}
    relational_clustering_z = {f"z_{column}" for column in relational_clustering_raw}
    base_columns = _ordered_subset(
        unpruned_columns,
        set(unpruned_columns) & v1_default_columns,
    )
    base_set = set(base_columns)
    multiscale_default = [
        column for column in default_columns
        if _feature_family_name(column) == "multiscale_volatility" and column not in base_set
    ]
    clustering_default = [
        column for column in default_columns
        if _feature_family_name(column) == "clustering_relational" and column not in base_set
    ]
    cross_default = [
        column for column in default_columns
        if _feature_family_name(column) == "cross_relational" and column not in base_set
    ]
    def available_subset(columns: list[str]) -> list[str]:
        return [column for column in columns if column in available_columns]

    compact_cross_rel = list(
        dict.fromkeys(
            available_subset(
                [
            "dte_numeric",
            "is_expiry_day",
            "is_near_expiry",
            "weekday_1",
            "weekday_2",
            "weekday_3",
            "weekday_4",
            "weekday_5",
            "regime_code",
            "idx_logret_1",
            "call_logret_1",
            "put_logret_1",
            "idx_call_corr_20",
            "idx_put_corr_20",
            "call_put_corr_20",
            "idx_call_same_sign_share_20",
            "idx_put_opposite_sign_share_20",
            "call_put_opposite_sign_share_20",
            "idx_minus_call_bb9_pos",
            "idx_minus_put_bb9_pos",
            "put_minus_call_bb9_pos",
            "idx_minus_call_rsi9_pos",
            "idx_minus_put_rsi9_pos",
            "put_minus_call_rsi9_pos",
            "option_log_rv20_imbalance",
            "option_avg_log_rv20_minus_idx",
            "option_vol_accel_imbalance",
            "option_roughness_imbalance",
            "call_idx_beta_20",
            "put_idx_beta_20",
            "call_resid_vs_idx_1",
            "put_resid_vs_idx_1",
            "option_common_shock_1",
            "option_directional_spread_1",
                ]
            )
        )
    )
    compact_fractal = list(
        dict.fromkeys(
            available_subset(
                [
            "dte_numeric",
            "is_expiry_day",
            "is_near_expiry",
            "weekday_1",
            "weekday_2",
            "weekday_3",
            "weekday_4",
            "weekday_5",
            "regime_code",
            "idx_logret_1",
            "call_logret_1",
            "put_logret_1",
            "idx_rv_scale_slope_3_8_24",
            "call_rv_scale_slope_3_8_24",
            "put_rv_scale_slope_3_8_24",
            "call_minus_idx_rv_scale_slope",
            "put_minus_idx_rv_scale_slope",
            "call_minus_put_rv_scale_slope",
            "idx_hurst_q2_1m_30",
            "call_hurst_q2_1m_30",
            "put_hurst_q2_1m_30",
            "call_minus_idx_hurst_q2_1m_30",
            "put_minus_idx_hurst_q2_1m_30",
            "call_minus_put_hurst_q2_1m_30",
            "idx_dfa_alpha_1m_30",
            "call_dfa_alpha_1m_30",
            "put_dfa_alpha_1m_30",
            "idx_mfdfa_width_1m_30",
            "call_mfdfa_width_1m_30",
            "put_mfdfa_width_1m_30",
            "call_minus_put_delta_h_q1_q3_1m_30",
            "option_avg_hurst_q2_minus_idx",
            "option_mfdfa_width_imbalance",
                ]
            )
        )
    )
    compact_hybrid = list(
        dict.fromkeys(
            available_subset(
                [
            "dte_numeric",
            "is_expiry_day",
            "is_near_expiry",
            "weekday_1",
            "weekday_2",
            "weekday_3",
            "weekday_4",
            "weekday_5",
            "regime_code",
            "idx_logret_1",
            "call_logret_1",
            "put_logret_1",
            "idx_call_corr_20",
            "idx_put_corr_20",
            "call_put_corr_20",
            "idx_call_same_sign_share_20",
            "idx_put_opposite_sign_share_20",
            "call_put_opposite_sign_share_20",
            "idx_minus_call_bb9_pos",
            "idx_minus_call_rsi9_pos",
            "option_log_rv20_imbalance",
            "option_avg_log_rv20_minus_idx",
            "call_idx_beta_20",
            "put_idx_beta_20",
            "call_resid_vs_idx_1",
            "put_resid_vs_idx_1",
            "option_common_shock_1",
            "option_directional_spread_1",
            "idx_rv_scale_slope_3_8_24",
            "call_rv_scale_slope_3_8_24",
            "put_rv_scale_slope_3_8_24",
            "call_minus_idx_rv_scale_slope",
            "put_minus_idx_rv_scale_slope",
            "idx_hurst_q2_1m_30",
            "call_hurst_q2_1m_30",
                ]
            )
        )
    )

    feature_sets = {
        "full_v2_default": list(default_columns),
        "v2_full_gated_default": list(default_columns),
        "v2_compact_base": list(base_columns),
        "v2_base_plus_multiscale_rv": list(dict.fromkeys([*base_columns, *multiscale_default])),
        "v2_base_plus_acf_clustering": list(dict.fromkeys([*base_columns, *clustering_default])),
        "v2_base_plus_cross_relational": list(dict.fromkeys([*base_columns, *cross_default])),
        "v2_base_plus_formal_fractal": list(dict.fromkeys([*base_columns, *sorted(formal_z & all_zscore_features)])),
        "v2_base_plus_repaired_roughness": list(
            dict.fromkeys([*base_columns, *sorted(roughness_z & all_zscore_features)])
        ),
        "v2_plus_formal_fractal": list(dict.fromkeys([*default_columns, *sorted(formal_z & all_zscore_features)])),
        "v2_plus_repaired_roughness": list(dict.fromkeys([*default_columns, *sorted(roughness_z & all_zscore_features)])),
        "v2_no_relational_clustering": [column for column in default_columns if column not in relational_clustering_z],
        "v2_v1_compatible_features": list(base_columns),
        "compact_cross_rel_v1": compact_cross_rel,
        "compact_fractal_v1": compact_fractal,
        "compact_hybrid_v1": compact_hybrid,
        "stacked_hybrid_v1": list(compact_hybrid),
    }
    manifest_columns = set(available_columns)
    for name, columns in feature_sets.items():
        missing = sorted(set(columns) - manifest_columns)
        if missing:
            raise ValueError(f"Feature set {name} contains columns outside manifest groups: {missing[:5]}")
        if not columns:
            raise ValueError(f"Feature set {name} resolved to zero columns")
        forbidden = sorted(set(columns) & FORBIDDEN_DEFAULT_FEATURES)
        if forbidden:
            raise ValueError(f"Feature set {name} contains forbidden columns: {forbidden[:5]}")
    return feature_sets


def _default_ablation_feature_set_names_v2(feature_sets: dict[str, list[str]]) -> list[str]:
    ordered_names = [
        "v2_v1_compatible_features",
        "v2_base_plus_multiscale_rv",
        "v2_base_plus_acf_clustering",
        "v2_base_plus_cross_relational",
        "v2_base_plus_formal_fractal",
        "v2_base_plus_repaired_roughness",
    ]
    missing = [name for name in ordered_names if name not in feature_sets]
    if missing:
        raise ValueError(f"Missing required V2 ablation feature sets: {missing}")
    return ordered_names


def _resolve_experiment_stage_v2(
    *,
    label_mode: str,
    requested_stage: str,
) -> str:
    stage = str(requested_stage).lower()
    if stage not in EXPERIMENT_STAGE_CHOICES:
        raise ValueError(f"experiment_stage must be one of {EXPERIMENT_STAGE_CHOICES}")
    dynamic_labels = label_mode != "fixed"
    if stage == "auto":
        return "v2c" if dynamic_labels else "v2a"
    if stage == "v2a" and dynamic_labels:
        raise ValueError("V2a requires a dataset built with label_mode='fixed'")
    if stage in {"v2b", "v2c"} and not dynamic_labels:
        raise ValueError("V2b/V2c require a dataset built with a dynamic label_mode")
    return stage


def _format_experiment_stage(stage: str) -> str:
    lowered = stage.lower()
    return f"V{lowered[1:]}" if lowered.startswith("v") else stage


def _regime_lambda_grid_for_stage(*, smoke: bool, experiment_stage: str) -> list[float]:
    if experiment_stage in {"v2a", "v2b"}:
        return [0.0]
    return [0.0, 4.0] if smoke else [0.0, 1.0, 2.0, 4.0, 8.0, 16.0]


def _prepare_target_frame_v2(
    frame: pd.DataFrame,
    *,
    feature_columns: list[str],
    target: str,
) -> pd.DataFrame:
    config = TARGET_CONFIG[target]
    label_column = config["label_column"]
    next_ret_column = config["next_ret_column"]
    required_columns = [
        "DateTime",
        "trade_date",
        "minute_index",
        "split",
        "dte_numeric",
        "weekday_numeric",
        next_ret_column,
        label_column,
        *feature_columns,
        *REGIME_COLUMNS,
    ]
    required_columns = list(dict.fromkeys(required_columns))
    work = frame[required_columns].copy()
    work = work.loc[work[label_column].notna()].reset_index(drop=True)
    for column in feature_columns:
        if not np.isfinite(pd.to_numeric(work[column], errors="coerce")).all():
            raise ValueError(f"Feature column {column} contains non-finite values in target frame")
    for column in REGIME_COLUMNS:
        if not np.isfinite(pd.to_numeric(work[column], errors="coerce")).all():
            raise ValueError(f"Regime column {column} contains non-finite values in target frame")
    work = work.rename(
        columns={
            label_column: "y_true",
            next_ret_column: "next_ret",
        }
    )
    work["y_true"] = work["y_true"].astype(int)
    return work


def _regime_matrix(frame: pd.DataFrame) -> np.ndarray:
    return frame[REGIME_BUCKET_COLUMNS].to_numpy(dtype=np.float32, copy=True)


def _feature_group_for_distance(column: str) -> str:
    return _feature_family_name(column)


def _feature_weights_for_profile(feature_columns: list[str], profile: str) -> np.ndarray | None:
    if profile == "unweighted":
        return None
    if profile not in GROUP_WEIGHT_PROFILES:
        raise ValueError(f"Unsupported distance profile: {profile}")
    profile_multipliers = GROUP_WEIGHT_PROFILES[profile]
    groups: dict[str, list[int]] = {}
    for index, column in enumerate(feature_columns):
        groups.setdefault(_feature_group_for_distance(column), []).append(index)
    if not groups:
        return None
    multipliers = {
        group_name: float(profile_multipliers.get(group_name, 1.0))
        for group_name in groups
    }
    mean_multiplier = sum(multipliers.values()) / float(len(multipliers))
    if not np.isfinite(mean_multiplier) or mean_multiplier <= 0.0:
        raise ValueError(f"Invalid group-weight profile: {profile}")
    weights = np.zeros(len(feature_columns), dtype=np.float32)
    for group_name, indices in groups.items():
        normalized_multiplier = multipliers[group_name] / mean_multiplier
        weights[indices] = normalized_multiplier / float(len(indices))
    return weights


def _retrieval_candidates(include_group_weighted: bool = True) -> list[dict[str, str]]:
    candidates = [
        {"distance_mode": "lorentzian", "distance_profile": "unweighted", "vote_weighting": "uniform"},
        {"distance_mode": "manhattan", "distance_profile": "unweighted", "vote_weighting": "uniform"},
        {"distance_mode": "lorentzian", "distance_profile": "unweighted", "vote_weighting": "inverse_distance"},
    ]
    if include_group_weighted:
        for profile_name in GROUP_WEIGHT_PROFILES:
            candidates.append(
                {"distance_mode": "lorentzian", "distance_profile": profile_name, "vote_weighting": "uniform"}
            )
            candidates.append(
                {"distance_mode": "manhattan", "distance_profile": profile_name, "vote_weighting": "uniform"}
            )
    return candidates


def _selected_config_without_regime_lambda(selected: dict[str, Any]) -> dict[str, Any]:
    return {
        **selected,
        "regime_lambda": 0.0,
    }


def _validation_grid_rows_from_neighbor_labels_v2(
    *,
    neighbor_labels: np.ndarray,
    neighbor_distances: np.ndarray,
    y_validation: np.ndarray,
    target: str,
    feature_set_name: str,
    distance_mode: str,
    distance_profile: str,
    vote_weighting: str,
    candidate_spacing: int,
    regime_lambda: float,
    k_grid: list[int],
    vote_threshold_grid: list[int],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for k in k_grid:
        for vote_threshold in vote_threshold_grid:
            from lorentzian_v1 import _metric_value, _vote_from_neighbor_labels

            y_pred, _ = _vote_from_neighbor_labels(
                neighbor_labels,
                k=k,
                vote_threshold=vote_threshold,
                neighbor_distances=neighbor_distances,
                vote_weighting=vote_weighting,
            )
            covered = ~np.isnan(y_pred)
            if not covered.any():
                macro_f1 = float("nan")
                balanced_accuracy = float("nan")
            else:
                macro_f1 = _metric_value(
                    "macro_f1",
                    y_validation[covered],
                    y_pred[covered].astype(int),
                )
                balanced_accuracy = _metric_value(
                    "balanced_accuracy",
                    y_validation[covered],
                    y_pred[covered].astype(int),
                )
            rows.append(
                {
                    "target": target,
                    "feature_set": feature_set_name,
                    "distance_mode": distance_mode,
                    "distance_profile": distance_profile,
                    "vote_weighting": vote_weighting,
                    "candidate_spacing": candidate_spacing,
                    "regime_lambda": float(regime_lambda),
                    "k": k,
                    "vote_threshold": vote_threshold,
                    "macro_f1": macro_f1,
                    "balanced_accuracy": balanced_accuracy,
                }
            )
    return rows


def _build_validation_grids_for_targets_v2(
    frame: pd.DataFrame,
    *,
    feature_columns: list[str],
    targets: tuple[str, ...],
    feature_set_name: str,
    k_grid: list[int],
    vote_threshold_grid: list[int],
    candidate_spacing_grid: list[int],
    regime_lambda_grid: list[float],
    query_batch_size: int,
    reference_chunk_size: int,
    max_workers: int = 1,
    distance_device: str = "cpu",
    quiet: bool = False,
) -> pd.DataFrame:
    from lorentzian_v1 import _static_topk_neighbors

    target_frames = {
        target: _prepare_target_frame_v2(frame, feature_columns=feature_columns, target=target)
        for target in targets
    }
    split_frames = {
        target: {
            "train": target_frame.loc[target_frame["split"] == "train"].reset_index(drop=True),
            "validation": target_frame.loc[target_frame["split"] == "validation"].reset_index(drop=True),
        }
        for target, target_frame in target_frames.items()
    }
    for target, frames_by_split in split_frames.items():
        if frames_by_split["train"].empty or frames_by_split["validation"].empty:
            raise ValueError(f"Training and validation rows are required for target {target} model selection")

    validation_grid_rows: list[dict[str, Any]] = []

    retrieval_candidates = _retrieval_candidates(include_group_weighted=True)
    topk_cache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]] = {}
    for target in targets:
        target_work = split_frames[target]
        X_train = target_work["train"][feature_columns].to_numpy(dtype=np.float32)
        y_train = target_work["train"]["y_true"].astype(int).to_numpy()
        X_validation = target_work["validation"][feature_columns].to_numpy(dtype=np.float32)
        y_validation = target_work["validation"]["y_true"].astype(int).to_numpy()
        train_regime = _regime_matrix(target_work["train"])
        validation_regime = _regime_matrix(target_work["validation"])
        for candidate in retrieval_candidates:
            distance_mode = candidate["distance_mode"]
            distance_profile = candidate["distance_profile"]
            vote_weighting = candidate["vote_weighting"]
            feature_weights = _feature_weights_for_profile(feature_columns, distance_profile)
            lambda_values = regime_lambda_grid if distance_mode == "lorentzian" else [0.0]
            threshold_grid = [0] if vote_weighting == "inverse_distance" else vote_threshold_grid
            for candidate_spacing in candidate_spacing_grid:
                for regime_lambda in lambda_values:
                    cache_key = (
                        target,
                        distance_mode,
                        distance_profile,
                        candidate_spacing,
                        float(regime_lambda),
                    )
                    if cache_key not in topk_cache:
                        topk_cache[cache_key] = _static_topk_neighbors(
                            X_train,
                            X_validation,
                            k=max(k_grid),
                            candidate_spacing=candidate_spacing,
                            mode=distance_mode,
                            query_batch_size=query_batch_size,
                            reference_chunk_size=reference_chunk_size,
                            max_workers=max_workers,
                            distance_device=distance_device,
                            reference_regime_matrix=train_regime,
                            query_regime_matrix=validation_regime,
                            regime_lambda=float(regime_lambda),
                            feature_weights=feature_weights,
                        )
                    top_indices, top_distances = topk_cache[cache_key]
                    validation_grid_rows.extend(
                        _validation_grid_rows_from_neighbor_labels_v2(
                            neighbor_labels=y_train[top_indices],
                            neighbor_distances=top_distances,
                            y_validation=y_validation,
                            target=target,
                            feature_set_name=feature_set_name,
                            distance_mode=distance_mode,
                            distance_profile=distance_profile,
                            vote_weighting=vote_weighting,
                            candidate_spacing=candidate_spacing,
                            regime_lambda=float(regime_lambda),
                            k_grid=k_grid,
                            vote_threshold_grid=threshold_grid,
                        )
                    )
    return pd.DataFrame.from_records(validation_grid_rows)


def _select_best_validation_config_v2(grid: pd.DataFrame, target: str) -> dict[str, Any]:
    target_rows = grid.loc[grid["target"] == target].copy()
    if target_rows.empty:
        raise ValueError(f"No validation grid rows found for target {target}")
    ordered = target_rows.sort_values(
        by=["macro_f1", "balanced_accuracy", "distance_profile", "distance_mode", "vote_weighting", "regime_lambda", "k", "vote_threshold", "candidate_spacing"],
        ascending=[False, False, True, True, True, True, True, True, True],
        kind="stable",
    ).reset_index(drop=True)
    best = ordered.iloc[0]
    return {
        "target": target,
        "model": "lorentzian_knn",
        "feature_set": str(best["feature_set"]),
        "distance_mode": str(best["distance_mode"]),
        "distance_profile": str(best.get("distance_profile", "unweighted")),
        "vote_weighting": str(best.get("vote_weighting", "uniform")),
        "candidate_spacing": int(best["candidate_spacing"]),
        "regime_lambda": float(best["regime_lambda"]),
        "k": int(best["k"]),
        "vote_threshold": int(best["vote_threshold"]),
        "validation_macro_f1": float(best["macro_f1"]),
        "validation_balanced_accuracy": float(best["balanced_accuracy"]),
    }


def _score_bucket_series(score: pd.Series) -> pd.Series:
    abs_score = score.abs().fillna(-1.0)
    conditions = [
        abs_score < 2,
        abs_score < 4,
        abs_score < 8,
        abs_score < 12,
    ]
    choices = ["0-1", "2-3", "4-7", "8-11"]
    return pd.Series(np.select(conditions, choices, default="12+"), index=score.index)


def _score_bucket_accuracy(frame: pd.DataFrame, *, model: str, target: str) -> float:
    subset = frame.loc[
        (frame["stage"] == "test_primary")
        & (frame["target"] == target)
        & (frame["model"] == model)
        & frame["y_pred"].notna()
        & (frame["score"].abs() >= 12.0)
    ]
    if subset.empty:
        return float("nan")
    return float((subset["y_true"].astype(int) == subset["y_pred"].astype(int)).mean())


def _confidence_segment_rows(
    frame: pd.DataFrame,
    *,
    stage: str,
    target: str,
    model: str,
    feature_set: str | None,
) -> list[dict[str, Any]]:
    from lorentzian_v1 import _metric_value

    covered = frame.loc[frame["y_pred"].notna()].copy()
    if covered.empty:
        return []
    covered["gross_signal_return"] = covered["y_pred"].astype(float) * covered["next_ret"].astype(float)
    covered["score_bucket"] = _score_bucket_series(covered["score"])
    rows: list[dict[str, Any]] = []
    for bucket in ("0-1", "2-3", "4-7", "8-11", "12+"):
        group = covered.loc[covered["score_bucket"] == bucket]
        if group.empty:
            continue
        y_true = group["y_true"].astype(int).to_numpy()
        y_pred = group["y_pred"].astype(int).to_numpy()
        rows.append(
            {
                "stage": stage,
                "target": target,
                "model": model,
                "feature_set": feature_set or "",
                "diagnostic_type": "score_bucket",
                "segment_value": bucket,
                "rows": int(len(group.index)),
                "accuracy": _metric_value("accuracy", y_true, y_pred),
                "macro_f1": _metric_value("macro_f1", y_true, y_pred),
                "avg_gross_signal_return": float(group["gross_signal_return"].mean()),
                "non_neutral_prediction_rate": float((y_pred != 0).mean()),
            }
        )
    return rows


def _collect_prediction_outputs(
    *,
    prediction_frames: list[pd.DataFrame],
    metrics_rows: list[dict[str, Any]],
    confusion_rows: list[dict[str, Any]],
    return_rows: list[dict[str, Any]],
    segment_rows: list[dict[str, Any]],
    prediction_frame: pd.DataFrame,
    stage: str,
    target: str,
    model: str,
    feature_set: str | None,
    evaluation_mode: str,
    tau: float,
) -> None:
    prediction_frames.append(prediction_frame)
    metrics, confusion = compute_classification_metrics(
        prediction_frame,
        stage=stage,
        target=target,
        model=model,
        feature_set=feature_set,
        evaluation_mode=evaluation_mode,
    )
    metrics_rows.extend(metrics)
    confusion_rows.extend(confusion)
    grouped_returns, grouped_segments = compute_return_diagnostics(
        prediction_frame,
        stage=stage,
        target=target,
        model=model,
        feature_set=feature_set,
        tau=tau,
    )
    return_rows.extend(grouped_returns)
    segment_rows.extend(grouped_segments)
    segment_rows.extend(
        _confidence_segment_rows(
            prediction_frame,
            stage=stage,
            target=target,
            model=model,
            feature_set=feature_set,
        )
    )


def _model_artifact_v2(
    *,
    selected_config: dict[str, Any],
    feature_columns: list[str],
    regime_columns: list[str],
    reference_frame: pd.DataFrame,
) -> dict[str, Any]:
    return {
        "selected_config": selected_config,
        "feature_columns": feature_columns,
        "feature_weights": _feature_weights_for_profile(
            feature_columns,
            str(selected_config.get("distance_profile", "unweighted")),
        ),
        "regime_columns": regime_columns,
        "reference_matrix": reference_frame[feature_columns].to_numpy(dtype=np.float32, copy=True),
        "reference_regime_matrix": reference_frame[REGIME_BUCKET_COLUMNS].to_numpy(
            dtype=np.float32,
            copy=True,
        ),
        "reference_labels": reference_frame["y_true"].astype(np.int8).to_numpy(copy=True),
        "reference_metadata": reference_frame[["DateTime", "trade_date", "minute_index", "split"]].to_dict("records"),
    }


def _feature_ablation_summary_frame(
    metrics_frame: pd.DataFrame,
    *,
    primary_feature_set: str,
    ablation_feature_sets: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    metrics_of_interest = ("macro_f1", "accuracy", "balanced_accuracy", "class_0_recall")
    for target in ("call", "put"):
        for stage in ("validation", "test_primary"):
            for metric_name in metrics_of_interest:
                full_rows = metrics_frame.loc[
                    (metrics_frame["stage"] == stage)
                    & (metrics_frame["target"] == target)
                    & (metrics_frame["model"] == "lorentzian_knn")
                    & (metrics_frame["feature_set"] == primary_feature_set)
                    & (metrics_frame["metric_name"] == metric_name)
                ]
                if full_rows.empty:
                    continue
                full_value = float(full_rows.iloc[0]["metric_value"])
                for feature_set in ablation_feature_sets:
                    ablation_rows = metrics_frame.loc[
                        (metrics_frame["stage"] == stage)
                        & (metrics_frame["target"] == target)
                        & (metrics_frame["model"] == "lorentzian_knn_ablation")
                        & (metrics_frame["feature_set"] == feature_set)
                        & (metrics_frame["metric_name"] == metric_name)
                    ]
                    if ablation_rows.empty:
                        continue
                    ablation_value = float(ablation_rows.iloc[0]["metric_value"])
                    rows.append(
                        {
                            "target": target,
                            "stage": stage,
                            "metric_name": metric_name,
                            "primary_feature_set": primary_feature_set,
                            "ablation_feature_set": feature_set,
                            "primary_value": full_value,
                            "ablation_value": ablation_value,
                            "delta_ablation_minus_primary": ablation_value - full_value,
                        }
                    )
    return pd.DataFrame.from_records(rows)


def _regime_filter_diagnostics_frame(
    metrics_frame: pd.DataFrame,
    *,
    selected_models: dict[str, Any],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    metrics_of_interest = ("macro_f1", "accuracy", "balanced_accuracy", "class_0_recall")
    for target in ("call", "put"):
        for stage in ("validation", "test_primary", "test_train_only"):
            for metric_name in metrics_of_interest:
                soft_rows = metrics_frame.loc[
                    (metrics_frame["stage"] == stage)
                    & (metrics_frame["target"] == target)
                    & (metrics_frame["model"] == "lorentzian_knn")
                    & (metrics_frame["metric_name"] == metric_name)
                ]
                no_regime_rows = metrics_frame.loc[
                    (metrics_frame["stage"] == stage)
                    & (metrics_frame["target"] == target)
                    & (metrics_frame["model"] == "lorentzian_knn_no_regime")
                    & (metrics_frame["metric_name"] == metric_name)
                ]
                if soft_rows.empty or no_regime_rows.empty:
                    continue
                soft_value = float(soft_rows.iloc[0]["metric_value"])
                no_regime_value = float(no_regime_rows.iloc[0]["metric_value"])
                rows.append(
                    {
                        "target": target,
                        "stage": stage,
                        "metric_name": metric_name,
                        "selected_regime_lambda": float(selected_models[target]["regime_lambda"]),
                        "regime_soft_value": soft_value,
                        "no_regime_value": no_regime_value,
                        "delta_regime_minus_no_regime": soft_value - no_regime_value,
                    }
                )
    return pd.DataFrame.from_records(rows)


def _lookup_metric(
    metrics_frame: pd.DataFrame,
    *,
    stage: str,
    target: str,
    model: str,
    metric_name: str,
) -> float:
    rows = metrics_frame.loc[
        (metrics_frame["stage"] == stage)
        & (metrics_frame["target"] == target)
        & (metrics_frame["model"] == model)
        & (metrics_frame["metric_name"] == metric_name)
    ]
    if rows.empty:
        return float("nan")
    return float(rows.iloc[0]["metric_value"])


def _benchmark_comparison_scope(manifest: dict[str, Any]) -> dict[str, Any]:
    option_contract_handling = str(
        manifest.get("dataset_semantics", {}).get(
            "option_contract_handling",
            "rolling_atm",
        )
    )
    if option_contract_handling == "same_contract":
        return {
            "eligible": False,
            "reason": (
                "The current dataset uses same-contract option returns and labels, "
                "whereas the V1 benchmark uses rolling-ATM option contracts. "
                "Their target values are not comparable."
            ),
            "option_contract_handling": option_contract_handling,
        }
    return {
        "eligible": True,
        "reason": "The current dataset retains rolling-ATM option-contract semantics.",
        "option_contract_handling": option_contract_handling,
    }


def _empty_benchmark_comparison_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=BENCHMARK_COMPARISON_COLUMNS)


def _empty_statistical_checks_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=STATISTICAL_CHECK_COLUMNS)


def _comparison_frame_vs_v1(
    *,
    benchmark_run_root: Path,
    current_metrics_frame: pd.DataFrame,
    current_predictions_frame: pd.DataFrame,
) -> pd.DataFrame:
    benchmark_metrics = pd.read_csv(benchmark_run_root / METRICS_FILENAME)
    benchmark_predictions = pd.read_csv(
        benchmark_run_root / PREDICTIONS_TEST_PRIMARY_FILENAME,
        dtype={"DateTime": "string"},
        low_memory=False,
    )

    def mean_or_nan(values: list[float]) -> float:
        finite = [float(value) for value in values if not math.isnan(float(value))]
        if not finite:
            return float("nan")
        return float(np.mean(finite))

    rows: list[dict[str, Any]] = []
    for target in ("call", "put"):
        for metric_name in PRIMARY_COMPARISON_METRICS:
            v1_value = _lookup_metric(
                benchmark_metrics,
                stage="test_primary",
                target=target,
                model="lorentzian_knn",
                metric_name=metric_name,
            )
            v2_value = _lookup_metric(
                current_metrics_frame,
                stage="test_primary",
                target=target,
                model="lorentzian_knn",
                metric_name=metric_name,
            )
            rows.append(
                {
                    "target": target,
                    "metric_name": metric_name,
                    "v1_value": v1_value,
                    "v2_value": v2_value,
                    "delta_v2_minus_v1": v2_value - v1_value,
                }
            )
        v1_confidence = _score_bucket_accuracy(benchmark_predictions, model="lorentzian_knn", target=target)
        v2_confidence = _score_bucket_accuracy(current_predictions_frame, model="lorentzian_knn", target=target)
        rows.append(
            {
                "target": target,
                "metric_name": "score_bucket_12plus_accuracy",
                "v1_value": v1_confidence,
                "v2_value": v2_confidence,
                "delta_v2_minus_v1": v2_confidence - v1_confidence,
            }
        )
    for metric_name in (*PRIMARY_COMPARISON_METRICS, "score_bucket_12plus_accuracy"):
        target_rows = [row for row in rows if row["metric_name"] == metric_name]
        rows.append(
            {
                "target": "aggregate_avg",
                "metric_name": metric_name,
                "v1_value": mean_or_nan([row["v1_value"] for row in target_rows]),
                "v2_value": mean_or_nan([row["v2_value"] for row in target_rows]),
                "delta_v2_minus_v1": mean_or_nan([row["delta_v2_minus_v1"] for row in target_rows]),
            }
        )
    return pd.DataFrame.from_records(rows)


def _day_level_statistical_checks(
    *,
    benchmark_run_root: Path,
    current_predictions_frame: pd.DataFrame,
    bootstrap_samples: int = 1000,
) -> pd.DataFrame:
    from lorentzian_v1 import _metric_value

    benchmark_predictions = pd.read_csv(
        benchmark_run_root / PREDICTIONS_TEST_PRIMARY_FILENAME,
        dtype={"DateTime": "string"},
        low_memory=False,
    )
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(42)
    for target in ("call", "put"):
        v1 = benchmark_predictions.loc[
            (benchmark_predictions["stage"] == "test_primary")
            & (benchmark_predictions["target"] == target)
            & (benchmark_predictions["model"] == "lorentzian_knn")
            & benchmark_predictions["y_pred"].notna()
        ].copy()
        v2 = current_predictions_frame.loc[
            (current_predictions_frame["stage"] == "test_primary")
            & (current_predictions_frame["target"] == target)
            & (current_predictions_frame["model"] == "lorentzian_knn")
            & current_predictions_frame["y_pred"].notna()
        ].copy()
        day_deltas: list[float] = []
        for trade_date in sorted(set(v1["trade_date"].astype(str)) & set(v2["trade_date"].astype(str))):
            v1_day = v1.loc[v1["trade_date"].astype(str) == trade_date]
            v2_day = v2.loc[v2["trade_date"].astype(str) == trade_date]
            if v1_day.empty or v2_day.empty:
                continue
            v1_value = _metric_value("macro_f1", v1_day["y_true"].astype(int).to_numpy(), v1_day["y_pred"].astype(int).to_numpy())
            v2_value = _metric_value("macro_f1", v2_day["y_true"].astype(int).to_numpy(), v2_day["y_pred"].astype(int).to_numpy())
            if np.isfinite(v1_value) and np.isfinite(v2_value):
                day_deltas.append(float(v2_value - v1_value))
        deltas = np.asarray(day_deltas, dtype=np.float64)
        if deltas.size == 0:
            mean_delta = ci_low = ci_high = float("nan")
        else:
            samples = rng.choice(deltas, size=(bootstrap_samples, deltas.size), replace=True).mean(axis=1)
            mean_delta = float(deltas.mean())
            ci_low = float(np.quantile(samples, 0.025))
            ci_high = float(np.quantile(samples, 0.975))
        rows.append(
            {
                "target": target,
                "metric_name": "day_level_macro_f1_delta_v2_minus_v1",
                "days": int(deltas.size),
                "mean_delta": mean_delta,
                "bootstrap_ci_low": ci_low,
                "bootstrap_ci_high": ci_high,
            }
        )
    return pd.DataFrame.from_records(rows)


def _analysis_markdown_v2(
    *,
    run_id: str,
    selected_models: dict[str, Any],
    comparison_frame: pd.DataFrame,
    regime_filter_diagnostics: pd.DataFrame,
    benchmark_comparison: dict[str, Any],
) -> str:
    if not bool(benchmark_comparison.get("eligible", True)):
        return "\n".join(
            [
                "# V3 Contract-Aware Held-Out Test Results",
                "",
                f"## Run `{run_id}`",
                "",
                "- Evaluation scope: frozen V3 same-contract held-out test split.",
                f"- Cross-run comparison: **not performed**. {benchmark_comparison['reason']}",
                f"- CALL selected config: `k={selected_models['call']['k']}`, `vote_threshold={selected_models['call']['vote_threshold']}`, `candidate_spacing={selected_models['call']['candidate_spacing']}`, `regime_lambda={selected_models['call']['regime_lambda']}`",
                f"- PUT selected config: `k={selected_models['put']['k']}`, `vote_threshold={selected_models['put']['vote_threshold']}`, `candidate_spacing={selected_models['put']['candidate_spacing']}`, `regime_lambda={selected_models['put']['regime_lambda']}`",
                "",
                "See `metrics_test.csv`, `return_diagnostics.csv`, and "
                "`segment_diagnostics.csv` for the complete V3 evaluation.",
                "",
            ]
        )

    def comparison_value(target: str, metric_name: str, column: str) -> float:
        rows = comparison_frame.loc[
            (comparison_frame["target"] == target)
            & (comparison_frame["metric_name"] == metric_name)
        ]
        return float(rows.iloc[0][column]) if not rows.empty else float("nan")

    aggregate_macro_delta = comparison_value("aggregate_avg", "macro_f1", "delta_v2_minus_v1")
    call_macro_delta = comparison_value("call", "macro_f1", "delta_v2_minus_v1")
    put_macro_delta = comparison_value("put", "macro_f1", "delta_v2_minus_v1")
    call_neutral_delta = comparison_value("call", "class_0_recall", "delta_v2_minus_v1")
    put_neutral_delta = comparison_value("put", "class_0_recall", "delta_v2_minus_v1")
    promote = (
        aggregate_macro_delta >= 0.005
        and call_macro_delta >= -0.002
        and put_macro_delta >= -0.002
    )
    verdict = "PROMOTE V2" if promote else "KEEP V1 AS BENCHMARK"

    lines = [
        "# V2 Held-Out Test Results Analysis",
        "",
        f"## Run `{run_id}`",
        "",
        f"- Verdict: **{verdict}**",
        f"- Aggregate macro-F1 delta vs V1: `{aggregate_macro_delta:.4f}`",
        f"- CALL selected config: `k={selected_models['call']['k']}`, `vote_threshold={selected_models['call']['vote_threshold']}`, `candidate_spacing={selected_models['call']['candidate_spacing']}`, `regime_lambda={selected_models['call']['regime_lambda']}`",
        f"- PUT selected config: `k={selected_models['put']['k']}`, `vote_threshold={selected_models['put']['vote_threshold']}`, `candidate_spacing={selected_models['put']['candidate_spacing']}`, `regime_lambda={selected_models['put']['regime_lambda']}`",
        "",
        "## Test Primary Comparison",
        "",
        "| Target | V1 Macro-F1 | V2 Macro-F1 | Delta | V1 Neutral Recall | V2 Neutral Recall | Delta |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for target in ("call", "put"):
        lines.append(
            "| {target} | {v1_macro:.4f} | {v2_macro:.4f} | {macro_delta:.4f} | {v1_neutral:.4f} | {v2_neutral:.4f} | {neutral_delta:.4f} |".format(
                target=target,
                v1_macro=comparison_value(target, "macro_f1", "v1_value"),
                v2_macro=comparison_value(target, "macro_f1", "v2_value"),
                macro_delta=comparison_value(target, "macro_f1", "delta_v2_minus_v1"),
                v1_neutral=comparison_value(target, "class_0_recall", "v1_value"),
                v2_neutral=comparison_value(target, "class_0_recall", "v2_value"),
                neutral_delta=comparison_value(target, "class_0_recall", "delta_v2_minus_v1"),
            )
        )
    lines.extend(
        [
            "",
            "## Regime Filter Effect",
            "",
            "| Target | Validation Macro-F1 Delta | Test Primary Macro-F1 Delta |",
            "|---|---:|---:|",
        ]
    )
    for target in ("call", "put"):
        validation_rows = regime_filter_diagnostics.loc[
            (regime_filter_diagnostics["target"] == target)
            & (regime_filter_diagnostics["stage"] == "validation")
            & (regime_filter_diagnostics["metric_name"] == "macro_f1")
        ]
        test_rows = regime_filter_diagnostics.loc[
            (regime_filter_diagnostics["target"] == target)
            & (regime_filter_diagnostics["stage"] == "test_primary")
            & (regime_filter_diagnostics["metric_name"] == "macro_f1")
        ]
        validation_delta = float(validation_rows.iloc[0]["delta_regime_minus_no_regime"]) if not validation_rows.empty else float("nan")
        test_delta = float(test_rows.iloc[0]["delta_regime_minus_no_regime"]) if not test_rows.empty else float("nan")
        lines.append(f"| {target} | {validation_delta:.4f} | {test_delta:.4f} |")
    lines.append("")
    return "\n".join(lines)


def _verify_saved_models_v2(run_root: Path) -> list[str]:
    issues: list[str] = []
    run_config = _read_json_file(run_root / RUN_CONFIG_FILENAME)
    predictions_frame = pd.read_csv(run_root / PREDICTIONS_FILENAME, dtype={"DateTime": "string"})
    dataset_root = Path(run_config["dataset_root"])
    bundle = load_feature_dataset(dataset_root)
    frame = bundle.frame.copy()
    if bool(run_config.get("smoke")):
        frame = _smoke_subset(frame, int(run_config.get("smoke_days_per_split", 1)))
    distance_device = str(run_config.get("resolved_distance_device", run_config.get("requested_distance_device", "cpu")))
    for target, filename in (("call", MODEL_CALL_FILENAME), ("put", MODEL_PUT_FILENAME)):
        payload = _load_model_artifact(run_root / filename)
        selected_config = payload.get("selected_config", {})
        feature_columns = list(payload.get("feature_columns", []))
        regime_columns = list(payload.get("regime_columns", []))
        try:
            validate_feature_columns(feature_columns, bundle.manifest)
        except Exception as exc:
            issues.append(f"{filename}: invalid feature_columns payload ({exc})")
            continue
        if regime_columns != REGIME_COLUMNS:
            issues.append(f"{filename}: unexpected regime_columns payload")
            continue
        reference_metadata = payload.get("reference_metadata", [])
        if not reference_metadata:
            issues.append(f"{filename}: missing reference_metadata payload")
            continue
        reference_splits = {str(item.get("split", "")) for item in reference_metadata}
        if reference_splits - {"train", "validation"}:
            issues.append(f"{filename}: reference_metadata includes unexpected split values")
        reference_regime = payload.get("reference_regime_matrix")
        reference_matrix = payload.get("reference_matrix")
        reference_labels = payload.get("reference_labels")
        if reference_regime is None or reference_matrix is None or reference_labels is None:
            issues.append(f"{filename}: missing reference arrays required for reproduction")
            continue
        if len(reference_metadata) != int(np.asarray(reference_labels).shape[0]):
            issues.append(f"{filename}: reference_metadata length does not match reference_labels")
        if np.asarray(reference_matrix).shape[0] != np.asarray(reference_regime).shape[0]:
            issues.append(f"{filename}: reference_matrix and reference_regime_matrix row mismatch")
        target_frame = _prepare_target_frame_v2(
            frame,
            feature_columns=feature_columns,
            target=target,
        )
        test_frame = target_frame.loc[target_frame["split"] == "test"].reset_index(drop=True)
        if test_frame.empty:
            issues.append(f"{filename}: empty test frame")
            continue
        stored = predictions_frame.loc[
            (predictions_frame["stage"] == "test_primary")
            & (predictions_frame["target"] == target)
            & (predictions_frame["model"] == "lorentzian_knn")
        ].reset_index(drop=True)
        if len(stored.index) != len(test_frame.index):
            issues.append(f"{filename}: stored prediction length mismatch")
            continue
        y_pred_new, score_new = _static_distance_predictions(
            payload["reference_matrix"],
            payload["reference_labels"],
            test_frame[feature_columns].to_numpy(dtype=np.float32),
            k=int(selected_config["k"]),
            vote_threshold=int(selected_config["vote_threshold"]),
            candidate_spacing=int(selected_config["candidate_spacing"]),
            mode=str(selected_config.get("distance_mode", "lorentzian")),
            query_batch_size=int(run_config.get("query_batch_size", 32)),
            reference_chunk_size=int(run_config.get("reference_chunk_size", 512)),
            max_workers=int(run_config.get("max_workers", 1)),
            distance_device=distance_device,
            reference_regime_matrix=payload["reference_regime_matrix"],
            query_regime_matrix=test_frame[REGIME_BUCKET_COLUMNS].to_numpy(dtype=np.float32),
            regime_lambda=float(selected_config.get("regime_lambda", 0.0)),
            feature_weights=payload.get("feature_weights"),
            vote_weighting=str(selected_config.get("vote_weighting", "uniform")),
        )
        if not np.array_equal(stored["y_pred"].to_numpy(dtype=np.float64), y_pred_new):
            issues.append(f"{filename}: reproduced test_primary predictions do not match stored y_pred")
        if not np.allclose(
            stored["score"].to_numpy(dtype=np.float64),
            score_new,
            atol=1e-12,
            equal_nan=True,
        ):
            issues.append(f"{filename}: reproduced test_primary scores do not match stored score")
    return issues


def verify_training_run_v2(run_root: Path) -> dict[str, Any]:
    issues: list[str] = []
    if not run_root.exists():
        return {
            "summary": {
                "run_root": str(run_root),
                "issues_count": 1,
                "metrics_rows": 0,
                "prediction_rows": 0,
            },
            "issues": [f"Run root does not exist: {run_root}"],
        }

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
        V2_VS_V1_COMPARISON_FILENAME,
        REGIME_FILTER_DIAGNOSTICS_FILENAME,
        FEATURE_ABLATION_SUMMARY_FILENAME,
        STATISTICAL_CHECKS_FILENAME,
        V2_TEST_ANALYSIS_FILENAME,
    ]
    for filename in required_files:
        if not (run_root / filename).exists():
            issues.append(f"Missing artifact: {filename}")

    metrics_frame = pd.DataFrame()
    predictions_frame = pd.DataFrame()
    validation_grid = pd.DataFrame()
    comparison_frame = pd.DataFrame()
    selected_models: dict[str, Any] | None = None
    run_config: dict[str, Any] | None = None
    if (run_root / RUN_CONFIG_FILENAME).exists():
        run_config = _read_json_file(run_root / RUN_CONFIG_FILENAME)
    pipeline_mode = str(run_config.get("pipeline_mode", "legacy")) if run_config is not None else "legacy"
    if (run_root / VALIDATION_GRID_FILENAME).exists():
        validation_grid = _try_read_csv(run_root / VALIDATION_GRID_FILENAME, issues=issues)
    if (run_root / SELECTED_MODELS_FILENAME).exists():
        selected_models = _read_json_file(run_root / SELECTED_MODELS_FILENAME)
    if (run_root / METRICS_FILENAME).exists():
        metrics_frame = _try_read_csv(run_root / METRICS_FILENAME, issues=issues)
        missing = REQUIRED_METRIC_COLUMNS - set(metrics_frame.columns)
        if missing:
            issues.append(f"metrics.csv missing columns: {sorted(missing)}")
    if (run_root / PREDICTIONS_FILENAME).exists():
        predictions_frame = _try_read_csv(
            run_root / PREDICTIONS_FILENAME,
            issues=issues,
            dtype={"DateTime": "string"},
        )
        missing = REQUIRED_PREDICTION_COLUMNS - set(predictions_frame.columns)
        if missing:
            issues.append(f"predictions.csv missing columns: {sorted(missing)}")
    if (run_root / V2_VS_V1_COMPARISON_FILENAME).exists():
        comparison_frame = _try_read_csv(run_root / V2_VS_V1_COMPARISON_FILENAME, issues=issues)

    if not validation_grid.empty:
        if pipeline_mode == "recovery":
            pass
        else:
            required_grid_columns = {
                "target",
                "feature_set",
                "distance_mode",
                "distance_profile",
                "vote_weighting",
                "candidate_spacing",
                "regime_lambda",
                "k",
                "vote_threshold",
                "macro_f1",
                "balanced_accuracy",
            }
            missing = required_grid_columns - set(validation_grid.columns)
            if missing:
                issues.append(f"validation_grid.csv missing columns: {sorted(missing)}")
            feature_sets = set(validation_grid["feature_set"].astype(str).unique())
            if feature_sets != {"full_v2_default"}:
                issues.append(
                    f"validation_grid.csv should tune only full_v2_default, found {sorted(feature_sets)}"
                )
            if run_config is not None and "regime_lambda_grid" in run_config:
                observed = sorted(float(value) for value in validation_grid["regime_lambda"].dropna().unique())
                expected = sorted(float(value) for value in run_config["regime_lambda_grid"])
                if observed != expected:
                    issues.append(
                        "validation_grid.csv regime_lambda values do not match run_config regime_lambda_grid"
                    )

    if selected_models is not None:
        if pipeline_mode != "recovery":
            for target in ("call", "put"):
                payload = selected_models.get(target)
                if not isinstance(payload, dict):
                    issues.append(f"selected_models.json missing payload for target {target}")
                    continue
                if payload.get("feature_set") != "full_v2_default":
                    issues.append(
                        f"selected_models.json target {target} feature_set={payload.get('feature_set')} expected full_v2_default"
                    )
                if "regime_lambda" not in payload:
                    issues.append(f"selected_models.json target {target} missing regime_lambda")
                if "distance_profile" not in payload:
                    issues.append(f"selected_models.json target {target} missing distance_profile")
                if "vote_weighting" not in payload:
                    issues.append(f"selected_models.json target {target} missing vote_weighting")

    freeze_report: dict[str, Any] | None = None
    if (run_root / FREEZE_REPORT_FILENAME).exists():
        freeze_report = _read_json_file(run_root / FREEZE_REPORT_FILENAME)
    if freeze_report is not None:
        root_hashes = freeze_report.get("root_artifact_hashes")
        if not isinstance(root_hashes, dict):
            issues.append("freeze_report.json missing root_artifact_hashes")
        else:
            for artifact_name in (
                FEATURE_MANIFEST_FILENAME,
                LABEL_THRESHOLDS_FILENAME,
                VERIFICATION_REPORT_FILENAME,
                REGIME_THRESHOLDS_FILENAME,
            ):
                if artifact_name not in root_hashes:
                    issues.append(f"freeze_report.json missing root artifact hash for {artifact_name}")

    for filename in (MODEL_CALL_FILENAME, MODEL_PUT_FILENAME):
        path = run_root / filename
        if path.exists():
            try:
                payload = _load_model_artifact(path)
            except Exception as exc:  # pragma: no cover - defensive
                issues.append(f"Failed to load {filename}: {exc}")
                continue
            if pipeline_mode == "recovery":
                for required_key in ("feature_columns", "base_feature_columns", "regime_columns", "selected_config"):
                    if required_key not in payload:
                        issues.append(f"{filename} missing expected recovery key {required_key}")
            else:
                for required_key in ("feature_columns", "reference_matrix", "reference_regime_matrix", "regime_columns"):
                    if required_key not in payload:
                        issues.append(f"{filename} missing expected key {required_key}")

    benchmark_comparison = (
        run_config.get("benchmark_comparison", {}) if run_config is not None else {}
    )
    if bool(benchmark_comparison.get("eligible", True)) and not comparison_frame.empty:
        for target in ("call", "put", "aggregate_avg"):
            subset = comparison_frame.loc[
                (comparison_frame["target"] == target)
                & (comparison_frame["metric_name"] == "macro_f1")
            ]
            if subset.empty:
                issues.append(f"{V2_VS_V1_COMPARISON_FILENAME} missing macro_f1 row for {target}")

    confusion_dir = run_root / CONFUSION_MATRICES_DIRNAME
    if not confusion_dir.exists():
        issues.append(f"Missing confusion matrix directory: {confusion_dir}")
    elif not any(confusion_dir.glob("*.csv")):
        issues.append(f"No confusion matrix csv files found under {confusion_dir}")

    if pipeline_mode == "recovery":
        _verify_training_run_v2_recovery(
            run_root,
            issues=issues,
            metrics_frame=metrics_frame,
            predictions_frame=predictions_frame,
            validation_grid=validation_grid,
            comparison_frame=comparison_frame,
            selected_models=selected_models,
            run_config=run_config,
        )
    elif run_config is not None and not predictions_frame.empty:
        issues.extend(_verify_saved_models_v2(run_root))

    report = {
        "summary": {
            "run_root": str(run_root),
            "issues_count": len(issues),
            "metrics_rows": int(len(metrics_frame.index)),
            "prediction_rows": int(len(predictions_frame.index)),
        },
        "issues": issues,
    }
    _write_json_file(run_root / TRAINING_VERIFICATION_FILENAME, report)
    return report


def _resolve_pipeline_mode_v2(
    *,
    requested_pipeline_mode: str,
    resolved_experiment_stage: str,
    model_families: tuple[str, ...] | None,
    feature_bundles: tuple[str, ...] | None,
    vote_rule: str,
    use_idx_stack: bool,
) -> str:
    mode = str(requested_pipeline_mode).lower()
    if mode not in PIPELINE_MODE_CHOICES:
        raise ValueError(f"pipeline_mode must be one of {PIPELINE_MODE_CHOICES}")
    if mode != "auto":
        return mode
    if resolved_experiment_stage in {"v2b", "v2c"}:
        return "recovery"
    if model_families or feature_bundles or vote_rule not in {"", "auto", "legacy_signed_sum"} or use_idx_stack:
        return "recovery"
    return "legacy"


def _resolve_recovery_vote_rule(vote_rule: str) -> str:
    resolved = str(vote_rule).lower()
    if resolved not in VOTE_RULE_CHOICES:
        raise ValueError(f"vote_rule must be one of {VOTE_RULE_CHOICES}")
    return "class_vote" if resolved == "auto" else resolved


def _resolve_recovery_sequence(
    values: tuple[str, ...] | None,
    *,
    allowed: tuple[str, ...],
    default: tuple[str, ...],
    field_name: str,
) -> tuple[str, ...]:
    if values is None:
        return default
    resolved = tuple(str(value).strip() for value in values if str(value).strip())
    invalid = sorted(set(resolved) - set(allowed))
    if invalid:
        raise ValueError(f"{field_name} contains unsupported values: {invalid}")
    if not resolved:
        raise ValueError(f"{field_name} resolved to an empty selection")
    return resolved


def _prepare_idx_target_frame_v2(
    frame: pd.DataFrame,
    *,
    feature_columns: list[str],
) -> pd.DataFrame:
    required_columns = [
        "DateTime",
        "trade_date",
        "minute_index",
        "split",
        "dte_numeric",
        "weekday_numeric",
        "idx_next_ret",
        "idx_label",
        *feature_columns,
        *REGIME_COLUMNS,
    ]
    required_columns = list(dict.fromkeys(required_columns))
    work = frame[required_columns].copy()
    work = work.loc[work["idx_label"].notna()].reset_index(drop=True)
    for column in feature_columns:
        if not np.isfinite(pd.to_numeric(work[column], errors="coerce")).all():
            raise ValueError(f"Feature column {column} contains non-finite values in idx target frame")
    for column in REGIME_COLUMNS:
        if not np.isfinite(pd.to_numeric(work[column], errors="coerce")).all():
            raise ValueError(f"Regime column {column} contains non-finite values in idx target frame")
    work = work.rename(columns={"idx_label": "y_true", "idx_next_ret": "next_ret"})
    work["y_true"] = work["y_true"].astype(int)
    return work


def _fit_standard_scaler_dict(X: np.ndarray) -> dict[str, np.ndarray]:
    mean = X.mean(axis=0, dtype=np.float64)
    std = X.std(axis=0, dtype=np.float64)
    std = np.where(np.isfinite(std) & (std > 1e-12), std, 1.0)
    return {
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
    }


def _apply_standard_scaler_dict(X: np.ndarray, scaler: dict[str, np.ndarray] | None) -> np.ndarray:
    matrix = X.astype(np.float32, copy=True)
    if scaler is None:
        return matrix
    return ((matrix - scaler["mean"]) / scaler["std"]).astype(np.float32, copy=False)


def _probability_margin_from_proba(probabilities: np.ndarray) -> np.ndarray:
    if probabilities.size == 0:
        return np.zeros(probabilities.shape[0], dtype=np.float64)
    sorted_proba = np.sort(probabilities.astype(np.float64), axis=1)
    if sorted_proba.shape[1] == 1:
        return sorted_proba[:, -1]
    return sorted_proba[:, -1] - sorted_proba[:, -2]


def _aligned_probabilities(
    estimator: Any,
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if hasattr(estimator, "predict_proba"):
        raw = estimator.predict_proba(X)
        classes = getattr(estimator, "classes_", np.asarray(CLASS_LABELS))
        probabilities = np.zeros((X.shape[0], len(CLASS_LABELS)), dtype=np.float64)
        for idx, cls in enumerate(classes):
            label = int(cls)
            if label in CLASS_LABELS:
                probabilities[:, CLASS_LABELS.index(label)] = raw[:, idx]
    elif hasattr(estimator, "decision_function"):
        decision = estimator.decision_function(X)
        if np.asarray(decision).ndim == 1:
            decision = np.column_stack([-decision, np.zeros_like(decision), decision])
        shifted = decision - np.max(decision, axis=1, keepdims=True)
        exp_values = np.exp(shifted)
        probabilities = exp_values / np.clip(exp_values.sum(axis=1, keepdims=True), 1e-12, None)
    else:
        predicted = estimator.predict(X).astype(np.int64)
        probabilities = np.zeros((X.shape[0], len(CLASS_LABELS)), dtype=np.float64)
        for class_index, label in enumerate(CLASS_LABELS):
            probabilities[:, class_index] = (predicted == label).astype(np.float64)
    y_pred = np.asarray(CLASS_LABELS, dtype=np.int64)[np.argmax(probabilities, axis=1)]
    margin = _probability_margin_from_proba(probabilities)
    return y_pred.astype(np.float64), margin.astype(np.float64), probabilities


def _selected_model_name(selected_models: dict[str, Any], target: str) -> str:
    payload = selected_models[target]
    return str(payload.get("model", payload.get("model_family", "")))


def _comparison_frame_vs_v1_recovery(
    *,
    benchmark_run_root: Path,
    current_metrics_frame: pd.DataFrame,
    current_predictions_frame: pd.DataFrame,
    selected_models: dict[str, Any],
) -> pd.DataFrame:
    benchmark_metrics = pd.read_csv(benchmark_run_root / METRICS_FILENAME)
    benchmark_predictions = pd.read_csv(
        benchmark_run_root / PREDICTIONS_TEST_PRIMARY_FILENAME,
        dtype={"DateTime": "string"},
        low_memory=False,
    )

    def mean_or_nan(values: list[float]) -> float:
        finite = [float(value) for value in values if np.isfinite(float(value))]
        if not finite:
            return float("nan")
        return float(np.mean(finite))

    def high_confidence_accuracy(frame: pd.DataFrame, *, model: str, target: str) -> float:
        subset = frame.loc[
            (frame["stage"] == "test_primary")
            & (frame["target"] == target)
            & (frame["model"] == model)
            & frame["y_pred"].notna()
        ].copy()
        if subset.empty:
            return float("nan")
        if "confidence_score" in subset.columns and subset["confidence_score"].notna().any():
            confidence = subset["confidence_score"].abs().astype(float)
        else:
            confidence = subset["score"].abs().astype(float)
        threshold = float(confidence.quantile(0.9))
        covered = subset.loc[confidence >= threshold]
        if covered.empty:
            return float("nan")
        return float((covered["y_true"].astype(int) == covered["y_pred"].astype(int)).mean())

    rows: list[dict[str, Any]] = []
    for target in ("call", "put"):
        current_model = _selected_model_name(selected_models, target)
        for metric_name in PRIMARY_COMPARISON_METRICS:
            v1_value = _lookup_metric(
                benchmark_metrics,
                stage="test_primary",
                target=target,
                model="lorentzian_knn",
                metric_name=metric_name,
            )
            v2_value = _lookup_metric(
                current_metrics_frame,
                stage="test_primary",
                target=target,
                model=current_model,
                metric_name=metric_name,
            )
            rows.append(
                {
                    "target": target,
                    "metric_name": metric_name,
                    "v1_value": v1_value,
                    "v2_value": v2_value,
                    "delta_v2_minus_v1": v2_value - v1_value,
                    "v2_model": current_model,
                    "v2_model_family": str(selected_models[target].get("model_family", current_model)),
                    "feature_bundle": str(selected_models[target].get("feature_bundle", selected_models[target].get("feature_set", ""))),
                }
            )
        v1_confidence = high_confidence_accuracy(benchmark_predictions, model="lorentzian_knn", target=target)
        v2_confidence = high_confidence_accuracy(current_predictions_frame, model=current_model, target=target)
        rows.append(
            {
                "target": target,
                "metric_name": "top_decile_confidence_accuracy",
                "v1_value": v1_confidence,
                "v2_value": v2_confidence,
                "delta_v2_minus_v1": v2_confidence - v1_confidence,
                "v2_model": current_model,
                "v2_model_family": str(selected_models[target].get("model_family", current_model)),
                "feature_bundle": str(selected_models[target].get("feature_bundle", selected_models[target].get("feature_set", ""))),
            }
        )
    for metric_name in (*PRIMARY_COMPARISON_METRICS, "top_decile_confidence_accuracy"):
        target_rows = [row for row in rows if row["metric_name"] == metric_name and row["target"] in {"call", "put"}]
        rows.append(
            {
                "target": "aggregate_avg",
                "metric_name": metric_name,
                "v1_value": mean_or_nan([row["v1_value"] for row in target_rows]),
                "v2_value": mean_or_nan([row["v2_value"] for row in target_rows]),
                "delta_v2_minus_v1": mean_or_nan([row["delta_v2_minus_v1"] for row in target_rows]),
                "v2_model": "selected_recovery_models",
                "v2_model_family": "mixed",
                "feature_bundle": "mixed",
            }
        )
    return pd.DataFrame.from_records(rows)


def _day_level_statistical_checks_recovery(
    *,
    benchmark_run_root: Path,
    current_predictions_frame: pd.DataFrame,
    selected_models: dict[str, Any],
    bootstrap_samples: int = 1000,
) -> pd.DataFrame:
    from lorentzian_v1 import _metric_value

    benchmark_predictions = pd.read_csv(
        benchmark_run_root / PREDICTIONS_TEST_PRIMARY_FILENAME,
        dtype={"DateTime": "string"},
        low_memory=False,
    )
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(42)
    for target in ("call", "put"):
        current_model = _selected_model_name(selected_models, target)
        v1 = benchmark_predictions.loc[
            (benchmark_predictions["stage"] == "test_primary")
            & (benchmark_predictions["target"] == target)
            & (benchmark_predictions["model"] == "lorentzian_knn")
            & benchmark_predictions["y_pred"].notna()
        ].copy()
        v2 = current_predictions_frame.loc[
            (current_predictions_frame["stage"] == "test_primary")
            & (current_predictions_frame["target"] == target)
            & (current_predictions_frame["model"] == current_model)
            & current_predictions_frame["y_pred"].notna()
        ].copy()
        day_deltas: list[float] = []
        for trade_date in sorted(set(v1["trade_date"].astype(str)) & set(v2["trade_date"].astype(str))):
            v1_day = v1.loc[v1["trade_date"].astype(str) == trade_date]
            v2_day = v2.loc[v2["trade_date"].astype(str) == trade_date]
            if v1_day.empty or v2_day.empty:
                continue
            v1_value = _metric_value("macro_f1", v1_day["y_true"].astype(int).to_numpy(), v1_day["y_pred"].astype(int).to_numpy())
            v2_value = _metric_value("macro_f1", v2_day["y_true"].astype(int).to_numpy(), v2_day["y_pred"].astype(int).to_numpy())
            if np.isfinite(v1_value) and np.isfinite(v2_value):
                day_deltas.append(float(v2_value - v1_value))
        deltas = np.asarray(day_deltas, dtype=np.float64)
        if deltas.size == 0:
            mean_delta = ci_low = ci_high = float("nan")
        else:
            samples = rng.choice(deltas, size=(bootstrap_samples, deltas.size), replace=True).mean(axis=1)
            mean_delta = float(deltas.mean())
            ci_low = float(np.quantile(samples, 0.025))
            ci_high = float(np.quantile(samples, 0.975))
        rows.append(
            {
                "target": target,
                "metric_name": "day_level_macro_f1_delta_v2_minus_v1",
                "days": int(deltas.size),
                "mean_delta": mean_delta,
                "bootstrap_ci_low": ci_low,
                "bootstrap_ci_high": ci_high,
                "v2_model": current_model,
            }
        )
    return pd.DataFrame.from_records(rows)


def _analysis_markdown_v2_recovery(
    *,
    run_id: str,
    selected_models: dict[str, Any],
    comparison_frame: pd.DataFrame,
    validation_grid: pd.DataFrame,
    continuity_note: str,
) -> str:
    def comparison_value(target: str, metric_name: str, column: str) -> float:
        rows = comparison_frame.loc[
            (comparison_frame["target"] == target)
            & (comparison_frame["metric_name"] == metric_name)
        ]
        return float(rows.iloc[0][column]) if not rows.empty else float("nan")

    def best_validation_value(target: str) -> float:
        rows = validation_grid.loc[validation_grid["target"] == target]
        return float(rows["macro_f1"].max()) if not rows.empty else float("nan")

    lines = [
        "# V2 Recovery Held-Out Continuity Analysis",
        "",
        f"## Run `{run_id}`",
        "",
        f"- Continuity benchmark note: {continuity_note}",
        f"- Aggregate macro-F1 delta vs V1: `{comparison_value('aggregate_avg', 'macro_f1', 'delta_v2_minus_v1'):.4f}`",
        "",
        "## Selected Models",
        "",
        "| Target | Model | Family | Feature Bundle | Vote Rule | Stack Source | Validation Macro-F1 | Test Macro-F1 |",
        "|---|---|---|---|---|---|---:|---:|",
    ]
    for target in ("call", "put"):
        payload = selected_models[target]
        lines.append(
            "| {target} | {model} | {family} | {bundle} | {vote_rule} | {stack_source} | {validation:.4f} | {test_macro:.4f} |".format(
                target=target,
                model=payload.get("model", ""),
                family=payload.get("model_family", ""),
                bundle=payload.get("feature_bundle", payload.get("feature_set", "")),
                vote_rule=payload.get("vote_rule", ""),
                stack_source=payload.get("stack_source", ""),
                validation=float(payload.get("validation_macro_f1", best_validation_value(target))),
                test_macro=comparison_value(target, "macro_f1", "v2_value"),
            )
        )
    lines.extend(
        [
            "",
            "## Test Primary Comparison",
            "",
            "| Target | V1 Macro-F1 | Recovery Macro-F1 | Delta | V1 Balanced Acc | Recovery Balanced Acc | Delta |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for target in ("call", "put"):
        lines.append(
            "| {target} | {v1_macro:.4f} | {v2_macro:.4f} | {macro_delta:.4f} | {v1_bal:.4f} | {v2_bal:.4f} | {bal_delta:.4f} |".format(
                target=target,
                v1_macro=comparison_value(target, "macro_f1", "v1_value"),
                v2_macro=comparison_value(target, "macro_f1", "v2_value"),
                macro_delta=comparison_value(target, "macro_f1", "delta_v2_minus_v1"),
                v1_bal=comparison_value(target, "balanced_accuracy", "v1_value"),
                v2_bal=comparison_value(target, "balanced_accuracy", "v2_value"),
                bal_delta=comparison_value(target, "balanced_accuracy", "delta_v2_minus_v1"),
            )
        )
    lines.append("")
    return "\n".join(lines)


def _verify_saved_models_v2_recovery(run_root: Path) -> list[str]:
    issues: list[str] = []
    run_config = _read_json_file(run_root / RUN_CONFIG_FILENAME)
    predictions_frame = pd.read_csv(run_root / PREDICTIONS_FILENAME, dtype={"DateTime": "string"}, low_memory=False)
    dataset_root = Path(run_config["dataset_root"])
    bundle = load_feature_dataset(dataset_root)
    frame = bundle.frame.copy()
    if bool(run_config.get("smoke")):
        frame = _smoke_subset(frame, int(run_config.get("smoke_days_per_split", 1)))

    def build_stack_columns(split_name: str, stack_metadata: dict[str, Any] | None) -> np.ndarray | None:
        if not stack_metadata:
            return None
        primary_payload = stack_metadata.get("primary_payload")
        if not isinstance(primary_payload, dict):
            raise ValueError("stack_metadata missing primary_payload")
        base_columns = list(primary_payload.get("base_feature_columns", []))
        scaler = primary_payload.get("scaler")
        estimator = primary_payload.get("estimator")
        if estimator is None:
            raise ValueError("stack primary payload missing estimator")
        idx_target_frame = _prepare_idx_target_frame_v2(frame, feature_columns=base_columns)
        idx_split_frame = idx_target_frame.loc[idx_target_frame["split"] == ("test" if split_name.startswith("test") else split_name)].reset_index(drop=True)
        base_matrix = idx_split_frame[base_columns].to_numpy(dtype=np.float32, copy=True)
        base_matrix = _apply_standard_scaler_dict(base_matrix, scaler)
        _, _, probabilities = _aligned_probabilities(estimator, base_matrix)
        idx_pred_class = np.asarray(CLASS_LABELS, dtype=np.int64)[np.argmax(probabilities, axis=1)].astype(np.float32)
        return np.column_stack([probabilities.astype(np.float32), idx_pred_class])

    distance_device = str(run_config.get("resolved_distance_device", run_config.get("requested_distance_device", "cpu")))
    for target, filename in (("call", MODEL_CALL_FILENAME), ("put", MODEL_PUT_FILENAME)):
        payload = _load_model_artifact(run_root / filename)
        selected_config = payload.get("selected_config", {})
        base_feature_columns = list(payload.get("base_feature_columns", payload.get("feature_columns", [])))
        final_feature_columns = list(payload.get("feature_columns", []))
        regime_columns = list(payload.get("regime_columns", []))
        try:
            validate_feature_columns(base_feature_columns, bundle.manifest, allow_any_manifest_group=True)
        except Exception as exc:
            issues.append(f"{filename}: invalid base_feature_columns payload ({exc})")
            continue
        if regime_columns != REGIME_COLUMNS:
            issues.append(f"{filename}: unexpected regime_columns payload")
            continue
        target_frame = _prepare_target_frame_v2(frame, feature_columns=base_feature_columns, target=target)
        test_frame = target_frame.loc[target_frame["split"] == "test"].reset_index(drop=True)
        if test_frame.empty:
            issues.append(f"{filename}: empty test frame")
            continue
        stored = predictions_frame.loc[
            (predictions_frame["stage"] == "test_primary")
            & (predictions_frame["target"] == target)
            & (predictions_frame["model"] == str(selected_config.get("model", payload.get("model_family", ""))))
        ].reset_index(drop=True)
        if len(stored.index) != len(test_frame.index):
            issues.append(f"{filename}: stored prediction length mismatch")
            continue

        stack_matrix = build_stack_columns("test_primary", payload.get("stack_metadata"))
        base_matrix = test_frame[base_feature_columns].to_numpy(dtype=np.float32, copy=True)
        if stack_matrix is not None:
            query_matrix = np.column_stack([base_matrix, stack_matrix]).astype(np.float32, copy=False)
        else:
            query_matrix = base_matrix
        query_matrix = _apply_standard_scaler_dict(query_matrix, payload.get("scaler"))

        model_family = str(payload.get("model_family", selected_config.get("model_family", "")))
        if model_family in {"lorentzian_knn", "manhattan_knn"}:
            y_pred_new, score_new = _static_distance_predictions(
                payload["reference_matrix"],
                payload["reference_labels"],
                query_matrix,
                k=int(selected_config["k"]),
                vote_threshold=int(selected_config.get("vote_threshold", 0)),
                candidate_spacing=int(selected_config["candidate_spacing"]),
                mode="lorentzian" if model_family == "lorentzian_knn" else "manhattan",
                query_batch_size=int(run_config.get("query_batch_size", 32)),
                reference_chunk_size=int(run_config.get("reference_chunk_size", 512)),
                max_workers=int(run_config.get("max_workers", 1)),
                distance_device=distance_device,
                reference_regime_matrix=payload.get("reference_regime_matrix"),
                query_regime_matrix=test_frame[REGIME_BUCKET_COLUMNS].to_numpy(dtype=np.float32),
                regime_lambda=float(selected_config.get("regime_lambda", 0.0)),
                feature_weights=payload.get("feature_weights"),
                vote_weighting=str(selected_config.get("vote_weighting", "uniform")),
                vote_rule=str(selected_config.get("vote_rule", "class_vote")),
            )
        else:
            estimator = payload.get("estimator")
            if estimator is None:
                issues.append(f"{filename}: missing estimator payload for {model_family}")
                continue
            y_pred_new, score_new, _ = _aligned_probabilities(estimator, query_matrix)
        if not np.array_equal(stored["y_pred"].to_numpy(dtype=np.float64), y_pred_new):
            issues.append(f"{filename}: reproduced test_primary predictions do not match stored y_pred")
        if not np.allclose(
            stored["score"].to_numpy(dtype=np.float64),
            score_new,
            atol=1e-12,
            equal_nan=True,
        ):
            issues.append(f"{filename}: reproduced test_primary scores do not match stored score")
    return issues


def _verify_training_run_v2_recovery(
    run_root: Path,
    *,
    issues: list[str],
    metrics_frame: pd.DataFrame,
    predictions_frame: pd.DataFrame,
    validation_grid: pd.DataFrame,
    comparison_frame: pd.DataFrame,
    selected_models: dict[str, Any] | None,
    run_config: dict[str, Any] | None,
) -> None:
    optional_prediction_columns = {
        "model_family",
        "feature_bundle",
        "vote_rule",
        "stack_source",
        "confidence_score",
    }
    if not predictions_frame.empty:
        missing = optional_prediction_columns - set(predictions_frame.columns)
        if missing:
            issues.append(f"predictions.csv missing recovery columns: {sorted(missing)}")
    if not validation_grid.empty:
        required_grid_columns = {
            "target",
            "feature_set",
            "feature_bundle",
            "model",
            "model_family",
            "vote_rule",
            "stack_source",
            "macro_f1",
            "balanced_accuracy",
        }
        missing = required_grid_columns - set(validation_grid.columns)
        if missing:
            issues.append(f"validation_grid.csv missing recovery columns: {sorted(missing)}")
    if selected_models is not None:
        for target in ("call", "put"):
            payload = selected_models.get(target)
            if not isinstance(payload, dict):
                issues.append(f"selected_models.json missing payload for target {target}")
                continue
            for key in ("model", "model_family", "feature_bundle", "vote_rule", "stack_source"):
                if key not in payload:
                    issues.append(f"selected_models.json target {target} missing {key}")
            if str(payload.get("model_family", "")) in {"lorentzian_knn", "manhattan_knn"}:
                for key in ("k", "candidate_spacing", "regime_lambda"):
                    if key not in payload:
                        issues.append(f"selected_models.json target {target} missing {key}")
    if not comparison_frame.empty:
        for target in ("call", "put", "aggregate_avg"):
            subset = comparison_frame.loc[
                (comparison_frame["target"] == target)
                & (comparison_frame["metric_name"] == "macro_f1")
            ]
            if subset.empty:
                issues.append(f"{V2_VS_V1_COMPARISON_FILENAME} missing recovery macro_f1 row for {target}")
    if run_config is not None and not predictions_frame.empty:
        issues.extend(_verify_saved_models_v2_recovery(run_root))


def _train_lorentzian_suite_v2_recovery(
    *,
    dataset_root: Path,
    output_root: Path,
    benchmark_run_root: Path,
    run_id: str | None,
    smoke: bool,
    smoke_days_per_split: int,
    train_eval_rows: int | None,
    query_batch_size: int | None,
    reference_chunk_size: int | None,
    max_workers: int | None,
    distance_device: str,
    gpu_profile: str,
    require_gpu: bool,
    include_baselines: bool,
    include_ablations: bool,
    experiment_stage: str,
    quiet: bool,
    model_families: tuple[str, ...] | None,
    feature_bundles: tuple[str, ...] | None,
    vote_rule: str,
    use_idx_stack: bool,
) -> dict[str, Any]:
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier  # type: ignore
    from sklearn.neighbors import KNeighborsClassifier  # type: ignore

    t_total = time.perf_counter()
    _train_log(f"starting recovery smoke={smoke}", quiet)
    t_freeze = time.perf_counter()
    freeze_report = freeze_v2_dataset(
        dataset_root,
        write_report=True,
        expected_day_count=488 if not smoke else max(1, len(_feature_day_dirs(dataset_root))),
    )
    _train_log(f"freeze done ({time.perf_counter() - t_freeze:.2f}s)", quiet)
    bundle = load_feature_dataset(dataset_root)
    frame = bundle.frame.copy()
    if smoke:
        frame = _smoke_subset(frame, smoke_days_per_split)
        _train_log(f"smoke subset {len(frame)} rows", quiet)

    resolved_experiment_stage = _resolve_experiment_stage_v2(
        label_mode=str(bundle.manifest.get("label_mode", "fixed")),
        requested_stage=experiment_stage,
    )
    resolved_vote_rule = _resolve_recovery_vote_rule(vote_rule)
    feature_sets = build_feature_sets_v2(bundle.manifest)
    resolved_feature_bundles = _resolve_recovery_sequence(
        feature_bundles,
        allowed=tuple(feature_sets.keys()),
        default=RECOVERY_DEFAULT_FEATURE_BUNDLES,
        field_name="feature_bundles",
    )
    if "stacked_hybrid_v1" in resolved_feature_bundles:
        use_idx_stack = True
    if not use_idx_stack:
        resolved_feature_bundles = tuple(bundle_name for bundle_name in resolved_feature_bundles if bundle_name != "stacked_hybrid_v1")
    resolved_model_families = _resolve_recovery_sequence(
        model_families,
        allowed=RECOVERY_MODEL_FAMILY_CHOICES,
        default=RECOVERY_DEFAULT_MODEL_FAMILIES,
        field_name="model_families",
    )

    resolved_max_workers = (
        _default_training_workers(smoke=smoke)
        if max_workers is None
        else _resolve_max_workers(max_workers)
    )
    distance_backend = _resolve_distance_backend(distance_device)
    if require_gpu and distance_backend.resolved_device != "cuda":
        raise RuntimeError(
            "V2 recovery GPU-optimized training requires a working CUDA backend. "
            "Install requirements-gpu-cuda13.txt and run on the L4 instance with --distance-device cuda."
        )
    resolved_query_batch_size, resolved_reference_chunk_size = _resolve_v2_batch_sizes(
        gpu_profile=gpu_profile,
        query_batch_size=query_batch_size,
        reference_chunk_size=reference_chunk_size,
    )
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_root = output_root / run_id
    run_root.mkdir(parents=True, exist_ok=True)
    _train_log(
        f"recovery run_id={run_id} stage={_format_experiment_stage(resolved_experiment_stage)} "
        f"vote_rule={resolved_vote_rule} bundles={list(resolved_feature_bundles)} families={list(resolved_model_families)}",
        quiet,
    )

    k_grid = [8, 16] if smoke else [8, 16, 32, 64, 128]
    candidate_spacing_grid = [1, 4] if smoke else [1, 2, 4]
    legacy_vote_threshold_grid = [0] if resolved_vote_rule == "class_vote" else ([0, 1] if smoke else [0, 1, 2])
    regime_lambda_grid = _regime_lambda_grid_for_stage(
        smoke=smoke,
        experiment_stage=resolved_experiment_stage,
    )
    sklearn_weights = ("uniform", "distance")
    rf_grids = (
        [{"n_estimators": 120, "max_depth": 6, "min_samples_leaf": 12}]
        if smoke
        else [
            {"n_estimators": 200, "max_depth": 6, "min_samples_leaf": 10},
            {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 8},
        ]
    )
    hgb_grids = (
        [{"max_depth": 4, "learning_rate": 0.05, "max_leaf_nodes": 31}]
        if smoke
        else [
            {"max_depth": 4, "learning_rate": 0.05, "max_leaf_nodes": 31},
            {"max_depth": 6, "learning_rate": 0.05, "max_leaf_nodes": 63},
        ]
    )

    def fit_rf_model(X: np.ndarray, y: np.ndarray, *, config: dict[str, Any]) -> Any:
        model = RandomForestClassifier(
            n_estimators=int(config["n_estimators"]),
            max_depth=None if config["max_depth"] is None else int(config["max_depth"]),
            min_samples_leaf=int(config.get("min_samples_leaf", 1)),
            random_state=42,
            n_jobs=1,
        )
        model.fit(X, y)
        return model

    def fit_hgb_model(X: np.ndarray, y: np.ndarray, *, config: dict[str, Any]) -> Any:
        model = HistGradientBoostingClassifier(
            max_depth=int(config["max_depth"]),
            learning_rate=float(config["learning_rate"]),
            max_leaf_nodes=int(config["max_leaf_nodes"]),
            random_state=42,
        )
        model.fit(X, y)
        return model

    def fit_sklearn_knn(X: np.ndarray, y: np.ndarray, *, k: int, weights: str) -> Any:
        model = KNeighborsClassifier(
            n_neighbors=int(k),
            metric="manhattan",
            weights=weights,
        )
        model.fit(X, y)
        return model

    stack_cache: dict[str, Any] = {}
    prepared_assets: dict[tuple[str, str], dict[str, Any]] = {}
    knn_topk_cache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]] = {}
    model_cache: dict[tuple[Any, ...], Any] = {}

    def _prepare_split_frames(target_work: pd.DataFrame) -> dict[str, pd.DataFrame]:
        return {
            "train": target_work.loc[target_work["split"] == "train"].reset_index(drop=True),
            "validation": target_work.loc[target_work["split"] == "validation"].reset_index(drop=True),
            "train_validation": target_work.loc[target_work["split"].isin(["train", "validation"])].reset_index(drop=True),
            "test": target_work.loc[target_work["split"] == "test"].reset_index(drop=True),
        }

    def _build_idx_stack_payload() -> dict[str, Any]:
        cache_key = "idx_aux_rf"
        if cache_key in stack_cache:
            return stack_cache[cache_key]
        base_feature_columns = list(feature_sets["compact_cross_rel_v1"])
        idx_work = _prepare_idx_target_frame_v2(frame, feature_columns=base_feature_columns)
        split_frames = _prepare_split_frames(idx_work)
        train_frame = split_frames["train"]
        validation_frame = split_frames["validation"]
        train_validation_frame = split_frames["train_validation"]
        test_frame = split_frames["test"]
        scaler = _fit_standard_scaler_dict(train_frame[base_feature_columns].to_numpy(dtype=np.float32))

        def transform(work: pd.DataFrame) -> np.ndarray:
            return _apply_standard_scaler_dict(work[base_feature_columns].to_numpy(dtype=np.float32), scaler)

        X_train = transform(train_frame)
        y_train = train_frame["y_true"].to_numpy(dtype=np.int64)
        X_validation = transform(validation_frame)
        X_train_validation = transform(train_validation_frame)
        y_train_validation = train_validation_frame["y_true"].to_numpy(dtype=np.int64)
        X_test = transform(test_frame)

        oof_probabilities = np.full((X_train.shape[0], len(CLASS_LABELS)), 1.0 / float(len(CLASS_LABELS)), dtype=np.float64)
        train_days = list(train_frame["trade_date"].astype(str).drop_duplicates())
        if len(train_days) > 1:
            day_blocks = [list(block) for block in np.array_split(np.asarray(train_days, dtype=object), min(5, len(train_days))) if len(block) > 0]
            for block_index, day_block in enumerate(day_blocks):
                block_days = {str(day) for day in day_block}
                block_mask = train_frame["trade_date"].astype(str).isin(block_days).to_numpy()
                if block_index == 0:
                    continue
                prior_days = {str(day) for previous_block in day_blocks[:block_index] for day in previous_block}
                prior_mask = train_frame["trade_date"].astype(str).isin(prior_days).to_numpy()
                if not prior_mask.any():
                    continue
                model = fit_rf_model(
                    X_train[prior_mask],
                    y_train[prior_mask],
                    config={"n_estimators": 120 if smoke else 200, "max_depth": 6, "min_samples_leaf": 12 if smoke else 10},
                )
                _, _, probabilities = _aligned_probabilities(model, X_train[block_mask])
                oof_probabilities[block_mask] = probabilities

        idx_pred_train = np.asarray(CLASS_LABELS, dtype=np.int64)[np.argmax(oof_probabilities, axis=1)]
        train_model = fit_rf_model(
            X_train,
            y_train,
            config={"n_estimators": 120 if smoke else 200, "max_depth": 6, "min_samples_leaf": 12 if smoke else 10},
        )
        _, _, validation_probabilities = _aligned_probabilities(train_model, X_validation)
        _, _, test_train_only_probabilities = _aligned_probabilities(train_model, X_test)
        train_validation_model = fit_rf_model(
            X_train_validation,
            y_train_validation,
            config={"n_estimators": 120 if smoke else 200, "max_depth": 6, "min_samples_leaf": 12 if smoke else 10},
        )
        _, _, test_primary_probabilities = _aligned_probabilities(train_validation_model, X_test)

        def append_pred_class(probabilities: np.ndarray) -> np.ndarray:
            pred = np.asarray(CLASS_LABELS, dtype=np.int64)[np.argmax(probabilities, axis=1)].astype(np.float32)
            return np.column_stack([probabilities.astype(np.float32), pred])

        payload = {
            "train_frame": train_frame,
            "validation_frame": validation_frame,
            "train_validation_frame": train_validation_frame,
            "test_frame": test_frame,
            "train_stack": append_pred_class(oof_probabilities),
            "validation_stack": append_pred_class(validation_probabilities),
            "train_validation_stack": np.vstack(
                [append_pred_class(oof_probabilities), append_pred_class(validation_probabilities)]
            ),
            "test_primary_stack": append_pred_class(test_primary_probabilities),
            "test_train_only_stack": append_pred_class(test_train_only_probabilities),
            "stack_feature_names": ["p_idx_-1", "p_idx_0", "p_idx_1", "idx_pred_class"],
            "stack_source": "idx_aux_rf",
            "primary_payload": {
                "base_feature_columns": base_feature_columns,
                "feature_columns": base_feature_columns,
                "scaler": scaler,
                "estimator": train_validation_model,
                "model_family": "rf",
            },
        }
        stack_cache[cache_key] = payload
        return payload

    def get_target_assets(feature_bundle: str, target: str) -> dict[str, Any]:
        cache_key = (feature_bundle, target)
        if cache_key in prepared_assets:
            return prepared_assets[cache_key]
        base_bundle = "compact_hybrid_v1" if feature_bundle == "stacked_hybrid_v1" else feature_bundle
        base_feature_columns = list(feature_sets[base_bundle])
        target_work = _prepare_target_frame_v2(frame, feature_columns=base_feature_columns, target=target)
        split_frames = _prepare_split_frames(target_work)
        tau = float(bundle.thresholds[TARGET_CONFIG[target]["threshold_key"]])
        stack_metadata = None
        stack_source = ""
        final_feature_columns = list(base_feature_columns)

        split_matrices: dict[str, np.ndarray] = {
            split_name: split_frame[base_feature_columns].to_numpy(dtype=np.float32, copy=True)
            for split_name, split_frame in split_frames.items()
        }
        if feature_bundle == "stacked_hybrid_v1":
            stack_payload = _build_idx_stack_payload()
            for split_name in ("train", "validation", "train_validation", "test"):
                idx_frame_key = f"{split_name}_frame" if f"{split_name}_frame" in stack_payload else f"{split_name}_frame"
                compare_frame = stack_payload["test_frame"] if split_name == "test" else stack_payload[f"{split_name}_frame"]
                if not _same_row_identity(split_frames["test" if split_name == "test" else split_name], compare_frame):
                    raise ValueError(f"Index stack row identity mismatch for split {split_name}")
            final_feature_columns = [*base_feature_columns, *stack_payload["stack_feature_names"]]
            split_matrices["train"] = np.column_stack([split_matrices["train"], stack_payload["train_stack"]]).astype(np.float32)
            split_matrices["validation"] = np.column_stack([split_matrices["validation"], stack_payload["validation_stack"]]).astype(np.float32)
            split_matrices["train_validation"] = np.column_stack(
                [split_matrices["train_validation"], stack_payload["train_validation_stack"]]
            ).astype(np.float32)
            split_matrices["test_primary"] = np.column_stack([split_matrices["test"], stack_payload["test_primary_stack"]]).astype(np.float32)
            split_matrices["test_train_only"] = np.column_stack([split_matrices["test"], stack_payload["test_train_only_stack"]]).astype(np.float32)
            stack_metadata = {
                "stack_source": stack_payload["stack_source"],
                "stack_feature_names": stack_payload["stack_feature_names"],
                "primary_payload": stack_payload["primary_payload"],
            }
            stack_source = stack_payload["stack_source"]
        else:
            split_matrices["test_primary"] = split_matrices["test"].copy()
            split_matrices["test_train_only"] = split_matrices["test"].copy()

        use_scaler = feature_bundle != "full_v2_default"
        scaler = _fit_standard_scaler_dict(split_matrices["train"]) if use_scaler else None
        assets = {
            "feature_bundle": feature_bundle,
            "base_feature_columns": base_feature_columns,
            "feature_columns": final_feature_columns,
            "target_work": target_work,
            "train_frame": split_frames["train"],
            "validation_frame": split_frames["validation"],
            "train_validation_frame": split_frames["train_validation"],
            "test_frame": split_frames["test"],
            "X_train": _apply_standard_scaler_dict(split_matrices["train"], scaler),
            "y_train": split_frames["train"]["y_true"].to_numpy(dtype=np.int64),
            "train_regime": _regime_matrix(split_frames["train"]),
            "X_validation": _apply_standard_scaler_dict(split_matrices["validation"], scaler),
            "y_validation": split_frames["validation"]["y_true"].to_numpy(dtype=np.int64),
            "validation_regime": _regime_matrix(split_frames["validation"]),
            "X_train_validation": _apply_standard_scaler_dict(split_matrices["train_validation"], scaler),
            "y_train_validation": split_frames["train_validation"]["y_true"].to_numpy(dtype=np.int64),
            "train_validation_regime": _regime_matrix(split_frames["train_validation"]),
            "X_test_primary": _apply_standard_scaler_dict(split_matrices["test_primary"], scaler),
            "X_test_train_only": _apply_standard_scaler_dict(split_matrices["test_train_only"], scaler),
            "test_regime": _regime_matrix(split_frames["test"]),
            "tau": tau,
            "scaler": scaler,
            "stack_metadata": stack_metadata,
            "stack_source": stack_source,
            "test_raw_frame": split_frames["test"],
        }
        prepared_assets[cache_key] = assets
        return assets

    def append_validation_row(
        rows: list[dict[str, Any]],
        *,
        target: str,
        feature_bundle: str,
        model: str,
        model_family: str,
        vote_rule_name: str,
        stack_source: str,
        macro_f1: float,
        balanced_accuracy: float,
        extra: dict[str, Any],
    ) -> None:
        rows.append(
            {
                "target": target,
                "feature_set": feature_bundle,
                "feature_bundle": feature_bundle,
                "model": model,
                "model_family": model_family,
                "vote_rule": vote_rule_name,
                "stack_source": stack_source,
                "macro_f1": macro_f1,
                "balanced_accuracy": balanced_accuracy,
                **extra,
            }
        )

    def evaluate_metric_pair(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
        from lorentzian_v1 import _metric_value

        return (
            _metric_value("macro_f1", y_true.astype(int), y_pred.astype(int)),
            _metric_value("balanced_accuracy", y_true.astype(int), y_pred.astype(int)),
        )

    validation_rows: list[dict[str, Any]] = []
    for target in ("call", "put"):
        for feature_bundle in resolved_feature_bundles:
            assets = get_target_assets(feature_bundle, target)
            for model_family in resolved_model_families:
                stack_source = assets["stack_source"]
                if model_family in {"lorentzian_knn", "manhattan_knn"}:
                    candidates = [
                        candidate
                        for candidate in _retrieval_candidates(include_group_weighted=True)
                        if candidate["distance_mode"] == ("lorentzian" if model_family == "lorentzian_knn" else "manhattan")
                    ]
                    for candidate in candidates:
                        distance_mode = candidate["distance_mode"]
                        distance_profile = candidate["distance_profile"]
                        vote_weighting = candidate["vote_weighting"]
                        feature_weights = _feature_weights_for_profile(assets["feature_columns"], distance_profile)
                        lambda_values = regime_lambda_grid if model_family == "lorentzian_knn" else [0.0]
                        threshold_grid = [0] if resolved_vote_rule == "class_vote" or vote_weighting == "inverse_distance" else legacy_vote_threshold_grid
                        for candidate_spacing in candidate_spacing_grid:
                            for regime_lambda in lambda_values:
                                cache_key = (
                                    target,
                                    feature_bundle,
                                    model_family,
                                    distance_profile,
                                    vote_weighting,
                                    candidate_spacing,
                                    float(regime_lambda),
                                )
                                if cache_key not in knn_topk_cache:
                                    from lorentzian_v1 import _static_topk_neighbors

                                    knn_topk_cache[cache_key] = _static_topk_neighbors(
                                        assets["X_train"],
                                        assets["X_validation"],
                                        k=max(k_grid),
                                        candidate_spacing=candidate_spacing,
                                        mode=distance_mode,
                                        query_batch_size=resolved_query_batch_size,
                                        reference_chunk_size=resolved_reference_chunk_size,
                                        max_workers=resolved_max_workers,
                                        distance_device=distance_backend.resolved_device,
                                        reference_regime_matrix=assets["train_regime"],
                                        query_regime_matrix=assets["validation_regime"],
                                        regime_lambda=float(regime_lambda),
                                        feature_weights=feature_weights,
                                    )
                                top_indices, top_distances = knn_topk_cache[cache_key]
                                neighbor_labels = assets["y_train"][top_indices]
                                for k in k_grid:
                                    for vote_threshold in threshold_grid:
                                        y_pred, _ = _vote_from_neighbor_labels(
                                            neighbor_labels,
                                            k=k,
                                            vote_threshold=vote_threshold,
                                            neighbor_distances=top_distances,
                                            vote_weighting=vote_weighting,
                                            vote_rule=resolved_vote_rule,
                                        )
                                        macro_f1, balanced_accuracy = evaluate_metric_pair(assets["y_validation"], y_pred)
                                        append_validation_row(
                                            validation_rows,
                                            target=target,
                                            feature_bundle=feature_bundle,
                                            model=model_family,
                                            model_family=model_family,
                                            vote_rule_name=resolved_vote_rule,
                                            stack_source=stack_source,
                                            macro_f1=macro_f1,
                                            balanced_accuracy=balanced_accuracy,
                                            extra={
                                                "distance_mode": distance_mode,
                                                "distance_profile": distance_profile,
                                                "vote_weighting": vote_weighting,
                                                "candidate_spacing": int(candidate_spacing),
                                                "regime_lambda": float(regime_lambda),
                                                "k": int(k),
                                                "vote_threshold": int(vote_threshold),
                                                "weights": "",
                                                "n_estimators": np.nan,
                                                "max_depth": np.nan,
                                                "min_samples_leaf": np.nan,
                                                "learning_rate": np.nan,
                                                "max_leaf_nodes": np.nan,
                                            },
                                        )
                elif model_family == "sklearn_knn_manhattan":
                    for k in k_grid:
                        for weights in sklearn_weights:
                            model = fit_sklearn_knn(assets["X_train"], assets["y_train"], k=k, weights=weights)
                            y_pred, _, _ = _aligned_probabilities(model, assets["X_validation"])
                            macro_f1, balanced_accuracy = evaluate_metric_pair(assets["y_validation"], y_pred)
                            append_validation_row(
                                validation_rows,
                                target=target,
                                feature_bundle=feature_bundle,
                                model=model_family,
                                model_family=model_family,
                                vote_rule_name="class_vote",
                                stack_source=stack_source,
                                macro_f1=macro_f1,
                                balanced_accuracy=balanced_accuracy,
                                extra={
                                    "distance_mode": "manhattan",
                                    "distance_profile": "unweighted",
                                    "vote_weighting": "",
                                    "candidate_spacing": np.nan,
                                    "regime_lambda": 0.0,
                                    "k": int(k),
                                    "vote_threshold": 0,
                                    "weights": weights,
                                    "n_estimators": np.nan,
                                    "max_depth": np.nan,
                                    "min_samples_leaf": np.nan,
                                    "learning_rate": np.nan,
                                    "max_leaf_nodes": np.nan,
                                },
                            )
                elif model_family == "rf":
                    for config in rf_grids:
                        model = fit_rf_model(assets["X_train"], assets["y_train"], config=config)
                        y_pred, _, _ = _aligned_probabilities(model, assets["X_validation"])
                        macro_f1, balanced_accuracy = evaluate_metric_pair(assets["y_validation"], y_pred)
                        append_validation_row(
                            validation_rows,
                            target=target,
                            feature_bundle=feature_bundle,
                            model=model_family,
                            model_family=model_family,
                            vote_rule_name="class_vote",
                            stack_source=stack_source,
                            macro_f1=macro_f1,
                            balanced_accuracy=balanced_accuracy,
                            extra={
                                "distance_mode": "",
                                "distance_profile": "",
                                "vote_weighting": "",
                                "candidate_spacing": np.nan,
                                "regime_lambda": 0.0,
                                "k": np.nan,
                                "vote_threshold": 0,
                                "weights": "",
                                "n_estimators": int(config["n_estimators"]),
                                "max_depth": int(config["max_depth"]),
                                "min_samples_leaf": int(config["min_samples_leaf"]),
                                "learning_rate": np.nan,
                                "max_leaf_nodes": np.nan,
                            },
                        )
                elif model_family == "hgb":
                    for config in hgb_grids:
                        model = fit_hgb_model(assets["X_train"], assets["y_train"], config=config)
                        y_pred, _, _ = _aligned_probabilities(model, assets["X_validation"])
                        macro_f1, balanced_accuracy = evaluate_metric_pair(assets["y_validation"], y_pred)
                        append_validation_row(
                            validation_rows,
                            target=target,
                            feature_bundle=feature_bundle,
                            model=model_family,
                            model_family=model_family,
                            vote_rule_name="class_vote",
                            stack_source=stack_source,
                            macro_f1=macro_f1,
                            balanced_accuracy=balanced_accuracy,
                            extra={
                                "distance_mode": "",
                                "distance_profile": "",
                                "vote_weighting": "",
                                "candidate_spacing": np.nan,
                                "regime_lambda": 0.0,
                                "k": np.nan,
                                "vote_threshold": 0,
                                "weights": "",
                                "n_estimators": np.nan,
                                "max_depth": int(config["max_depth"]),
                                "min_samples_leaf": np.nan,
                                "learning_rate": float(config["learning_rate"]),
                                "max_leaf_nodes": int(config["max_leaf_nodes"]),
                            },
                        )
    validation_grid = pd.DataFrame.from_records(validation_rows)
    if validation_grid.empty:
        raise RuntimeError("Recovery validation grid resolved to zero rows")

    def select_best_recovery_config(target: str) -> dict[str, Any]:
        target_rows = validation_grid.loc[validation_grid["target"] == target].copy()
        if target_rows.empty:
            raise ValueError(f"No recovery validation rows found for target {target}")
        ordered = target_rows.sort_values(
            by=["macro_f1", "balanced_accuracy", "feature_bundle", "model_family"],
            ascending=[False, False, True, True],
            kind="stable",
        ).reset_index(drop=True)
        best = ordered.iloc[0].to_dict()
        selected = {key: (value.item() if isinstance(value, np.generic) else value) for key, value in best.items()}
        selected["validation_macro_f1"] = float(selected["macro_f1"])
        selected["validation_balanced_accuracy"] = float(selected["balanced_accuracy"])
        return selected

    selected_models = {target: select_best_recovery_config(target) for target in ("call", "put")}
    for target in ("call", "put"):
        selected = selected_models[target]
        _train_log(
            f"selected recovery {target}: model={selected['model']} bundle={selected['feature_bundle']} macro_f1={selected['validation_macro_f1']:.4f}",
            quiet,
        )

    metrics_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    return_rows: list[dict[str, Any]] = []
    segment_rows: list[dict[str, Any]] = []
    model_artifacts: dict[str, dict[str, Any]] = {}
    regime_diagnostic_rows: list[dict[str, Any]] = []

    def emit_prediction_frame(
        *,
        split_frame: pd.DataFrame,
        stage_name: str,
        evaluation_mode: str,
        target: str,
        model_name: str,
        assets: dict[str, Any],
        y_pred: np.ndarray,
        confidence: np.ndarray,
        selected_config: dict[str, Any],
    ) -> None:
        prediction_frame = _prediction_frame(
            split_frame,
            stage=stage_name,
            target=target,
            model=model_name,
            feature_set=str(selected_config.get("feature_bundle", selected_config.get("feature_set", ""))),
            evaluation_mode=evaluation_mode,
            y_pred=y_pred.astype(np.float64),
            score=confidence.astype(np.float64),
            candidate_spacing=None if not np.isfinite(pd.to_numeric(selected_config.get("candidate_spacing", np.nan), errors="coerce")) else int(selected_config["candidate_spacing"]),
            k=None if not np.isfinite(pd.to_numeric(selected_config.get("k", np.nan), errors="coerce")) else int(selected_config["k"]),
            vote_threshold=None if not np.isfinite(pd.to_numeric(selected_config.get("vote_threshold", np.nan), errors="coerce")) else int(selected_config["vote_threshold"]),
            model_family=str(selected_config.get("model_family", model_name)),
            feature_bundle=str(selected_config.get("feature_bundle", selected_config.get("feature_set", ""))),
            vote_rule=str(selected_config.get("vote_rule", "")),
            stack_source=assets["stack_source"],
            confidence_score=confidence.astype(np.float64),
        )
        _collect_prediction_outputs(
            prediction_frames=prediction_frames,
            metrics_rows=metrics_rows,
            confusion_rows=confusion_rows,
            return_rows=return_rows,
            segment_rows=segment_rows,
            prediction_frame=prediction_frame,
            stage=stage_name,
            target=target,
            model=model_name,
            feature_set=str(selected_config.get("feature_bundle", selected_config.get("feature_set", ""))),
            evaluation_mode=evaluation_mode,
            tau=float(assets["tau"]),
        )

    def evaluate_native_knn(target: str, selected_config: dict[str, Any], *, regime_override: float | None = None, model_name: str | None = None) -> None:
        assets = get_target_assets(str(selected_config["feature_bundle"]), target)
        model = str(model_name or selected_config["model"])
        mode = "lorentzian" if str(selected_config["model_family"]) == "lorentzian_knn" else "manhattan"
        regime_lambda = float(selected_config.get("regime_lambda", 0.0) if regime_override is None else regime_override)
        feature_weights = _feature_weights_for_profile(assets["feature_columns"], str(selected_config.get("distance_profile", "unweighted")))
        train_positions = np.arange(assets["X_train"].shape[0], dtype=np.int64)
        if train_eval_rows is not None and 0 < train_eval_rows < train_positions.shape[0]:
            train_positions = train_positions[-train_eval_rows:]
        y_pred_train, score_train = _walkforward_distance_predictions(
            assets["X_train"],
            assets["y_train"],
            eval_positions=train_positions,
            k=int(selected_config["k"]),
            vote_threshold=int(selected_config.get("vote_threshold", 0)),
            candidate_spacing=int(selected_config["candidate_spacing"]),
            mode=mode,
            reference_chunk_size=resolved_reference_chunk_size,
            query_batch_size=resolved_query_batch_size,
            max_workers=resolved_max_workers,
            quiet=quiet,
            distance_device=distance_backend.resolved_device,
            regime_matrix=assets["train_regime"],
            regime_lambda=regime_lambda,
            feature_weights=feature_weights,
            vote_weighting=str(selected_config.get("vote_weighting", "uniform")),
            vote_rule=str(selected_config.get("vote_rule", resolved_vote_rule)),
        )
        emit_prediction_frame(
            split_frame=assets["train_frame"].iloc[train_positions].reset_index(drop=True),
            stage_name="train_walkforward",
            evaluation_mode="walkforward",
            target=target,
            model_name=model,
            assets=assets,
            y_pred=y_pred_train,
            confidence=score_train,
            selected_config={**selected_config, "regime_lambda": regime_lambda},
        )
        y_pred_validation, score_validation = _static_distance_predictions(
            assets["X_train"],
            assets["y_train"],
            assets["X_validation"],
            k=int(selected_config["k"]),
            vote_threshold=int(selected_config.get("vote_threshold", 0)),
            candidate_spacing=int(selected_config["candidate_spacing"]),
            mode=mode,
            query_batch_size=resolved_query_batch_size,
            reference_chunk_size=resolved_reference_chunk_size,
            max_workers=resolved_max_workers,
            distance_device=distance_backend.resolved_device,
            reference_regime_matrix=assets["train_regime"],
            query_regime_matrix=assets["validation_regime"],
            regime_lambda=regime_lambda,
            feature_weights=feature_weights,
            vote_weighting=str(selected_config.get("vote_weighting", "uniform")),
            vote_rule=str(selected_config.get("vote_rule", resolved_vote_rule)),
        )
        emit_prediction_frame(
            split_frame=assets["validation_frame"],
            stage_name="validation",
            evaluation_mode="static_train_only",
            target=target,
            model_name=model,
            assets=assets,
            y_pred=y_pred_validation,
            confidence=score_validation,
            selected_config={**selected_config, "regime_lambda": regime_lambda},
        )
        for stage_name, evaluation_mode, X_reference, y_reference, reference_regime, X_query in (
            ("test_primary", "static_train_plus_validation", assets["X_train_validation"], assets["y_train_validation"], assets["train_validation_regime"], assets["X_test_primary"]),
            ("test_train_only", "static_train_only", assets["X_train"], assets["y_train"], assets["train_regime"], assets["X_test_train_only"]),
        ):
            y_pred_test, score_test = _static_distance_predictions(
                X_reference,
                y_reference,
                X_query,
                k=int(selected_config["k"]),
                vote_threshold=int(selected_config.get("vote_threshold", 0)),
                candidate_spacing=int(selected_config["candidate_spacing"]),
                mode=mode,
                query_batch_size=resolved_query_batch_size,
                reference_chunk_size=resolved_reference_chunk_size,
                max_workers=resolved_max_workers,
                distance_device=distance_backend.resolved_device,
                reference_regime_matrix=reference_regime,
                query_regime_matrix=assets["test_regime"],
                regime_lambda=regime_lambda,
                feature_weights=feature_weights,
                vote_weighting=str(selected_config.get("vote_weighting", "uniform")),
                vote_rule=str(selected_config.get("vote_rule", resolved_vote_rule)),
            )
            emit_prediction_frame(
                split_frame=assets["test_frame"],
                stage_name=stage_name,
                evaluation_mode=evaluation_mode,
                target=target,
                model_name=model,
                assets=assets,
                y_pred=y_pred_test,
                confidence=score_test,
                selected_config={**selected_config, "regime_lambda": regime_lambda},
            )
        if model == str(selected_config["model"]):
            reference_frame = assets["target_work"].loc[assets["target_work"]["split"].isin(["train", "validation"])].reset_index(drop=True)
            model_artifacts[target] = {
                "pipeline_mode": "recovery",
                "model_family": str(selected_config["model_family"]),
                "selected_config": {**selected_config, "regime_lambda": regime_lambda},
                "base_feature_columns": assets["base_feature_columns"],
                "feature_columns": assets["feature_columns"],
                "feature_weights": feature_weights,
                "regime_columns": REGIME_COLUMNS,
                "reference_matrix": assets["X_train_validation"],
                "reference_regime_matrix": assets["train_validation_regime"],
                "reference_labels": assets["y_train_validation"],
                "reference_metadata": reference_frame[["DateTime", "trade_date", "minute_index", "split"]].to_dict("records"),
                "scaler": assets["scaler"],
                "stack_metadata": assets["stack_metadata"],
            }

    def evaluate_estimator_family(target: str, selected_config: dict[str, Any]) -> None:
        assets = get_target_assets(str(selected_config["feature_bundle"]), target)
        model_name = str(selected_config["model"])
        config_key = (
            model_name,
            target,
            str(selected_config["feature_bundle"]),
            str(selected_config.get("weights", "")),
            int(selected_config["k"]) if np.isfinite(pd.to_numeric(selected_config.get("k", np.nan), errors="coerce")) else -1,
            int(selected_config["n_estimators"]) if np.isfinite(pd.to_numeric(selected_config.get("n_estimators", np.nan), errors="coerce")) else -1,
            int(selected_config["max_depth"]) if np.isfinite(pd.to_numeric(selected_config.get("max_depth", np.nan), errors="coerce")) else -1,
            int(selected_config["min_samples_leaf"]) if np.isfinite(pd.to_numeric(selected_config.get("min_samples_leaf", np.nan), errors="coerce")) else -1,
            float(selected_config["learning_rate"]) if np.isfinite(pd.to_numeric(selected_config.get("learning_rate", np.nan), errors="coerce")) else -1.0,
            int(selected_config["max_leaf_nodes"]) if np.isfinite(pd.to_numeric(selected_config.get("max_leaf_nodes", np.nan), errors="coerce")) else -1,
        )

        def fit_family(X: np.ndarray, y: np.ndarray) -> Any:
            model_key = (config_key, X.shape[0], int(np.sum(y)))
            if model_key in model_cache:
                return model_cache[model_key]
            if model_name == "sklearn_knn_manhattan":
                model = fit_sklearn_knn(X, y, k=int(selected_config["k"]), weights=str(selected_config.get("weights", "uniform")))
            elif model_name == "rf":
                model = fit_rf_model(
                    X,
                    y,
                    config={
                        "n_estimators": int(selected_config["n_estimators"]),
                        "max_depth": int(selected_config["max_depth"]),
                        "min_samples_leaf": int(selected_config["min_samples_leaf"]),
                    },
                )
            elif model_name == "hgb":
                model = fit_hgb_model(
                    X,
                    y,
                    config={
                        "max_depth": int(selected_config["max_depth"]),
                        "learning_rate": float(selected_config["learning_rate"]),
                        "max_leaf_nodes": int(selected_config["max_leaf_nodes"]),
                    },
                )
            else:
                raise ValueError(f"Unsupported estimator family: {model_name}")
            model_cache[model_key] = model
            return model

        train_model = fit_family(assets["X_train"], assets["y_train"])
        train_predictions, train_confidence, _ = _aligned_probabilities(train_model, assets["X_train"])
        emit_prediction_frame(
            split_frame=assets["train_frame"],
            stage_name="train_fit",
            evaluation_mode="fit_in_sample",
            target=target,
            model_name=model_name,
            assets=assets,
            y_pred=train_predictions,
            confidence=train_confidence,
            selected_config=selected_config,
        )
        validation_predictions, validation_confidence, _ = _aligned_probabilities(train_model, assets["X_validation"])
        emit_prediction_frame(
            split_frame=assets["validation_frame"],
            stage_name="validation",
            evaluation_mode="train_only_fit",
            target=target,
            model_name=model_name,
            assets=assets,
            y_pred=validation_predictions,
            confidence=validation_confidence,
            selected_config=selected_config,
        )
        train_validation_model = fit_family(assets["X_train_validation"], assets["y_train_validation"])
        for stage_name, evaluation_mode, model_fit, X_query in (
            ("test_primary", "train_plus_validation_fit", train_validation_model, assets["X_test_primary"]),
            ("test_train_only", "train_only_fit", train_model, assets["X_test_train_only"]),
        ):
            y_pred_test, confidence_test, _ = _aligned_probabilities(model_fit, X_query)
            emit_prediction_frame(
                split_frame=assets["test_frame"],
                stage_name=stage_name,
                evaluation_mode=evaluation_mode,
                target=target,
                model_name=model_name,
                assets=assets,
                y_pred=y_pred_test,
                confidence=confidence_test,
                selected_config=selected_config,
            )
        model_artifacts[target] = {
            "pipeline_mode": "recovery",
            "model_family": str(selected_config["model_family"]),
            "selected_config": selected_config,
            "base_feature_columns": assets["base_feature_columns"],
            "feature_columns": assets["feature_columns"],
            "regime_columns": REGIME_COLUMNS,
            "scaler": assets["scaler"],
            "stack_metadata": assets["stack_metadata"],
            "estimator": train_validation_model,
        }

    if include_baselines:
        _train_log("recovery baselines enabled: majority_class and persistence", quiet)

    for target in ("call", "put"):
        selected = selected_models[target]
        if str(selected["model_family"]) in {"lorentzian_knn", "manhattan_knn"}:
            evaluate_native_knn(target, selected)
            if str(selected["model_family"]) == "lorentzian_knn" and float(selected.get("regime_lambda", 0.0)) > 0.0:
                before_rows = len(metrics_rows)
                evaluate_native_knn(target, selected, regime_override=0.0, model_name="lorentzian_knn_no_regime")
                metrics_frame_tmp = _metrics_to_frame(metrics_rows[before_rows:])
                macro_rows = metrics_frame_tmp.loc[
                    (metrics_frame_tmp["stage"] == "test_primary")
                    & (metrics_frame_tmp["target"] == target)
                    & metrics_frame_tmp["metric_name"] == "macro_f1"
                ]
                if not macro_rows.empty:
                    no_regime_value = float(
                        macro_rows.loc[macro_rows["model"] == "lorentzian_knn_no_regime", "metric_value"].iloc[0]
                    )
                    selected_value = float(
                        macro_rows.loc[macro_rows["model"] == str(selected["model"]), "metric_value"].iloc[0]
                    )
                    regime_diagnostic_rows.append(
                        {
                            "target": target,
                            "stage": "test_primary",
                            "metric_name": "macro_f1",
                            "selected_regime_lambda": float(selected.get("regime_lambda", 0.0)),
                            "regime_soft_value": selected_value,
                            "no_regime_value": no_regime_value,
                            "delta_regime_minus_no_regime": selected_value - no_regime_value,
                        }
                    )
        else:
            evaluate_estimator_family(target, selected)

        if include_baselines:
            assets = get_target_assets(str(selected["feature_bundle"]), target)
            majority_train = _majority_class(assets["y_train"])
            majority_train_validation = _majority_class(assets["y_train_validation"])
            for stage_name, stage_frame, constant_value in (
                ("validation", assets["validation_frame"], majority_train),
                ("test_primary", assets["test_frame"], majority_train_validation),
                ("test_train_only", assets["test_frame"], majority_train),
            ):
                values = np.full(len(stage_frame.index), float(constant_value), dtype=np.float64)
                emit_prediction_frame(
                    split_frame=stage_frame,
                    stage_name=stage_name,
                    evaluation_mode="static_constant",
                    target=target,
                    model_name="majority_class",
                    assets=assets,
                    y_pred=values,
                    confidence=values,
                    selected_config={
                        "model": "majority_class",
                        "model_family": "baseline",
                        "feature_bundle": str(selected["feature_bundle"]),
                        "vote_rule": "",
                    },
                )
            train_predictions, train_scores = _persistence_predictions(assets["train_frame"]["y_true"].to_numpy(dtype=np.float64))
            emit_prediction_frame(
                split_frame=assets["train_frame"],
                stage_name="train_walkforward",
                evaluation_mode="walkforward",
                target=target,
                model_name="persistence",
                assets=assets,
                y_pred=train_predictions,
                confidence=train_scores,
                selected_config={
                    "model": "persistence",
                    "model_family": "baseline",
                    "feature_bundle": str(selected["feature_bundle"]),
                    "vote_rule": "",
                },
            )

    metrics_frame = _metrics_to_frame(metrics_rows)
    metrics_frame = _append_generalization_gap_metrics(metrics_frame)
    predictions_frame = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()
    confusion_frame = pd.DataFrame.from_records(confusion_rows)
    return_diagnostics_frame = pd.DataFrame.from_records(return_rows)
    segment_diagnostics_frame = pd.DataFrame.from_records(segment_rows)
    feature_ablation_summary = validation_grid[
        ["target", "feature_bundle", "model_family", "macro_f1", "balanced_accuracy"]
    ].copy()
    regime_filter_diagnostics = pd.DataFrame.from_records(regime_diagnostic_rows)
    comparison_frame = _comparison_frame_vs_v1_recovery(
        benchmark_run_root=benchmark_run_root,
        current_metrics_frame=metrics_frame,
        current_predictions_frame=predictions_frame,
        selected_models=selected_models,
    )
    statistical_checks_frame = _day_level_statistical_checks_recovery(
        benchmark_run_root=benchmark_run_root,
        current_predictions_frame=predictions_frame,
        selected_models=selected_models,
    )

    run_config = {
        "run_id": run_id,
        "dataset_root": str(dataset_root),
        "output_root": str(output_root),
        "benchmark_run_root": str(benchmark_run_root),
        "smoke": smoke,
        "smoke_days_per_split": smoke_days_per_split,
        "train_eval_rows": train_eval_rows,
        "query_batch_size": resolved_query_batch_size,
        "reference_chunk_size": resolved_reference_chunk_size,
        "max_workers": resolved_max_workers,
        "gpu_profile": gpu_profile,
        "require_gpu": require_gpu,
        "include_baselines": include_baselines,
        "include_ablations": include_ablations,
        "experiment_stage": _format_experiment_stage(resolved_experiment_stage),
        "label_mode": bundle.manifest.get("label_mode", "fixed"),
        "pipeline_mode": "recovery",
        "model_families": list(resolved_model_families),
        "feature_bundles": list(resolved_feature_bundles),
        "vote_rule": resolved_vote_rule,
        "use_idx_stack": use_idx_stack,
        "evaluation_protocol": "test_primary_exposed_continuity_benchmark",
        "default_model_feature_columns": int(len(bundle.manifest["default_model_feature_columns"])),
        "retrieval_candidates": _retrieval_candidates(include_group_weighted=True),
        "k_grid": k_grid,
        "vote_threshold_grid": legacy_vote_threshold_grid,
        "candidate_spacing_grid": candidate_spacing_grid,
        "regime_lambda_grid": regime_lambda_grid,
        "continuity_benchmark_note": "test_primary has been inspected during recovery and is reported as an exposed continuity benchmark, not a pristine final holdout.",
    }
    run_config.update(_distance_backend_to_config(distance_backend))

    _write_json_file(run_root / FREEZE_REPORT_FILENAME, freeze_report)
    _write_json_file(run_root / RUN_CONFIG_FILENAME, run_config)
    validation_grid.to_csv(run_root / VALIDATION_GRID_FILENAME, index=False)
    _write_json_file(run_root / SELECTED_MODELS_FILENAME, selected_models)
    metrics_frame.to_csv(run_root / METRICS_FILENAME, index=False)
    confusion_frame.to_csv(run_root / CONFUSION_MATRIX_FILENAME, index=False)
    predictions_frame.to_csv(run_root / PREDICTIONS_FILENAME, index=False)
    return_diagnostics_frame.to_csv(run_root / RETURN_DIAGNOSTICS_FILENAME, index=False)
    segment_diagnostics_frame.to_csv(run_root / SEGMENT_DIAGNOSTICS_FILENAME, index=False)
    feature_ablation_summary.to_csv(run_root / FEATURE_ABLATION_SUMMARY_FILENAME, index=False)
    regime_filter_diagnostics.to_csv(run_root / REGIME_FILTER_DIAGNOSTICS_FILENAME, index=False)
    comparison_frame.to_csv(run_root / V2_VS_V1_COMPARISON_FILENAME, index=False)
    statistical_checks_frame.to_csv(run_root / STATISTICAL_CHECKS_FILENAME, index=False)
    _write_stage_sliced_artifacts(run_root, metrics_frame, predictions_frame, confusion_frame)

    for target, filename in (("call", MODEL_CALL_FILENAME), ("put", MODEL_PUT_FILENAME)):
        _dump_model_artifact(run_root / filename, model_artifacts[target])

    analysis_markdown = _analysis_markdown_v2_recovery(
        run_id=run_id,
        selected_models=selected_models,
        comparison_frame=comparison_frame,
        validation_grid=validation_grid,
        continuity_note=str(run_config["continuity_benchmark_note"]),
    )
    (run_root / V2_TEST_ANALYSIS_FILENAME).write_text(analysis_markdown, encoding="utf-8")
    (run_root / RUN_SUMMARY_FILENAME).write_text(analysis_markdown, encoding="utf-8")

    verification_report = verify_training_run_v2(run_root)
    if verification_report["issues"]:
        raise RuntimeError(f"V2 recovery training run verification failed: {verification_report['summary']}")
    _train_log(f"recovery run complete ({time.perf_counter() - t_total:.2f}s)", quiet)
    return {
        "run_root": run_root,
        "freeze_report": freeze_report,
        "run_config": run_config,
        "selected_models": selected_models,
        "verification_report": verification_report,
        "metrics": metrics_frame,
    }


def train_lorentzian_suite_v2(
    *,
    dataset_root: Path = CANONICAL_FEATURE_V2_DATASET_ROOT,
    output_root: Path = CANONICAL_LC_V2_OUTPUT_ROOT,
    benchmark_run_root: Path = DEFAULT_V1_BENCHMARK_RUN_ROOT,
    run_id: str | None = None,
    smoke: bool = False,
    smoke_days_per_split: int = 5,
    train_eval_rows: int | None = None,
    query_batch_size: int | None = None,
    reference_chunk_size: int | None = None,
    max_workers: int | None = None,
    distance_device: str = "cuda",
    gpu_profile: str = "l4",
    require_gpu: bool = False,
    include_baselines: bool = False,
    include_ablations: bool = False,
    experiment_stage: str = "auto",
    pipeline_mode: str = "auto",
    model_families: tuple[str, ...] | None = None,
    feature_bundles: tuple[str, ...] | None = None,
    vote_rule: str = "auto",
    use_idx_stack: bool = False,
    quiet: bool = False,
) -> dict[str, Any]:
    manifest_path = dataset_root / FEATURE_MANIFEST_FILENAME
    manifest_label_mode = "fixed"
    if manifest_path.exists():
        manifest_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_label_mode = str(manifest_payload.get("label_mode", "fixed"))
    resolved_stage_for_mode = _resolve_experiment_stage_v2(
        label_mode=manifest_label_mode,
        requested_stage=experiment_stage,
    )
    resolved_pipeline_mode = _resolve_pipeline_mode_v2(
        requested_pipeline_mode=pipeline_mode,
        resolved_experiment_stage=resolved_stage_for_mode,
        model_families=model_families,
        feature_bundles=feature_bundles,
        vote_rule=vote_rule,
        use_idx_stack=use_idx_stack,
    )
    if resolved_pipeline_mode == "recovery":
        return _train_lorentzian_suite_v2_recovery(
            dataset_root=dataset_root,
            output_root=output_root,
            benchmark_run_root=benchmark_run_root,
            run_id=run_id,
            smoke=smoke,
            smoke_days_per_split=smoke_days_per_split,
            train_eval_rows=train_eval_rows,
            query_batch_size=query_batch_size,
            reference_chunk_size=reference_chunk_size,
            max_workers=max_workers,
            distance_device=distance_device,
            gpu_profile=gpu_profile,
            require_gpu=require_gpu,
            include_baselines=include_baselines,
            include_ablations=include_ablations,
            experiment_stage=experiment_stage,
            quiet=quiet,
            model_families=model_families,
            feature_bundles=feature_bundles,
            vote_rule=vote_rule,
            use_idx_stack=use_idx_stack,
        )
    t_total = time.perf_counter()
    _train_log(f"starting smoke={smoke}", quiet)
    t_freeze = time.perf_counter()
    freeze_report = freeze_v2_dataset(
        dataset_root,
        write_report=True,
        expected_day_count=488 if not smoke else max(1, len(_feature_day_dirs(dataset_root))),
    )
    _train_log(f"freeze done ({time.perf_counter() - t_freeze:.2f}s)", quiet)
    _train_log("loading feature dataset...", quiet)
    bundle = load_feature_dataset(dataset_root)
    frame = bundle.frame.copy()
    benchmark_comparison = _benchmark_comparison_scope(bundle.manifest)
    _train_log(f"loaded {len(frame)} rows", quiet)
    if smoke:
        frame = _smoke_subset(frame, smoke_days_per_split)
        _train_log(f"smoke subset {len(frame)} rows", quiet)

    resolved_max_workers = (
        _default_training_workers(smoke=smoke)
        if max_workers is None
        else _resolve_max_workers(max_workers)
    )
    distance_backend = _resolve_distance_backend(distance_device)
    if require_gpu and distance_backend.resolved_device != "cuda":
        raise RuntimeError(
            "V2 GPU-optimized training requires a working CUDA backend. "
            "Install requirements-gpu-cuda13.txt and run on the L4 instance with --distance-device cuda."
        )
    resolved_query_batch_size, resolved_reference_chunk_size = _resolve_v2_batch_sizes(
        gpu_profile=gpu_profile,
        query_batch_size=query_batch_size,
        reference_chunk_size=reference_chunk_size,
    )
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_root = output_root / run_id
    run_root.mkdir(parents=True, exist_ok=True)
    _train_log(
        f"run_id={run_id} workers={resolved_max_workers} distance_device={distance_backend.resolved_device} "
        f"query_batch_size={resolved_query_batch_size} reference_chunk_size={resolved_reference_chunk_size}",
        quiet,
    )

    feature_sets = build_feature_sets_v2(bundle.manifest)
    resolved_experiment_stage = _resolve_experiment_stage_v2(
        label_mode=str(bundle.manifest.get("label_mode", "fixed")),
        requested_stage=experiment_stage,
    )
    _train_log(
        f"experiment_stage={_format_experiment_stage(resolved_experiment_stage)} label_mode={bundle.manifest.get('label_mode', 'fixed')}",
        quiet,
    )
    tuning_feature_set_name = "full_v2_default"
    k_grid = [8, 16] if smoke else [8, 16, 32, 64, 128]
    vote_threshold_grid = [0, 1] if smoke else [0, 1, 2]
    candidate_spacing_grid = [1, 4] if smoke else [1, 2, 4]
    regime_lambda_grid = _regime_lambda_grid_for_stage(
        smoke=smoke,
        experiment_stage=resolved_experiment_stage,
    )
    ablation_feature_set_names = (
        _default_ablation_feature_set_names_v2(feature_sets)
        if include_ablations
        else []
    )

    feature_columns = feature_sets[tuning_feature_set_name]
    _train_log("building validation grids...", quiet)
    validation_grid = _build_validation_grids_for_targets_v2(
        frame,
        feature_columns=feature_columns,
        targets=("call", "put"),
        feature_set_name=tuning_feature_set_name,
        k_grid=k_grid,
        vote_threshold_grid=vote_threshold_grid,
        candidate_spacing_grid=candidate_spacing_grid,
        regime_lambda_grid=regime_lambda_grid,
        query_batch_size=resolved_query_batch_size,
        reference_chunk_size=resolved_reference_chunk_size,
        max_workers=resolved_max_workers,
        distance_device=distance_backend.resolved_device,
        quiet=quiet,
    )
    selected_models = {
        target: _select_best_validation_config_v2(validation_grid, target)
        for target in ("call", "put")
    }
    for target in ("call", "put"):
        cfg = selected_models[target]
        _train_log(
            f"selected {target}: k={cfg['k']} vote_threshold={cfg['vote_threshold']} spacing={cfg['candidate_spacing']} lambda={cfg['regime_lambda']} macro_f1={cfg['validation_macro_f1']:.4f}",
            quiet,
        )

    metrics_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    return_rows: list[dict[str, Any]] = []
    segment_rows: list[dict[str, Any]] = []

    prepared_assets: dict[tuple[str, str], dict[str, Any]] = {}

    def get_target_assets(feature_set_name: str, target: str) -> dict[str, Any]:
        key = (feature_set_name, target)
        if key in prepared_assets:
            return prepared_assets[key]
        feature_columns_local = feature_sets[feature_set_name]
        target_work = _prepare_target_frame_v2(frame, feature_columns=feature_columns_local, target=target)
        train_frame = target_work.loc[target_work["split"] == "train"].reset_index(drop=True)
        validation_frame = target_work.loc[target_work["split"] == "validation"].reset_index(drop=True)
        train_validation_frame = target_work.loc[
            target_work["split"].isin(["train", "validation"])
        ].reset_index(drop=True)
        test_frame = target_work.loc[target_work["split"] == "test"].reset_index(drop=True)
        tau = float(bundle.thresholds[TARGET_CONFIG[target]["threshold_key"]])
        prepared_assets[key] = {
            "feature_columns": feature_columns_local,
            "target_work": target_work,
            "train_frame": train_frame,
            "validation_frame": validation_frame,
            "train_validation_frame": train_validation_frame,
            "test_frame": test_frame,
            "X_train": train_frame[feature_columns_local].to_numpy(dtype=np.float32),
            "y_train": train_frame["y_true"].to_numpy(dtype=np.int64),
            "train_regime": _regime_matrix(train_frame),
            "X_validation": validation_frame[feature_columns_local].to_numpy(dtype=np.float32),
            "y_validation": validation_frame["y_true"].to_numpy(dtype=np.int64),
            "validation_regime": _regime_matrix(validation_frame),
            "X_train_validation": train_validation_frame[feature_columns_local].to_numpy(dtype=np.float32),
            "y_train_validation": train_validation_frame["y_true"].to_numpy(dtype=np.int64),
            "train_validation_regime": _regime_matrix(train_validation_frame),
            "X_test": test_frame[feature_columns_local].to_numpy(dtype=np.float32),
            "test_regime": _regime_matrix(test_frame),
            "tau": tau,
        }
        return prepared_assets[key]

    shareable_feature_sets: set[str] = set()
    for feature_set_name in set(ablation_feature_set_names) | {tuning_feature_set_name}:
        call_assets = get_target_assets(feature_set_name, "call")
        put_assets = get_target_assets(feature_set_name, "put")
        if all(
            _same_row_identity(call_assets[f"{split}_frame"], put_assets[f"{split}_frame"])
            for split in ("train", "validation", "test")
        ):
            shareable_feature_sets.add(feature_set_name)

    static_topk_cache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]] = {}
    walkforward_topk_cache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]] = {}

    def cache_scope(feature_set_name: str, target: str) -> tuple[str, str, str | None]:
        if feature_set_name in shareable_feature_sets:
            return ("shared", feature_set_name, None)
        return ("target", feature_set_name, target)

    def cached_static_distance_predictions(
        *,
        feature_set_name: str,
        target: str,
        stage_name: str,
        X_reference: np.ndarray,
        y_reference: np.ndarray,
        reference_regime: np.ndarray,
        X_query: np.ndarray,
        query_regime: np.ndarray,
        k: int,
        vote_threshold: int,
        candidate_spacing: int,
        mode: str,
        regime_lambda: float,
        distance_profile: str,
        vote_weighting: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        from lorentzian_v1 import _static_topk_neighbors, _vote_from_neighbor_labels

        scope = cache_scope(feature_set_name, target)
        key = (
            "static",
            *scope,
            stage_name,
            mode,
            distance_profile,
            vote_weighting,
            int(candidate_spacing),
            float(regime_lambda),
            int(k),
        )
        feature_weights = _feature_weights_for_profile(feature_sets[feature_set_name], distance_profile)
        if key not in static_topk_cache:
            static_topk_cache[key] = _static_topk_neighbors(
                X_reference,
                X_query,
                k=k,
                candidate_spacing=candidate_spacing,
                mode=mode,
                query_batch_size=resolved_query_batch_size,
                reference_chunk_size=resolved_reference_chunk_size,
                max_workers=resolved_max_workers,
                distance_device=distance_backend.resolved_device,
                reference_regime_matrix=reference_regime,
                query_regime_matrix=query_regime,
                regime_lambda=float(regime_lambda),
                feature_weights=feature_weights,
            )
        top_indices, top_distances = static_topk_cache[key]
        if top_indices.shape[1] == 0:
            return (
                np.full(X_query.shape[0], np.nan, dtype=np.float64),
                np.full(X_query.shape[0], np.nan, dtype=np.float64),
            )
        neighbor_labels = y_reference[top_indices]
        return _vote_from_neighbor_labels(
            neighbor_labels,
            k=k,
            vote_threshold=vote_threshold,
            neighbor_distances=top_distances,
            vote_weighting=vote_weighting,
        )

    def cached_walkforward_distance_predictions(
        *,
        feature_set_name: str,
        target: str,
        X: np.ndarray,
        y: np.ndarray,
        regime_matrix: np.ndarray,
        eval_positions: np.ndarray,
        k: int,
        vote_threshold: int,
        candidate_spacing: int,
        mode: str,
        regime_lambda: float,
        distance_profile: str,
        vote_weighting: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        key = (
            "walkforward",
            "target",
            feature_set_name,
            target,
            mode,
            distance_profile,
            vote_weighting,
            int(candidate_spacing),
            float(regime_lambda),
            int(k),
            int(vote_threshold),
            tuple(eval_positions.tolist()),
        )
        feature_columns_local = feature_sets[feature_set_name]
        feature_weights = _feature_weights_for_profile(feature_columns_local, distance_profile)
        if key not in walkforward_topk_cache:
            y_pred, score = _walkforward_distance_predictions(
                X,
                y,
                eval_positions=eval_positions,
                k=k,
                vote_threshold=vote_threshold,
                candidate_spacing=candidate_spacing,
                mode=mode,
                reference_chunk_size=resolved_reference_chunk_size,
                query_batch_size=resolved_query_batch_size,
                max_workers=resolved_max_workers,
                quiet=quiet,
                distance_device=distance_backend.resolved_device,
                regime_matrix=regime_matrix,
                regime_lambda=float(regime_lambda),
                feature_weights=feature_weights,
                vote_weighting=vote_weighting,
            )
            walkforward_topk_cache[key] = (y_pred, score)
        return walkforward_topk_cache[key]

    def evaluate_knn_variant(
        *,
        model_name: str,
        target: str,
        feature_set_name: str,
        mode: str,
        regime_lambda: float,
        distance_profile: str,
        vote_weighting: str,
        selected_config: dict[str, Any],
    ) -> None:
        assets = get_target_assets(feature_set_name, target)
        feature_columns_local = assets["feature_columns"]
        train_positions = np.arange(assets["X_train"].shape[0], dtype=np.int64)
        if train_eval_rows is not None and 0 < train_eval_rows < train_positions.shape[0]:
            train_positions = train_positions[-train_eval_rows:]

        y_pred_train, score_train = cached_walkforward_distance_predictions(
            feature_set_name=feature_set_name,
            target=target,
            X=assets["X_train"],
            y=assets["y_train"],
            regime_matrix=assets["train_regime"],
            eval_positions=train_positions,
            k=int(selected_config["k"]),
            vote_threshold=int(selected_config["vote_threshold"]),
            candidate_spacing=int(selected_config["candidate_spacing"]),
            mode=mode,
            regime_lambda=float(regime_lambda),
            distance_profile=distance_profile,
            vote_weighting=vote_weighting,
        )
        train_eval_frame = assets["train_frame"].iloc[train_positions].reset_index(drop=True)
        prediction_frame = _prediction_frame(
            train_eval_frame,
            stage="train_walkforward",
            target=target,
            model=model_name,
            feature_set=feature_set_name,
            evaluation_mode="walkforward",
            y_pred=y_pred_train,
            score=score_train,
            candidate_spacing=int(selected_config["candidate_spacing"]),
            k=int(selected_config["k"]),
            vote_threshold=int(selected_config["vote_threshold"]),
        )
        _collect_prediction_outputs(
            prediction_frames=prediction_frames,
            metrics_rows=metrics_rows,
            confusion_rows=confusion_rows,
            return_rows=return_rows,
            segment_rows=segment_rows,
            prediction_frame=prediction_frame,
            stage="train_walkforward",
            target=target,
            model=model_name,
            feature_set=feature_set_name,
            evaluation_mode="walkforward",
            tau=float(assets["tau"]),
        )

        y_pred_validation, score_validation = cached_static_distance_predictions(
            feature_set_name=feature_set_name,
            target=target,
            stage_name="validation",
            X_reference=assets["X_train"],
            y_reference=assets["y_train"],
            reference_regime=assets["train_regime"],
            X_query=assets["X_validation"],
            query_regime=assets["validation_regime"],
            k=int(selected_config["k"]),
            vote_threshold=int(selected_config["vote_threshold"]),
            candidate_spacing=int(selected_config["candidate_spacing"]),
            mode=mode,
            regime_lambda=float(regime_lambda),
            distance_profile=distance_profile,
            vote_weighting=vote_weighting,
        )
        prediction_frame = _prediction_frame(
            assets["validation_frame"],
            stage="validation",
            target=target,
            model=model_name,
            feature_set=feature_set_name,
            evaluation_mode="static_train_only",
            y_pred=y_pred_validation,
            score=score_validation,
            candidate_spacing=int(selected_config["candidate_spacing"]),
            k=int(selected_config["k"]),
            vote_threshold=int(selected_config["vote_threshold"]),
        )
        _collect_prediction_outputs(
            prediction_frames=prediction_frames,
            metrics_rows=metrics_rows,
            confusion_rows=confusion_rows,
            return_rows=return_rows,
            segment_rows=segment_rows,
            prediction_frame=prediction_frame,
            stage="validation",
            target=target,
            model=model_name,
            feature_set=feature_set_name,
            evaluation_mode="static_train_only",
            tau=float(assets["tau"]),
        )

        for stage_name, evaluation_mode, X_reference, y_reference, reference_regime in (
            (
                "test_primary",
                "static_train_plus_validation",
                assets["X_train_validation"],
                assets["y_train_validation"],
                assets["train_validation_regime"],
            ),
            (
                "test_train_only",
                "static_train_only",
                assets["X_train"],
                assets["y_train"],
                assets["train_regime"],
            ),
        ):
            y_pred_test, score_test = cached_static_distance_predictions(
                feature_set_name=feature_set_name,
                target=target,
                stage_name=stage_name,
                X_reference=X_reference,
                y_reference=y_reference,
                reference_regime=reference_regime,
                X_query=assets["X_test"],
                query_regime=assets["test_regime"],
                k=int(selected_config["k"]),
                vote_threshold=int(selected_config["vote_threshold"]),
                candidate_spacing=int(selected_config["candidate_spacing"]),
                mode=mode,
                regime_lambda=float(regime_lambda),
                distance_profile=distance_profile,
                vote_weighting=vote_weighting,
            )
            prediction_frame = _prediction_frame(
                assets["test_frame"],
                stage=stage_name,
                target=target,
                model=model_name,
                feature_set=feature_set_name,
                evaluation_mode=evaluation_mode,
                y_pred=y_pred_test,
                score=score_test,
                candidate_spacing=int(selected_config["candidate_spacing"]),
                k=int(selected_config["k"]),
                vote_threshold=int(selected_config["vote_threshold"]),
            )
            _collect_prediction_outputs(
                prediction_frames=prediction_frames,
                metrics_rows=metrics_rows,
                confusion_rows=confusion_rows,
                return_rows=return_rows,
                segment_rows=segment_rows,
                prediction_frame=prediction_frame,
                stage=stage_name,
                target=target,
                model=model_name,
                feature_set=feature_set_name,
                evaluation_mode=evaluation_mode,
                tau=float(assets["tau"]),
            )

    baseline_models = (
        ("majority_class", "persistence", "logistic_regression", "manhattan_knn")
        if include_baselines
        else ("manhattan_knn",)
    )
    for target in ("call", "put"):
        _train_log(f"evaluating target={target}...", quiet)
        selected = selected_models[target]
        selected_no_regime = _selected_config_without_regime_lambda(selected)
        evaluate_knn_variant(
            model_name="lorentzian_knn",
            target=target,
            feature_set_name=selected["feature_set"],
            mode=str(selected.get("distance_mode", "lorentzian")),
            regime_lambda=float(selected["regime_lambda"]),
            distance_profile=str(selected.get("distance_profile", "unweighted")),
            vote_weighting=str(selected.get("vote_weighting", "uniform")),
            selected_config=selected,
        )
        evaluate_knn_variant(
            model_name="lorentzian_knn_no_regime",
            target=target,
            feature_set_name=selected["feature_set"],
            mode=str(selected.get("distance_mode", "lorentzian")),
            regime_lambda=0.0,
            distance_profile=str(selected.get("distance_profile", "unweighted")),
            vote_weighting=str(selected.get("vote_weighting", "uniform")),
            selected_config=selected_no_regime,
        )

        for feature_set_name in ablation_feature_set_names:
            evaluate_knn_variant(
                model_name="lorentzian_knn_ablation",
                target=target,
                feature_set_name=feature_set_name,
                mode=str(selected.get("distance_mode", "lorentzian")),
                regime_lambda=float(selected["regime_lambda"]),
                distance_profile=str(selected.get("distance_profile", "unweighted")),
                vote_weighting=str(selected.get("vote_weighting", "uniform")),
                selected_config=selected,
            )

        assets = get_target_assets(selected["feature_set"], target)
        X_train = assets["X_train"]
        y_train = assets["y_train"]
        X_validation = assets["X_validation"]
        X_train_validation = assets["X_train_validation"]
        y_train_validation = assets["y_train_validation"]
        X_test = assets["X_test"]
        tau = float(assets["tau"])
        lorentzian_train_positions = np.arange(X_train.shape[0], dtype=np.int64)
        if train_eval_rows is not None and 0 < train_eval_rows < lorentzian_train_positions.shape[0]:
            lorentzian_train_positions = lorentzian_train_positions[-train_eval_rows:]

        for model_name in baseline_models:
            _train_log(f"  {model_name} ...", quiet)
            if model_name == "majority_class":
                majority_train = _majority_class(y_train)
                majority_train_validation = _majority_class(y_train_validation)

                train_predictions = np.full(lorentzian_train_positions.shape[0], np.nan, dtype=np.float64)
                train_scores = np.full(lorentzian_train_positions.shape[0], np.nan, dtype=np.float64)
                for idx, position in enumerate(lorentzian_train_positions):
                    if position == 0:
                        continue
                    train_predictions[idx] = _majority_class(y_train[:position])
                    train_scores[idx] = train_predictions[idx]
                train_eval_frame = assets["train_frame"].iloc[lorentzian_train_positions].reset_index(drop=True)
                prediction_frame = _prediction_frame(
                    train_eval_frame,
                    stage="train_walkforward",
                    target=target,
                    model=model_name,
                    feature_set=None,
                    evaluation_mode="walkforward",
                    y_pred=train_predictions,
                    score=train_scores,
                    candidate_spacing=None,
                    k=None,
                    vote_threshold=None,
                )
                _collect_prediction_outputs(
                    prediction_frames=prediction_frames,
                    metrics_rows=metrics_rows,
                    confusion_rows=confusion_rows,
                    return_rows=return_rows,
                    segment_rows=segment_rows,
                    prediction_frame=prediction_frame,
                    stage="train_walkforward",
                    target=target,
                    model=model_name,
                    feature_set=None,
                    evaluation_mode="walkforward",
                    tau=tau,
                )

                for stage_name, stage_frame, constant_value in (
                    ("validation", assets["validation_frame"], majority_train),
                    ("test_primary", assets["test_frame"], majority_train_validation),
                    ("test_train_only", assets["test_frame"], majority_train),
                ):
                    values = np.full(len(stage_frame.index), float(constant_value), dtype=np.float64)
                    prediction_frame = _prediction_frame(
                        stage_frame,
                        stage=stage_name,
                        target=target,
                        model=model_name,
                        feature_set=None,
                        evaluation_mode="static_constant",
                        y_pred=values,
                        score=values,
                        candidate_spacing=None,
                        k=None,
                        vote_threshold=None,
                    )
                    _collect_prediction_outputs(
                        prediction_frames=prediction_frames,
                        metrics_rows=metrics_rows,
                        confusion_rows=confusion_rows,
                        return_rows=return_rows,
                        segment_rows=segment_rows,
                        prediction_frame=prediction_frame,
                        stage=stage_name,
                        target=target,
                        model=model_name,
                        feature_set=None,
                        evaluation_mode="static_constant",
                        tau=tau,
                    )
                continue

            if model_name == "persistence":
                train_predictions, train_scores = _persistence_predictions(
                    assets["train_frame"]["y_true"].to_numpy(dtype=np.float64)
                )
                if train_eval_rows is not None and 0 < train_eval_rows < assets["train_frame"].shape[0]:
                    train_frame_for_eval = assets["train_frame"].iloc[-train_eval_rows:].reset_index(drop=True)
                    train_predictions = train_predictions[-train_eval_rows:]
                    train_scores = train_scores[-train_eval_rows:]
                else:
                    train_frame_for_eval = assets["train_frame"]
                prediction_frame = _prediction_frame(
                    train_frame_for_eval,
                    stage="train_walkforward",
                    target=target,
                    model=model_name,
                    feature_set=None,
                    evaluation_mode="walkforward",
                    y_pred=train_predictions,
                    score=train_scores,
                    candidate_spacing=None,
                    k=None,
                    vote_threshold=None,
                )
                _collect_prediction_outputs(
                    prediction_frames=prediction_frames,
                    metrics_rows=metrics_rows,
                    confusion_rows=confusion_rows,
                    return_rows=return_rows,
                    segment_rows=segment_rows,
                    prediction_frame=prediction_frame,
                    stage="train_walkforward",
                    target=target,
                    model=model_name,
                    feature_set=None,
                    evaluation_mode="walkforward",
                    tau=tau,
                )

                validation_predictions = np.full(assets["validation_frame"].shape[0], np.nan, dtype=np.float64)
                validation_scores = np.full(assets["validation_frame"].shape[0], np.nan, dtype=np.float64)
                if assets["validation_frame"].shape[0] > 0:
                    validation_predictions[0] = assets["train_frame"]["y_true"].iloc[-1]
                    validation_scores[0] = validation_predictions[0]
                if assets["validation_frame"].shape[0] > 1:
                    validation_predictions[1:] = assets["validation_frame"]["y_true"].to_numpy(dtype=np.float64)[:-1]
                    validation_scores[1:] = validation_predictions[1:]
                prediction_frame = _prediction_frame(
                    assets["validation_frame"],
                    stage="validation",
                    target=target,
                    model=model_name,
                    feature_set=None,
                    evaluation_mode="walkforward_available_label",
                    y_pred=validation_predictions,
                    score=validation_scores,
                    candidate_spacing=None,
                    k=None,
                    vote_threshold=None,
                )
                _collect_prediction_outputs(
                    prediction_frames=prediction_frames,
                    metrics_rows=metrics_rows,
                    confusion_rows=confusion_rows,
                    return_rows=return_rows,
                    segment_rows=segment_rows,
                    prediction_frame=prediction_frame,
                    stage="validation",
                    target=target,
                    model=model_name,
                    feature_set=None,
                    evaluation_mode="walkforward_available_label",
                    tau=tau,
                )

                for stage_name, prefix_frame in (
                    ("test_primary", assets["train_validation_frame"]),
                    ("test_train_only", assets["train_frame"]),
                ):
                    test_predictions = np.full(assets["test_frame"].shape[0], np.nan, dtype=np.float64)
                    test_scores = np.full(assets["test_frame"].shape[0], np.nan, dtype=np.float64)
                    if assets["test_frame"].shape[0] > 0:
                        test_predictions[0] = prefix_frame["y_true"].iloc[-1]
                        test_scores[0] = test_predictions[0]
                    if assets["test_frame"].shape[0] > 1:
                        test_predictions[1:] = assets["test_frame"]["y_true"].to_numpy(dtype=np.float64)[:-1]
                        test_scores[1:] = test_predictions[1:]
                    prediction_frame = _prediction_frame(
                        assets["test_frame"],
                        stage=stage_name,
                        target=target,
                        model=model_name,
                        feature_set=None,
                        evaluation_mode="walkforward_available_label",
                        y_pred=test_predictions,
                        score=test_scores,
                        candidate_spacing=None,
                        k=None,
                        vote_threshold=None,
                    )
                    _collect_prediction_outputs(
                        prediction_frames=prediction_frames,
                        metrics_rows=metrics_rows,
                        confusion_rows=confusion_rows,
                        return_rows=return_rows,
                        segment_rows=segment_rows,
                        prediction_frame=prediction_frame,
                        stage=stage_name,
                        target=target,
                        model=model_name,
                        feature_set=None,
                        evaluation_mode="walkforward_available_label",
                        tau=tau,
                    )
                continue

            if model_name == "logistic_regression":
                train_logistic = fit_logistic_regression_baseline(X_train, y_train)
                y_pred_train, score_train = predict_logistic_regression_baseline(train_logistic, X_train)
                prediction_frame = _prediction_frame(
                    assets["train_frame"],
                    stage="train_fit",
                    target=target,
                    model=model_name,
                    feature_set=selected["feature_set"],
                    evaluation_mode="fit_in_sample",
                    y_pred=y_pred_train.astype(np.float64),
                    score=score_train.astype(np.float64),
                    candidate_spacing=None,
                    k=None,
                    vote_threshold=None,
                )
                _collect_prediction_outputs(
                    prediction_frames=prediction_frames,
                    metrics_rows=metrics_rows,
                    confusion_rows=confusion_rows,
                    return_rows=return_rows,
                    segment_rows=segment_rows,
                    prediction_frame=prediction_frame,
                    stage="train_fit",
                    target=target,
                    model=model_name,
                    feature_set=selected["feature_set"],
                    evaluation_mode="fit_in_sample",
                    tau=tau,
                )

                validation_predictions, validation_scores = predict_logistic_regression_baseline(
                    train_logistic,
                    X_validation,
                )
                prediction_frame = _prediction_frame(
                    assets["validation_frame"],
                    stage="validation",
                    target=target,
                    model=model_name,
                    feature_set=selected["feature_set"],
                    evaluation_mode="train_only_fit",
                    y_pred=validation_predictions.astype(np.float64),
                    score=validation_scores.astype(np.float64),
                    candidate_spacing=None,
                    k=None,
                    vote_threshold=None,
                )
                _collect_prediction_outputs(
                    prediction_frames=prediction_frames,
                    metrics_rows=metrics_rows,
                    confusion_rows=confusion_rows,
                    return_rows=return_rows,
                    segment_rows=segment_rows,
                    prediction_frame=prediction_frame,
                    stage="validation",
                    target=target,
                    model=model_name,
                    feature_set=selected["feature_set"],
                    evaluation_mode="train_only_fit",
                    tau=tau,
                )

                train_validation_logistic = fit_logistic_regression_baseline(
                    X_train_validation,
                    y_train_validation,
                )
                for stage_name, model_fit, evaluation_mode in (
                    ("test_primary", train_validation_logistic, "train_plus_validation_fit"),
                    ("test_train_only", train_logistic, "train_only_fit"),
                ):
                    y_pred_test, score_test = predict_logistic_regression_baseline(model_fit, X_test)
                    prediction_frame = _prediction_frame(
                        assets["test_frame"],
                        stage=stage_name,
                        target=target,
                        model=model_name,
                        feature_set=selected["feature_set"],
                        evaluation_mode=evaluation_mode,
                        y_pred=y_pred_test.astype(np.float64),
                        score=score_test.astype(np.float64),
                        candidate_spacing=None,
                        k=None,
                        vote_threshold=None,
                    )
                    _collect_prediction_outputs(
                        prediction_frames=prediction_frames,
                        metrics_rows=metrics_rows,
                        confusion_rows=confusion_rows,
                        return_rows=return_rows,
                        segment_rows=segment_rows,
                        prediction_frame=prediction_frame,
                        stage=stage_name,
                        target=target,
                        model=model_name,
                        feature_set=selected["feature_set"],
                        evaluation_mode=evaluation_mode,
                        tau=tau,
                    )
                continue

            if model_name == "manhattan_knn":
                evaluate_knn_variant(
                    model_name=model_name,
                    target=target,
                    feature_set_name=selected["feature_set"],
                    mode="manhattan",
                    regime_lambda=0.0,
                    distance_profile="unweighted",
                    vote_weighting="uniform",
                    selected_config=selected_no_regime,
                )

    metrics_frame = _metrics_to_frame(metrics_rows)
    metrics_frame = _append_generalization_gap_metrics(metrics_frame)
    predictions_frame = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()
    confusion_frame = pd.DataFrame.from_records(confusion_rows)
    return_diagnostics_frame = pd.DataFrame.from_records(return_rows)
    segment_diagnostics_frame = pd.DataFrame.from_records(segment_rows)
    feature_ablation_summary = _feature_ablation_summary_frame(
        metrics_frame,
        primary_feature_set=tuning_feature_set_name,
        ablation_feature_sets=ablation_feature_set_names,
    )
    regime_filter_diagnostics = _regime_filter_diagnostics_frame(
        metrics_frame,
        selected_models=selected_models,
    )
    if bool(benchmark_comparison["eligible"]):
        comparison_frame = _comparison_frame_vs_v1(
            benchmark_run_root=benchmark_run_root,
            current_metrics_frame=metrics_frame,
            current_predictions_frame=predictions_frame,
        )
        statistical_checks_frame = _day_level_statistical_checks(
            benchmark_run_root=benchmark_run_root,
            current_predictions_frame=predictions_frame,
        )
    else:
        comparison_frame = _empty_benchmark_comparison_frame()
        statistical_checks_frame = _empty_statistical_checks_frame()

    run_config = {
        "run_id": run_id,
        "dataset_root": str(dataset_root),
        "output_root": str(output_root),
        "benchmark_run_root": str(benchmark_run_root),
        "smoke": smoke,
        "smoke_days_per_split": smoke_days_per_split,
        "train_eval_rows": train_eval_rows,
        "query_batch_size": resolved_query_batch_size,
        "reference_chunk_size": resolved_reference_chunk_size,
        "max_workers": resolved_max_workers,
        "gpu_profile": gpu_profile,
        "require_gpu": require_gpu,
        "include_baselines": include_baselines,
        "include_ablations": include_ablations,
        "experiment_stage": _format_experiment_stage(resolved_experiment_stage),
        "label_mode": bundle.manifest.get("label_mode", "fixed"),
        "dataset_semantics": bundle.manifest.get("dataset_semantics", {}),
        "benchmark_comparison": benchmark_comparison,
        "pipeline_mode": "legacy",
        "vote_rule": "legacy_signed_sum",
        "tuning_feature_set": tuning_feature_set_name,
        "ablation_feature_sets": ablation_feature_set_names,
        "retrieval_candidates": _retrieval_candidates(include_group_weighted=True),
        "k_grid": k_grid,
        "vote_threshold_grid": vote_threshold_grid,
        "candidate_spacing_grid": candidate_spacing_grid,
        "regime_lambda_grid": regime_lambda_grid,
        "regime_penalty_mode": "ordinal_l1_avg_over_bucket_axes",
        "default_model_feature_columns": int(len(bundle.manifest["default_model_feature_columns"])),
    }
    run_config.update(_distance_backend_to_config(distance_backend))

    _write_json_file(run_root / FREEZE_REPORT_FILENAME, freeze_report)
    _write_json_file(run_root / RUN_CONFIG_FILENAME, run_config)
    validation_grid.to_csv(run_root / VALIDATION_GRID_FILENAME, index=False)
    _write_json_file(run_root / SELECTED_MODELS_FILENAME, selected_models)
    metrics_frame.to_csv(run_root / METRICS_FILENAME, index=False)
    confusion_frame.to_csv(run_root / CONFUSION_MATRIX_FILENAME, index=False)
    predictions_frame.to_csv(run_root / PREDICTIONS_FILENAME, index=False)
    return_diagnostics_frame.to_csv(run_root / RETURN_DIAGNOSTICS_FILENAME, index=False)
    segment_diagnostics_frame.to_csv(run_root / SEGMENT_DIAGNOSTICS_FILENAME, index=False)
    feature_ablation_summary.to_csv(run_root / FEATURE_ABLATION_SUMMARY_FILENAME, index=False)
    regime_filter_diagnostics.to_csv(run_root / REGIME_FILTER_DIAGNOSTICS_FILENAME, index=False)
    comparison_frame.to_csv(run_root / V2_VS_V1_COMPARISON_FILENAME, index=False)
    statistical_checks_frame.to_csv(run_root / STATISTICAL_CHECKS_FILENAME, index=False)
    _write_stage_sliced_artifacts(run_root, metrics_frame, predictions_frame, confusion_frame)

    for target, filename in (("call", MODEL_CALL_FILENAME), ("put", MODEL_PUT_FILENAME)):
        selected = selected_models[target]
        assets = get_target_assets(selected["feature_set"], target)
        reference_frame = assets["target_work"].loc[
            assets["target_work"]["split"].isin(["train", "validation"])
        ].reset_index(drop=True)
        _dump_model_artifact(
            run_root / filename,
            _model_artifact_v2(
                selected_config=selected,
                feature_columns=assets["feature_columns"],
                regime_columns=REGIME_COLUMNS,
                reference_frame=reference_frame,
            ),
        )

    analysis_markdown = _analysis_markdown_v2(
        run_id=run_id,
        selected_models=selected_models,
        comparison_frame=comparison_frame,
        regime_filter_diagnostics=regime_filter_diagnostics,
        benchmark_comparison=benchmark_comparison,
    )
    (run_root / V2_TEST_ANALYSIS_FILENAME).write_text(analysis_markdown, encoding="utf-8")
    (run_root / RUN_SUMMARY_FILENAME).write_text(analysis_markdown, encoding="utf-8")

    _train_log("verifying run...", quiet)
    verification_report = verify_training_run_v2(run_root)
    if verification_report["issues"]:
        raise RuntimeError(f"V2 training run verification failed: {verification_report['summary']}")

    _train_log(f"run complete ({time.perf_counter() - t_total:.2f}s)", quiet)
    return {
        "run_root": run_root,
        "freeze_report": freeze_report,
        "run_config": run_config,
        "selected_models": selected_models,
        "verification_report": verification_report,
        "metrics": metrics_frame,
    }

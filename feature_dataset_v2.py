from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from feature_dataset import (
    BUILD_SUMMARY_FILENAME,
    EPS,
    FEATURE_MANIFEST_FILENAME,
    FEATURES_FILENAME,
    LABEL_THRESHOLDS_FILENAME,
    SPLIT_RANGES,
    VERIFICATION_REPORT_FILENAME,
    compute_causal_zscore,
)
from lorentzian_v1 import (
    FREEZE_REPORT_FILENAME,
    load_feature_dataset as load_legacy_feature_dataset,
)

CANONICAL_V1_FEATURE_DATASET_ROOT = Path("data") / "processed" / "atm-options-state-features-v1"
CANONICAL_V2_SOURCE_DATASET_ROOT = (
    Path("data") / "processed" / "atm-options-state-features-v2-fractal"
)
CANONICAL_V2_REPAIRED_DATASET_ROOT = (
    Path("data") / "processed" / "atm-options-state-features-v2-repaired"
)

SPLIT_EXPORTS_DIRNAME = "split_exports"
REPAIRED_REGIME_THRESHOLDS_FILENAME = "_v2_repaired_regime_thresholds.json"
REPAIRED_BUILD_REPORT_FILENAME = "_v2_repaired_build_report.json"

INSTRUMENTS = ("idx", "call", "put")
CLASS_LABELS = (-1, 0, 1)
SPLIT_ORDER = ("train", "validation", "test")
PAIR_PREFIXES = (
    ("idx", "call", "idx_minus_call"),
    ("idx", "put", "idx_minus_put"),
    ("call", "put", "call_minus_put"),
)
PRUNING_CORRELATION_THRESHOLD = 0.98
CLIP_LOWER_QUANTILE = 0.001
CLIP_UPPER_QUANTILE = 0.999
DYNAMIC_LABEL_PERCENTILE = 33.0
DYNAMIC_LABEL_MIN_ROWS = 120
RV_REGIME_COLUMN_TEMPLATE = "{target}_label_rv_bucket"


@dataclass(frozen=True)
class DatasetBundleV2:
    dataset_root: Path
    frame: pd.DataFrame
    manifest: dict[str, Any]
    thresholds: dict[str, Any]
    verification_report: dict[str, Any]
    regime_thresholds: dict[str, Any]


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _feature_day_dirs(dataset_root: Path) -> list[Path]:
    return sorted(
        [
            path
            for path in dataset_root.iterdir()
            if path.is_dir() and path.name and path.name[0].isdigit()
        ]
    )


def load_repaired_feature_dataset(
    dataset_root: Path = CANONICAL_V2_REPAIRED_DATASET_ROOT,
) -> DatasetBundleV2:
    manifest_path = dataset_root / FEATURE_MANIFEST_FILENAME
    thresholds_path = dataset_root / LABEL_THRESHOLDS_FILENAME
    verification_path = dataset_root / VERIFICATION_REPORT_FILENAME
    regime_thresholds_path = dataset_root / REPAIRED_REGIME_THRESHOLDS_FILENAME
    for path in (
        manifest_path,
        thresholds_path,
        verification_path,
        regime_thresholds_path,
    ):
        if not path.exists():
            raise FileNotFoundError(f"Missing repaired V2 artifact: {path}")

    frames: list[pd.DataFrame] = []
    for day_dir in _feature_day_dirs(dataset_root):
        day_path = day_dir / FEATURES_FILENAME
        if not day_path.exists():
            raise FileNotFoundError(f"Missing repaired V2 feature day file: {day_path}")
        frames.append(pd.read_csv(day_path, dtype={"DateTime": "string"}))

    if not frames:
        raise ValueError(f"No per-day repaired V2 feature files found under {dataset_root}")

    frame = pd.concat(frames, ignore_index=True)
    frame = frame.sort_values(["trade_date", "minute_index"], kind="stable").reset_index(
        drop=True
    )
    return DatasetBundleV2(
        dataset_root=dataset_root,
        frame=frame,
        manifest=_read_json(manifest_path),
        thresholds=_read_json(thresholds_path),
        verification_report=_read_json(verification_path),
        regime_thresholds=_read_json(regime_thresholds_path),
    )


def _write_per_day_features(df: pd.DataFrame, output_root: Path) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    for trade_date, group in df.groupby("trade_date", sort=True):
        day_dir = output_root / str(trade_date)
        day_dir.mkdir(parents=True, exist_ok=True)
        group.to_csv(day_dir / FEATURES_FILENAME, index=False, float_format="%.10f")


def _write_build_summary(output_root: Path, df: pd.DataFrame) -> None:
    rows: list[dict[str, Any]] = []
    for trade_date, group in df.groupby("trade_date", sort=True):
        rows.append(
            {
                "Date": str(trade_date),
                "Rows": int(len(group.index)),
                "Split": str(group["split"].iloc[0]),
            }
        )
    pd.DataFrame.from_records(rows).to_csv(
        output_root / BUILD_SUMMARY_FILENAME,
        index=False,
    )


def _write_split_exports(df: pd.DataFrame, output_root: Path) -> None:
    split_root = output_root / SPLIT_EXPORTS_DIRNAME
    split_root.mkdir(parents=True, exist_ok=True)
    for split in SPLIT_ORDER:
        split_dir = split_root / split
        split_dir.mkdir(parents=True, exist_ok=True)
        split_frame = df.loc[df["split"] == split].copy()
        split_frame.to_csv(split_dir / FEATURES_FILENAME, index=False, float_format="%.10f")


def _load_v1_manifest(
    v1_root: Path = CANONICAL_V1_FEATURE_DATASET_ROOT,
) -> dict[str, Any]:
    manifest_path = v1_root / FEATURE_MANIFEST_FILENAME
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing frozen V1 manifest: {manifest_path}")
    return _read_json(manifest_path)


def _ordered_subset(columns: list[str], allowed: set[str]) -> list[str]:
    return [column for column in columns if column in allowed]


def _numeric_feature_columns(df: pd.DataFrame) -> list[str]:
    return [
        column
        for column in df.columns
        if pd.api.types.is_numeric_dtype(df[column])
    ]


def _is_probably_discrete_column(series: pd.Series, column: str) -> bool:
    if column.startswith("weekday_") or column.startswith("is_"):
        return True
    if "regime_" in column and "score" not in column:
        return True
    non_null = series.dropna()
    if non_null.empty:
        return True
    unique_values = sorted(pd.unique(non_null))
    if set(unique_values).issubset({-1, 0, 1}):
        return True
    if set(unique_values).issubset({0, 1}):
        return True
    return False


def _path_efficiency_raw(window: np.ndarray) -> float:
    if len(window) < 5:
        return 1.0
    diffs = np.abs(np.diff(window))
    total_path = float(diffs.sum())
    if total_path <= EPS:
        return 1.0
    displacement = abs(float(window[-1]) - float(window[0]))
    return float(np.clip(displacement / total_path, 0.0, 1.0))


def _grouped_roll_apply(
    df: pd.DataFrame,
    column: str,
    *,
    window: int,
    raw_function,
    min_periods: int = 1,
) -> pd.Series:
    return df.groupby("trade_date")[column].transform(
        lambda x: x.rolling(window=window, min_periods=min_periods).apply(
            raw_function,
            raw=True,
        )
    )


def _signed_bucket_from_thresholds(
    values: pd.Series,
    *,
    q33: float,
    q66: float,
) -> pd.Series:
    bucket = pd.Series(0.0, index=values.index, dtype="float64")
    bucket.loc[values <= q33] = -1.0
    bucket.loc[values >= q66] = 1.0
    return bucket


def _add_repaired_roughness_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    metadata: dict[str, Any] = {"base_columns": [], "cross_columns": []}
    for instrument in INSTRUMENTS:
        absret_column = f"{instrument}_absret_1"
        mean3_column = f"{instrument}_absret_mean3"
        df[mean3_column] = df.groupby("trade_date")[absret_column].transform(
            lambda x: x.rolling(window=3, min_periods=1).mean()
        )

        eff20 = f"{instrument}_absret_path_efficiency_20"
        rough20 = f"{instrument}_absret_roughness_bounded_20"
        df[eff20] = _grouped_roll_apply(
            df,
            absret_column,
            window=20,
            raw_function=_path_efficiency_raw,
        ).fillna(1.0)
        df[rough20] = 1.0 - df[eff20]

        eff24 = f"{instrument}_absret_mean3_path_efficiency_24"
        rough24 = f"{instrument}_absret_mean3_roughness_bounded_24"
        df[eff24] = _grouped_roll_apply(
            df,
            mean3_column,
            window=24,
            raw_function=_path_efficiency_raw,
        ).fillna(1.0)
        df[rough24] = 1.0 - df[eff24]

        metadata["base_columns"].extend([eff20, rough20, eff24, rough24])

    for left, right, prefix in PAIR_PREFIXES:
        left_col = f"{left}_absret_roughness_bounded_20"
        right_col = f"{right}_absret_roughness_bounded_20"
        out_col = f"{prefix}_absret_roughness_bounded_20"
        df[out_col] = df[left_col] - df[right_col]
        metadata["cross_columns"].append(out_col)

    df["option_roughness_bounded_imbalance"] = (
        df["call_absret_roughness_bounded_20"]
        - df["put_absret_roughness_bounded_20"]
    )
    metadata["cross_columns"].append("option_roughness_bounded_imbalance")
    return df, metadata


def _add_zscores(df: pd.DataFrame, columns: list[str]) -> tuple[pd.DataFrame, list[str]]:
    z_columns: list[str] = []
    for column in columns:
        z_column = f"z_{column}"
        df[z_column] = compute_causal_zscore(pd.to_numeric(df[column], errors="coerce")).fillna(0.0)
        z_columns.append(z_column)
    return df, z_columns


def _add_fixed_and_index_labels(
    df: pd.DataFrame,
    *,
    fixed_thresholds: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    df["call_label_fixed"] = df["call_label"]
    df["put_label_fixed"] = df["put_label"]
    df["idx_next_ret"] = (
        df.groupby("trade_date")["idx_Close"].shift(-1) / df["idx_Close"] - 1.0
    )

    train_mask = df["split"] == "train"
    tau_idx = float(
        np.percentile(
            df.loc[train_mask, "idx_next_ret"].abs().dropna(),
            fixed_thresholds.get("percentile", DYNAMIC_LABEL_PERCENTILE),
        )
    )
    df["idx_label_fixed"] = _apply_trinary_labels(df["idx_next_ret"], tau_idx)
    return df, {
        "tau_call_fixed": float(fixed_thresholds["tau_call"]),
        "tau_put_fixed": float(fixed_thresholds["tau_put"]),
        "tau_idx_fixed": tau_idx,
    }


def _apply_trinary_labels(next_ret: pd.Series, tau: float) -> pd.Series:
    labels = pd.Series(np.nan, index=next_ret.index, dtype="float64")
    labels.loc[next_ret > tau] = 1.0
    labels.loc[next_ret < -tau] = -1.0
    labels.loc[next_ret.abs() <= tau] = 0.0
    return labels


def _dte_bucket(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").fillna(999)
    return pd.Series(
        np.where(values <= 0, "0", np.where(values <= 1, "1", "2+")),
        index=series.index,
        dtype="string",
    )


def _time_bucket(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").fillna(0)
    return pd.Series(
        np.where(values <= 59, "open", np.where(values <= 179, "mid", "late")),
        index=series.index,
        dtype="string",
    )


def _assign_tercile_bucket(
    values: pd.Series,
    *,
    q33: float,
    q66: float,
) -> pd.Series:
    bucket = pd.Series("mid", index=values.index, dtype="string")
    bucket.loc[values <= q33] = "low"
    bucket.loc[values >= q66] = "high"
    return bucket


def _group_tau_table(
    train_frame: pd.DataFrame,
    *,
    next_ret_column: str,
    grouping: list[str],
    min_rows: int = DYNAMIC_LABEL_MIN_ROWS,
) -> pd.DataFrame:
    if not grouping:
        tau = float(
            np.percentile(
                train_frame[next_ret_column].abs().dropna(),
                DYNAMIC_LABEL_PERCENTILE,
            )
        )
        return pd.DataFrame({"tau": [tau], "rows": [int(train_frame[next_ret_column].notna().sum())]})

    rows: list[dict[str, Any]] = []
    grouped = train_frame.groupby(grouping, dropna=False, sort=True)
    for keys, group in grouped:
        if not isinstance(keys, tuple):
            keys = (keys,)
        abs_values = group[next_ret_column].abs().dropna()
        if abs_values.shape[0] < min_rows:
            continue
        row = {group_col: key for group_col, key in zip(grouping, keys)}
        row["tau"] = float(np.percentile(abs_values, DYNAMIC_LABEL_PERCENTILE))
        row["rows"] = int(abs_values.shape[0])
        rows.append(row)
    return pd.DataFrame.from_records(rows)


def _apply_dynamic_tau(
    df: pd.DataFrame,
    *,
    target: str,
    mode_name: str,
    grouping: list[str],
    fallback_groupings: list[list[str]],
    next_ret_column: str,
    min_rows: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    work = df.copy()
    train_frame = work.loc[work["split"] == "train"].copy()
    global_tau = float(
        np.percentile(
            train_frame[next_ret_column].abs().dropna(),
            DYNAMIC_LABEL_PERCENTILE,
        )
    )
    tau_series = pd.Series(global_tau, index=work.index, dtype="float64")
    tables: list[dict[str, Any]] = []
    all_groupings = [grouping, *fallback_groupings]
    for grouping_keys in all_groupings:
        if not grouping_keys:
            continue
        table = _group_tau_table(
            train_frame,
            next_ret_column=next_ret_column,
            grouping=grouping_keys,
            min_rows=min_rows,
        )
        if table.empty:
            tables.append(
                {"keys": grouping_keys, "rows": 0, "used_rows": 0, "fallback_only": True}
            )
            continue
        merge_columns = [*grouping_keys, "tau"]
        merged = work[grouping_keys].merge(
            table[merge_columns],
            on=grouping_keys,
            how="left",
        )["tau"]
        tau_series = tau_series.where(~merged.notna(), merged.fillna(tau_series))
        tables.append(
            {
                "keys": grouping_keys,
                "rows": int(table.shape[0]),
                "used_rows": int(merged.notna().sum()),
                "fallback_only": False,
            }
        )

    tau_column = f"{target}_tau_{mode_name}"
    label_column = f"{target}_label_{mode_name}"
    work[tau_column] = tau_series.astype("float64")
    work[label_column] = _apply_trinary_labels(work[next_ret_column], work[tau_column])
    return work, {
        "global_tau": global_tau,
        "grouping": grouping,
        "fallback_groupings": fallback_groupings,
        "tables": tables,
    }


def _add_dynamic_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    work = df.copy()
    work["dte_bucket"] = _dte_bucket(work["dte_numeric"])
    work["time_bucket"] = _time_bucket(work["minute_index"])

    metadata: dict[str, Any] = {}
    for target in INSTRUMENTS:
        next_ret_column = f"{target}_next_ret"
        rv_signal = pd.to_numeric(work[f"{target}_log_rv_20"], errors="coerce")
        train_mask = work["split"] == "train"
        q33, q66 = np.percentile(rv_signal.loc[train_mask].dropna(), [33.0, 66.0])
        rv_bucket_column = RV_REGIME_COLUMN_TEMPLATE.format(target=target)
        work[rv_bucket_column] = _assign_tercile_bucket(rv_signal, q33=q33, q66=q66)

        mode_payload: dict[str, Any] = {
            "rv_bucket_thresholds": {"q33": float(q33), "q66": float(q66)},
        }
        for mode_name, grouping, fallbacks in (
            ("dynamic_dte_time", ["dte_bucket", "time_bucket"], [["time_bucket"]]),
            ("dynamic_rv", [rv_bucket_column], [[]]),
            (
                "dynamic_combined",
                ["dte_bucket", "time_bucket", rv_bucket_column],
                [["dte_bucket", "time_bucket"], ["time_bucket", rv_bucket_column], ["time_bucket"]],
            ),
        ):
            work, mode_meta = _apply_dynamic_tau(
                work,
                target=target,
                mode_name=mode_name,
                grouping=grouping,
                fallback_groupings=fallbacks,
                next_ret_column=next_ret_column,
                min_rows=DYNAMIC_LABEL_MIN_ROWS,
            )
            mode_payload[mode_name] = mode_meta
        metadata[target] = mode_payload
    return work, metadata


def _add_regime_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    work = df.copy()
    train_mask = work["split"] == "train"
    thresholds: dict[str, Any] = {
        "bucket_method": "per_instrument_train_quantiles_33_66",
        "signals": {},
    }

    for signal_name, column_template in (
        ("roughness", "{instrument}_absret_mean3_roughness_bounded_24"),
        ("cluster", "{instrument}_absret_acf_mean_1_8"),
        ("multiscale", "{instrument}_rv_scale_slope_3_8_24"),
    ):
        thresholds["signals"][signal_name] = {}
        for instrument in INSTRUMENTS:
            source_column = column_template.format(instrument=instrument)
            train_values = pd.to_numeric(work.loc[train_mask, source_column], errors="coerce").dropna()
            q33, q66 = np.percentile(train_values, [33.0, 66.0])
            thresholds["signals"][signal_name][instrument] = {
                "source_column": source_column,
                "q33": float(q33),
                "q66": float(q66),
            }
            bucket_column = f"{instrument}_regime_{signal_name}_bucket"
            work[bucket_column] = _signed_bucket_from_thresholds(
                pd.to_numeric(work[source_column], errors="coerce"),
                q33=float(q33),
                q66=float(q66),
            )

    for instrument in INSTRUMENTS:
        signal_buckets = [
            f"{instrument}_regime_roughness_bucket",
            f"{instrument}_regime_cluster_bucket",
            f"{instrument}_regime_multiscale_bucket",
        ]
        work[f"{instrument}_regime_score"] = work[signal_buckets].mean(axis=1)

    work["option_regime_score_imbalance"] = (
        work["call_regime_score"] - work["put_regime_score"]
    )
    work["option_avg_regime_score_minus_idx"] = (
        (work["call_regime_score"] + work["put_regime_score"]) / 2.0
    ) - work["idx_regime_score"]
    return work, thresholds


def _classify_feature_family(column: str) -> str:
    lower = column.lower()
    if column.startswith("weekday_") or column.startswith("is_") or lower in {
        "z_dte_numeric",
        "z_dte_inverse",
    }:
        return "calendar"
    if "regime_" in lower:
        return "regime"
    if "hurst" in lower or "dfa_alpha" in lower or "mfdfa" in lower or "delta_h" in lower:
        return "formal_fractal"
    if "acf_mean" in lower and "abs_delta" not in lower:
        return "acf_cluster"
    if "rv_scale_slope" in lower or "rv_8_to_24" in lower or "rv_3_to_24" in lower or "log_rv_24" in lower:
        return "multiscale"
    if "roughness_bounded" in lower or "path_efficiency" in lower:
        return "repaired_roughness"
    if "roughness" in lower:
        return "legacy_roughness"
    if "abs_delta" in lower or "instability_shock" in lower or "high_change_" in lower:
        return "cross_instability"
    if lower.startswith("z_idx_") or lower.startswith("z_call_") or lower.startswith("z_put_"):
        for needle in (
            "_bb",
            "_rsi9",
            "_cci9",
            "_close_ema",
            "_ema9_ema20",
        ):
            if needle in lower and "_minus_" not in lower:
                return "local_state"
    if "_minus_" in lower and (
        "_bb" in lower or "_rsi9" in lower or "_cci9" in lower or "_ema9_ema20" in lower
    ):
        return "cross_relation"
    return "texture_core"


def _build_feature_family_map(columns: list[str]) -> dict[str, str]:
    return {column: _classify_feature_family(column) for column in columns}


def _deterministic_prune_correlated_columns(
    train_frame: pd.DataFrame,
    columns: list[str],
    *,
    threshold: float = PRUNING_CORRELATION_THRESHOLD,
) -> dict[str, Any]:
    if not columns:
        return {
            "requested_columns": [],
            "pruned_columns": [],
            "dropped_columns": [],
            "threshold": float(threshold),
        }

    corr = (
        train_frame.loc[:, columns]
        .apply(pd.to_numeric, errors="coerce")
        .corr()
        .abs()
        .fillna(0.0)
    )
    kept: list[str] = []
    dropped: list[dict[str, Any]] = []
    for column in columns:
        conflict = next(
            (
                kept_column
                for kept_column in kept
                if float(corr.loc[column, kept_column]) >= threshold
            ),
            None,
        )
        if conflict is None:
            kept.append(column)
            continue
        dropped.append(
            {
                "column": column,
                "kept_against": conflict,
                "abs_correlation": float(corr.loc[column, conflict]),
            }
        )
    return {
        "requested_columns": list(columns),
        "pruned_columns": kept,
        "dropped_columns": dropped,
        "threshold": float(threshold),
    }


def _build_train_clip_thresholds(
    train_frame: pd.DataFrame,
    columns: list[str],
) -> dict[str, dict[str, float]]:
    thresholds: dict[str, dict[str, float]] = {}
    for column in columns:
        series = pd.to_numeric(train_frame[column], errors="coerce")
        if _is_probably_discrete_column(series, column):
            continue
        if series.dropna().empty:
            continue
        lower = float(series.quantile(CLIP_LOWER_QUANTILE))
        upper = float(series.quantile(CLIP_UPPER_QUANTILE))
        if not np.isfinite(lower) or not np.isfinite(upper):
            continue
        if upper <= lower:
            continue
        thresholds[column] = {
            "lower": lower,
            "upper": upper,
            "lower_quantile": CLIP_LOWER_QUANTILE,
            "upper_quantile": CLIP_UPPER_QUANTILE,
        }
    return thresholds


def _sorted_unique(columns: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for column in columns:
        if column in seen:
            continue
        seen.add(column)
        ordered.append(column)
    return ordered


def _build_feature_sets(
    df: pd.DataFrame,
    *,
    source_manifest: dict[str, Any],
    v1_manifest: dict[str, Any],
    repaired_roughness_z_columns: list[str],
    repaired_roughness_raw_columns: list[str],
    regime_columns: list[str],
) -> dict[str, list[str]]:
    source_default = list(source_manifest["default_model_feature_columns"])
    v1_default = [
        column
        for column in v1_manifest["default_model_feature_columns"]
        if column in df.columns
    ]
    local_state_z = [
        f"z_{column}"
        for column in source_manifest["feature_groups"]["local_state_features"]
        if f"z_{column}" in df.columns
    ]
    cross_relation_z = [
        f"z_{column}"
        for column in source_manifest["feature_groups"]["cross_relation_features"]
        if f"z_{column}" in df.columns
    ]
    calendar_columns = [
        "z_dte_numeric",
        "z_dte_inverse",
        "is_expiry_day",
        "is_near_expiry",
        "weekday_1",
        "weekday_2",
        "weekday_3",
        "weekday_4",
        "weekday_5",
    ]

    v1_safe_texture = [
        column
        for column in v1_default
        if column not in set(local_state_z)
        and column not in set(cross_relation_z)
        and column not in set(calendar_columns)
        and "roughness" not in column.lower()
    ]

    multiscale_columns = [
        column
        for column in source_default
        if any(
            needle in column
            for needle in (
                "log_rv_24",
                "rv_8_to_24",
                "rv_3_to_24",
                "rv_scale_slope_3_8_24",
                "minus_idx_rv_scale_slope",
                "minus_put_rv_scale_slope",
                "minus_call_rv_scale_slope",
            )
        )
    ]
    acf_cluster_columns = [
        column
        for column in source_default
        if "acf_mean" in column and "abs_delta" not in column
    ]
    cross_instability_columns = [
        column
        for column in source_default
        if any(
            needle in column
            for needle in (
                "_abs_delta_mean_5",
                "_abs_delta_mean_20",
                "_instability_shock_20",
                "_high_change_share_20",
                "_high_change_run_length_20",
            )
        )
    ]
    formal_fractal_columns = [
        column
        for column in source_default
        if any(
            needle in column
            for needle in ("hurst", "delta_h", "dfa_alpha", "mfdfa_width")
        )
    ]

    compact_base = _sorted_unique(
        local_state_z + cross_relation_z + v1_safe_texture + calendar_columns
    )
    compact_plus_multiscale = _sorted_unique(compact_base + multiscale_columns)
    compact_plus_acf_cluster = _sorted_unique(compact_base + acf_cluster_columns)
    compact_plus_cross_instability = _sorted_unique(compact_base + cross_instability_columns)
    compact_plus_formal_fractal = _sorted_unique(compact_base + formal_fractal_columns)
    compact_plus_repaired_roughness = _sorted_unique(
        compact_base + repaired_roughness_z_columns + repaired_roughness_raw_columns
    )
    full_gated_default = _sorted_unique(
        compact_base
        + multiscale_columns
        + acf_cluster_columns
        + cross_instability_columns
        + regime_columns
    )

    return {
        "legacy_v2_default": source_default,
        "v1_subset_only": v1_default,
        "compact_base": compact_base,
        "compact_plus_multiscale": compact_plus_multiscale,
        "compact_plus_acf_cluster": compact_plus_acf_cluster,
        "compact_plus_cross_instability": compact_plus_cross_instability,
        "compact_plus_formal_fractal": compact_plus_formal_fractal,
        "compact_plus_repaired_roughness": compact_plus_repaired_roughness,
        "full_gated_default": full_gated_default,
    }


def _manifest_feature_groups(
    *,
    source_manifest: dict[str, Any],
    repaired_roughness_raw_columns: list[str],
    repaired_roughness_z_columns: list[str],
    regime_columns: list[str],
) -> dict[str, list[str]]:
    local_state_z = [
        f"z_{column}"
        for column in source_manifest["feature_groups"]["local_state_features"]
    ]
    cross_relation_z = [
        f"z_{column}"
        for column in source_manifest["feature_groups"]["cross_relation_features"]
    ]
    multiscale = [
        column
        for column in source_manifest["default_model_feature_columns"]
        if any(
            needle in column
            for needle in (
                "log_rv_24",
                "rv_8_to_24",
                "rv_3_to_24",
                "rv_scale_slope_3_8_24",
                "minus_idx_rv_scale_slope",
                "minus_put_rv_scale_slope",
                "minus_call_rv_scale_slope",
            )
        )
    ]
    acf_cluster = [
        column
        for column in source_manifest["default_model_feature_columns"]
        if "acf_mean" in column and "abs_delta" not in column
    ]
    cross_instability = [
        column
        for column in source_manifest["default_model_feature_columns"]
        if any(
            needle in column
            for needle in (
                "_abs_delta_mean_5",
                "_abs_delta_mean_20",
                "_instability_shock_20",
                "_high_change_share_20",
                "_high_change_run_length_20",
            )
        )
    ]
    formal_fractal = [
        column
        for column in source_manifest["default_model_feature_columns"]
        if any(
            needle in column
            for needle in ("hurst", "delta_h", "dfa_alpha", "mfdfa_width")
        )
    ]
    legacy_roughness = [
        column
        for column in source_manifest["default_model_feature_columns"]
        if "roughness" in column.lower()
    ]
    return {
        "local_state_z_features": sorted(local_state_z),
        "cross_relation_z_features": sorted(cross_relation_z),
        "multiscale_z_features": sorted(multiscale),
        "acf_cluster_z_features": sorted(acf_cluster),
        "cross_instability_z_features": sorted(cross_instability),
        "formal_fractal_z_features": sorted(formal_fractal),
        "legacy_roughness_z_features": sorted(legacy_roughness),
        "repaired_roughness_raw_features": sorted(repaired_roughness_raw_columns),
        "repaired_roughness_z_features": sorted(repaired_roughness_z_columns),
        "regime_features": sorted(regime_columns),
        "calendar_features": sorted(
            [
                "z_dte_numeric",
                "z_dte_inverse",
                "is_expiry_day",
                "is_near_expiry",
                "weekday_1",
                "weekday_2",
                "weekday_3",
                "weekday_4",
                "weekday_5",
            ]
        ),
        "labels": sorted(
            [
                "call_label",
                "put_label",
                "idx_label_fixed",
                "call_label_fixed",
                "put_label_fixed",
                "call_label_dynamic_dte_time",
                "put_label_dynamic_dte_time",
                "idx_label_dynamic_dte_time",
                "call_label_dynamic_rv",
                "put_label_dynamic_rv",
                "idx_label_dynamic_rv",
                "call_label_dynamic_combined",
                "put_label_dynamic_combined",
                "idx_label_dynamic_combined",
            ]
        ),
    }


def build_repaired_feature_manifest(
    df: pd.DataFrame,
    *,
    source_manifest: dict[str, Any],
    v1_manifest: dict[str, Any],
    repaired_roughness_raw_columns: list[str],
    repaired_roughness_z_columns: list[str],
    regime_columns: list[str],
    feature_sets: dict[str, list[str]],
    pruning: dict[str, Any],
    clip_thresholds: dict[str, dict[str, float]],
    label_metadata: dict[str, Any],
    fixed_label_metadata: dict[str, Any],
    regime_thresholds: dict[str, Any],
    source_root: Path,
) -> dict[str, Any]:
    default_columns = pruning["full_gated_default"]["pruned_columns"]
    all_model_columns = _sorted_unique(
        [column for columns in feature_sets.values() for column in columns]
    )
    family_map = _build_feature_family_map(all_model_columns)
    feature_groups = _manifest_feature_groups(
        source_manifest=source_manifest,
        repaired_roughness_raw_columns=repaired_roughness_raw_columns,
        repaired_roughness_z_columns=repaired_roughness_z_columns,
        regime_columns=regime_columns,
    )

    return {
        "source_dataset_root": str(source_root),
        "feature_groups": feature_groups,
        "feature_set_columns": feature_sets,
        "feature_set_pruning": pruning,
        "default_model_feature_columns": default_columns,
        "legacy_v2_default_columns": list(source_manifest["default_model_feature_columns"]),
        "v1_default_columns": [
            column
            for column in v1_manifest["default_model_feature_columns"]
            if column in df.columns
        ],
        "feature_family_map": family_map,
        "train_only_clipping": clip_thresholds,
        "dynamic_labeling": label_metadata,
        "fixed_labeling": fixed_label_metadata,
        "regime_thresholds_file": REPAIRED_REGIME_THRESHOLDS_FILENAME,
        "split_ranges": {
            split: {"start": window[0].isoformat(), "end": window[1].isoformat()}
            for split, window in SPLIT_RANGES.items()
        },
        "source_artifact_hashes": {
            artifact_name: _sha256_file(source_root / artifact_name)
            for artifact_name in (
                FEATURE_MANIFEST_FILENAME,
                LABEL_THRESHOLDS_FILENAME,
                VERIFICATION_REPORT_FILENAME,
                FREEZE_REPORT_FILENAME,
            )
            if (source_root / artifact_name).exists()
        },
        "source_regime_thresholds_sha256": _sha256_file(
            source_root / REPAIRED_REGIME_THRESHOLDS_FILENAME.replace("_v2_repaired", "_v2")
        )
        if (source_root / "_v2_regime_thresholds.json").exists()
        else None,
        "repaired_regime_thresholds_summary": regime_thresholds,
    }


def verify_feature_dataset_v2(
    output_root: Path = CANONICAL_V2_REPAIRED_DATASET_ROOT,
) -> dict[str, Any]:
    issues: list[str] = []
    day_dirs = _feature_day_dirs(output_root)
    if len(day_dirs) != 488:
        issues.append(f"Expected 488 day folders, found {len(day_dirs)}")

    manifest_path = output_root / FEATURE_MANIFEST_FILENAME
    thresholds_path = output_root / LABEL_THRESHOLDS_FILENAME
    verification_path = output_root / VERIFICATION_REPORT_FILENAME
    regime_thresholds_path = output_root / REPAIRED_REGIME_THRESHOLDS_FILENAME
    for artifact in (
        manifest_path,
        thresholds_path,
        regime_thresholds_path,
    ):
        if not artifact.exists():
            issues.append(f"Missing artifact: {artifact.name}")

    total_rows = 0
    split_counts: dict[str, int] = {split: 0 for split in SPLIT_ORDER}
    frames: list[pd.DataFrame] = []
    allowed_missing = [
        "call_next_ret",
        "put_next_ret",
        "idx_next_ret",
        "call_label",
        "put_label",
        "idx_label_fixed",
        "call_label_fixed",
        "put_label_fixed",
        "call_label_dynamic_dte_time",
        "put_label_dynamic_dte_time",
        "idx_label_dynamic_dte_time",
        "call_label_dynamic_rv",
        "put_label_dynamic_rv",
        "idx_label_dynamic_rv",
        "call_label_dynamic_combined",
        "put_label_dynamic_combined",
        "idx_label_dynamic_combined",
    ]
    for day_dir in day_dirs:
        feature_path = day_dir / FEATURES_FILENAME
        if not feature_path.exists():
            issues.append(f"{day_dir.name}: missing {FEATURES_FILENAME}")
            continue
        day_frame = pd.read_csv(feature_path, dtype={"DateTime": "string"})
        total_rows += int(day_frame.shape[0])
        frames.append(day_frame)
        if day_frame.shape[0] != 301:
            issues.append(f"{day_dir.name}: expected 301 rows, found {day_frame.shape[0]}")
            continue
        if "trade_date" not in day_frame.columns or not day_frame["trade_date"].astype(str).eq(day_dir.name).all():
            issues.append(f"{day_dir.name}: trade_date values do not match folder name")
        if "minute_index" not in day_frame.columns or day_frame["minute_index"].tolist() != list(range(301)):
            issues.append(f"{day_dir.name}: minute_index is not 0..300")
        split_value = str(day_frame["split"].iloc[0])
        if split_value not in split_counts:
            issues.append(f"{day_dir.name}: unexpected split {split_value}")
        else:
            split_counts[split_value] += int(day_frame.shape[0])
        for column in allowed_missing:
            if column not in day_frame.columns:
                issues.append(f"{day_dir.name}: missing label column {column}")
                continue
            missing_mask = day_frame[column].isna()
            missing_count = int(missing_mask.sum())
            if missing_count != 1:
                issues.append(
                    f"{day_dir.name}: {column} has {missing_count} NaN values (expected 1)"
                )
                continue
            if not bool(missing_mask.iloc[-1]):
                issues.append(f"{day_dir.name}: {column} NaN row is not the final row")

    expected_split_counts = {"train": 102641, "validation": 21973, "test": 22274}
    if split_counts != expected_split_counts:
        issues.append(
            f"Split counts mismatch: expected {expected_split_counts}, found {split_counts}"
        )

    if frames:
        frame = pd.concat(frames, ignore_index=True)
        if "call_label_fixed" in frame.columns and not frame["call_label_fixed"].fillna(-9999.0).equals(
            frame["call_label"].fillna(-9999.0)
        ):
            issues.append("call_label_fixed does not match legacy call_label")
        if "put_label_fixed" in frame.columns and not frame["put_label_fixed"].fillna(-9999.0).equals(
            frame["put_label"].fillna(-9999.0)
        ):
            issues.append("put_label_fixed does not match legacy put_label")
        if "idx_label_fixed" in frame.columns and "idx_next_ret" not in frame.columns:
            issues.append("idx_label_fixed exists but idx_next_ret is missing")

    report = {
        "summary": {
            "dataset_root": str(output_root),
            "days": len(day_dirs),
            "total_rows": total_rows,
            "split_counts": split_counts,
            "issues_count": len(issues),
        },
        "issues": issues,
    }
    _write_json(verification_path, report)
    return report


def build_feature_dataset_v2(
    *,
    source_root: Path = CANONICAL_V2_SOURCE_DATASET_ROOT,
    output_root: Path = CANONICAL_V2_REPAIRED_DATASET_ROOT,
) -> dict[str, Any]:
    source_bundle = load_legacy_feature_dataset(source_root)
    source_manifest = source_bundle.manifest
    source_thresholds = source_bundle.thresholds
    v1_manifest = _load_v1_manifest()

    df = source_bundle.frame.copy()
    df = df.sort_values(["trade_date", "minute_index"], kind="stable").reset_index(drop=True)

    df, roughness_metadata = _add_repaired_roughness_features(df)
    repaired_roughness_raw_columns = _sorted_unique(
        roughness_metadata["base_columns"] + roughness_metadata["cross_columns"]
    )
    df, repaired_roughness_z_columns = _add_zscores(df, repaired_roughness_raw_columns)

    df, fixed_label_metadata = _add_fixed_and_index_labels(
        df,
        fixed_thresholds=source_thresholds,
    )
    df, dynamic_label_metadata = _add_dynamic_labels(df)
    df, regime_thresholds = _add_regime_features(df)

    regime_columns = _sorted_unique(
        [
            f"{instrument}_regime_roughness_bucket"
            for instrument in INSTRUMENTS
        ]
        + [f"{instrument}_regime_cluster_bucket" for instrument in INSTRUMENTS]
        + [f"{instrument}_regime_multiscale_bucket" for instrument in INSTRUMENTS]
        + [f"{instrument}_regime_score" for instrument in INSTRUMENTS]
        + ["option_regime_score_imbalance", "option_avg_regime_score_minus_idx"]
    )

    feature_sets = _build_feature_sets(
        df,
        source_manifest=source_manifest,
        v1_manifest=v1_manifest,
        repaired_roughness_z_columns=repaired_roughness_z_columns,
        repaired_roughness_raw_columns=repaired_roughness_raw_columns,
        regime_columns=regime_columns,
    )

    train_frame = df.loc[df["split"] == "train"].reset_index(drop=True)
    pruning = {
        feature_set_name: _deterministic_prune_correlated_columns(
            train_frame,
            columns,
        )
        for feature_set_name, columns in feature_sets.items()
    }
    clip_thresholds = _build_train_clip_thresholds(
        train_frame,
        _sorted_unique(
            [
                column
                for payload in pruning.values()
                for column in payload["pruned_columns"]
            ]
        ),
    )

    manifest = build_repaired_feature_manifest(
        df,
        source_manifest=source_manifest,
        v1_manifest=v1_manifest,
        repaired_roughness_raw_columns=repaired_roughness_raw_columns,
        repaired_roughness_z_columns=repaired_roughness_z_columns,
        regime_columns=regime_columns,
        feature_sets=feature_sets,
        pruning=pruning,
        clip_thresholds=clip_thresholds,
        label_metadata=dynamic_label_metadata,
        fixed_label_metadata=fixed_label_metadata,
        regime_thresholds=regime_thresholds,
        source_root=source_root,
    )

    output_root.mkdir(parents=True, exist_ok=True)
    _write_per_day_features(df, output_root)
    _write_split_exports(df, output_root)
    _write_build_summary(output_root, df)
    _write_json(output_root / FEATURE_MANIFEST_FILENAME, manifest)
    _write_json(output_root / LABEL_THRESHOLDS_FILENAME, source_thresholds)
    _write_json(output_root / REPAIRED_REGIME_THRESHOLDS_FILENAME, regime_thresholds)
    _write_json(
        output_root / REPAIRED_BUILD_REPORT_FILENAME,
        {
            "source_root": str(source_root),
            "output_root": str(output_root),
            "feature_sets": {
                name: {
                    "requested": len(feature_sets[name]),
                    "pruned": len(pruning[name]["pruned_columns"]),
                    "dropped": len(pruning[name]["dropped_columns"]),
                }
                for name in feature_sets
            },
            "clip_threshold_columns": len(clip_thresholds),
        },
    )
    _write_json(
        output_root / FREEZE_REPORT_FILENAME,
        {
            "source_root": str(source_root),
            "source_manifest_sha256": _sha256_file(source_root / FEATURE_MANIFEST_FILENAME),
            "source_thresholds_sha256": _sha256_file(source_root / LABEL_THRESHOLDS_FILENAME),
            "source_verification_sha256": _sha256_file(source_root / VERIFICATION_REPORT_FILENAME),
            "output_manifest_sha256": _sha256_file(output_root / FEATURE_MANIFEST_FILENAME),
            "rows": int(df.shape[0]),
            "split_counts": {
                split: int((df["split"] == split).sum())
                for split in SPLIT_ORDER
            },
            "default_model_feature_columns": len(manifest["default_model_feature_columns"]),
        },
    )
    verification_report = verify_feature_dataset_v2(output_root)
    if verification_report["issues"]:
        raise RuntimeError(
            f"Repaired V2 dataset verification failed: {verification_report['summary']}"
        )

    return {
        "summary": {
            "days": int(df["trade_date"].nunique()),
            "total_rows": int(df.shape[0]),
            "split_counts": {
                split: int((df["split"] == split).sum())
                for split in SPLIT_ORDER
            },
            "default_model_feature_columns": len(manifest["default_model_feature_columns"]),
            "clip_threshold_columns": len(clip_thresholds),
        },
        "manifest": manifest,
        "thresholds": source_thresholds,
        "regime_thresholds": regime_thresholds,
        "verification_report": verification_report,
    }

from __future__ import annotations

import csv
import json
import math
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from feature_dataset import (
    CROSS_PAIRS,
    CROSS_RELATION_NAMES,
    CANONICAL_FEATURE_DATASET_ROOT,
    EPS,
    FEATURE_MANIFEST_FILENAME,
    FEATURES_FILENAME,
    INSTRUMENTS,
    LABEL_THRESHOLDS_FILENAME,
    LOCAL_STATE_FEATURE_NAMES,
    RELATION_COLS_FOR_INSTABILITY,
    SPLIT_RANGES,
    TEXTURE_PAIRS,
    VERIFICATION_REPORT_FILENAME,
    _get_calendar_expiry_feature_names,
    _get_cross_relation_feature_names,
    _get_label_columns,
    _get_local_state_feature_names,
    _get_market_texture_feature_names as _get_v1_market_texture_feature_names,
    _roughness_raw,
    _run_length_from_mask,
    _split_for_date,
    _top3_share_raw,
    attach_contract_aware_option_data,
    assign_splits,
    compute_calendar_expiry_features,
    compute_causal_zscore,
    compute_cross_relation_features,
    compute_labels,
    compute_local_state_features,
    compute_market_texture_features as compute_market_texture_features_v1,
    load_merged_chronological_frame,
    write_build_summary,
    write_label_thresholds,
    write_manifest,
    write_per_day_features,
    write_verification_report,
)
from nifty_atm_pipeline import EXPECTED_MINUTES_PER_DAY

CANONICAL_FEATURE_V2_DATASET_ROOT = (
    Path("data") / "processed" / "atm-options-state-features-v2-fractal"
)
CANONICAL_FEATURE_V3_CONTRACT_AWARE_DATASET_ROOT = (
    Path("data") / "processed" / "atm-options-state-features-v3-contract-aware"
)
REGIME_THRESHOLDS_FILENAME = "_v2_regime_thresholds.json"
SPLIT_EXPORTS_DIRNAME = "split_exports"

_SHORT_RV_WINDOWS = (3, 8, 24)
_FRACTAL_WINDOW = 60
_ACF_WINDOW = 30
_GHE_LAGS = (1, 2, 4, 8)
_DFA_SCALES = (5, 10, 15, 20)
_CSV_FLOAT_DECIMALS = 10
_CORRELATION_PRUNE_THRESHOLD = 0.98
_CLIP_LOWER_QUANTILE = 0.005
_CLIP_UPPER_QUANTILE = 0.995
LABEL_MODES = ("fixed", "dte_time_dynamic", "rv_dynamic", "combined_dynamic")
_RV3_FIRST_VALID_INDEX = 2
_RV24_FIRST_VALID_INDEX = 23
_FRACTAL_FIRST_VALID_INDEX = 29
_ROUGHNESS8_ON_RV3_FIRST_VALID_INDEX = _RV3_FIRST_VALID_INDEX + 8 - 1
_ROUGHNESS20_ON_RV3_FIRST_VALID_INDEX = _RV3_FIRST_VALID_INDEX + 20 - 1
_ROUGHNESS24_ON_ABSRET_MEAN3_FIRST_VALID_INDEX = _RV3_FIRST_VALID_INDEX + 24 - 1
_ECONOMIC_COUPLING_WINDOW = 20
_ECONOMIC_COUPLING_FIRST_VALID_INDEX = _ECONOMIC_COUPLING_WINDOW - 1
_RELATIONAL_HIGH_CHANGE_HISTORY_WINDOW = 30
_RELATIONAL_HIGH_CHANGE_SHARE_WINDOW = 20
_RELATIONAL_HIGH_CHANGE_EVENT_FIRST_VALID_INDEX = _RELATIONAL_HIGH_CHANGE_HISTORY_WINDOW
_RELATIONAL_HIGH_CHANGE_SHARE_FIRST_VALID_INDEX = (
    _RELATIONAL_HIGH_CHANGE_EVENT_FIRST_VALID_INDEX + _RELATIONAL_HIGH_CHANGE_SHARE_WINDOW - 1
)
_SCALE_LOG_X = np.log(np.asarray(_SHORT_RV_WINDOWS, dtype=np.float64))
_SCALE_LOG_X_CENTERED = _SCALE_LOG_X - _SCALE_LOG_X.mean()
_SCALE_LOG_X_DENOM = float(np.sum(_SCALE_LOG_X_CENTERED ** 2))


def _grouped_rolling_apply(
    series: pd.Series,
    trade_dates: pd.Series,
    *,
    window: int,
    func,
    min_periods: int | None = None,
) -> pd.Series:
    rolling_min_periods = window if min_periods is None else min_periods
    result = series.groupby(trade_dates).transform(
        lambda x: x.rolling(window=window, min_periods=rolling_min_periods).apply(
            func,
            raw=True,
        )
    )
    return result.fillna(0.0)


def _rolling_sum_by_day(
    series: pd.Series,
    trade_dates: pd.Series,
    *,
    window: int,
) -> pd.Series:
    return (
        series.groupby(trade_dates)
        .transform(lambda x: x.rolling(window=window, min_periods=window).sum())
        .fillna(0.0)
    )


def _rolling_mean_by_day(
    series: pd.Series,
    trade_dates: pd.Series,
    *,
    window: int,
) -> pd.Series:
    return (
        series.groupby(trade_dates)
        .transform(lambda x: x.rolling(window=window, min_periods=window).mean())
        .fillna(0.0)
    )


def _mean_autocorr_raw(window: np.ndarray, max_lag: int) -> float:
    values = np.asarray(window, dtype=np.float64)
    if values.size <= max_lag:
        return 0.0
    corrs: list[float] = []
    for lag in range(1, max_lag + 1):
        left = values[:-lag]
        right = values[lag:]
        if left.size < 2:
            break
        left_std = float(np.std(left))
        right_std = float(np.std(right))
        if left_std <= EPS or right_std <= EPS:
            corrs.append(0.0)
            continue
        corr = float(np.corrcoef(left, right)[0, 1])
        corrs.append(corr if np.isfinite(corr) else 0.0)
    if not corrs:
        return 0.0
    return float(np.mean(corrs))


def _rolling_mean_autocorr_by_day(
    series: pd.Series,
    trade_dates: pd.Series,
    *,
    max_lag: int,
    window: int = _ACF_WINDOW,
) -> pd.Series:
    return _grouped_rolling_apply(
        series,
        trade_dates,
        window=window,
        func=lambda values: _mean_autocorr_raw(values, max_lag),
    )


def _vectorized_scale_slope(
    rv_short: pd.Series,
    rv_mid: pd.Series,
    rv_long: pd.Series,
) -> np.ndarray:
    y = np.vstack(
        [
            np.log1p(rv_short.to_numpy(dtype=np.float64)),
            np.log1p(rv_mid.to_numpy(dtype=np.float64)),
            np.log1p(rv_long.to_numpy(dtype=np.float64)),
        ]
    )
    return ((_SCALE_LOG_X_CENTERED[:, None] * y).sum(axis=0) / _SCALE_LOG_X_DENOM).astype(
        np.float64
    )


def _generalized_hurst_raw(window: np.ndarray, q: int) -> float:
    values = np.asarray(window, dtype=np.float64)
    if values.size < _FRACTAL_WINDOW or not np.isfinite(values).all():
        return 0.0

    x_vals: list[float] = []
    y_vals: list[float] = []
    for lag in _GHE_LAGS:
        if lag >= values.size:
            continue
        diffs = np.abs(values[lag:] - values[:-lag]) ** q
        stat = float(np.mean(diffs))
        if not np.isfinite(stat) or stat <= EPS:
            continue
        x_vals.append(float(math.log(lag)))
        y_vals.append(float(math.log(stat)))

    if len(x_vals) < 2:
        return 0.0

    x = np.asarray(x_vals, dtype=np.float64)
    y = np.asarray(y_vals, dtype=np.float64)
    denom = float(np.sum((x - x.mean()) ** 2))
    if denom <= EPS:
        return 0.0
    slope = float(np.sum((x - x.mean()) * (y - y.mean())) / denom)
    return float(slope / q)


def _dfa_alpha_raw(window: np.ndarray) -> float:
    values = np.asarray(window, dtype=np.float64)
    if values.size < _FRACTAL_WINDOW or not np.isfinite(values).all():
        return 0.0

    profile = np.cumsum(values - values.mean())
    x_vals: list[float] = []
    y_vals: list[float] = []
    for scale in _DFA_SCALES:
        segments = values.size // scale
        if segments < 2:
            continue

        fluctuations: list[float] = []
        x_index = np.arange(scale, dtype=np.float64)
        for segment_index in range(segments):
            start = segment_index * scale
            end = start + scale
            segment = profile[start:end]
            coeffs = np.polyfit(x_index, segment, 1)
            trend = np.polyval(coeffs, x_index)
            fluctuations.append(float(np.mean((segment - trend) ** 2)))

        if not fluctuations:
            continue
        f_scale = math.sqrt(float(np.mean(fluctuations)))
        if not np.isfinite(f_scale) or f_scale <= EPS:
            continue
        x_vals.append(float(math.log(scale)))
        y_vals.append(float(math.log(f_scale)))

    if len(x_vals) < 2:
        return 0.0

    x = np.asarray(x_vals, dtype=np.float64)
    y = np.asarray(y_vals, dtype=np.float64)
    denom = float(np.sum((x - x.mean()) ** 2))
    if denom <= EPS:
        return 0.0
    return float(np.sum((x - x.mean()) * (y - y.mean())) / denom)


def _rolling_run_length_from_series(
    series: pd.Series,
    trade_dates: pd.Series,
    *,
    window: int,
) -> pd.Series:
    run_lengths: list[pd.Series] = []
    for _, group in series.groupby(trade_dates):
        rolling_q75 = group.rolling(window=window, min_periods=window).quantile(0.75)
        mask = (group > rolling_q75).fillna(False).to_numpy(dtype=bool)
        run_lengths.append(pd.Series(_run_length_from_mask(mask), index=group.index))
    return pd.concat(run_lengths).sort_index().fillna(0.0)


def _rolling_sum_full_window(values: np.ndarray, window: int) -> np.ndarray:
    result = np.zeros(values.shape[0], dtype=np.float64)
    if values.shape[0] < window:
        return result
    cumsum = np.cumsum(values, dtype=np.float64)
    result[window - 1 :] = cumsum[window - 1 :]
    if window < values.shape[0]:
        result[window:] -= cumsum[:-window]
    return result


def _rolling_mean_full_window(values: np.ndarray, window: int) -> np.ndarray:
    sums = _rolling_sum_full_window(values, window)
    result = np.zeros(values.shape[0], dtype=np.float64)
    if values.shape[0] >= window:
        result[window - 1 :] = sums[window - 1 :] / float(window)
    return result


def _rolling_linear_beta_full_window(x: np.ndarray, y: np.ndarray, window: int) -> np.ndarray:
    x_values = np.asarray(x, dtype=np.float64)
    y_values = np.asarray(y, dtype=np.float64)
    result = np.zeros(x_values.shape[0], dtype=np.float64)
    if x_values.shape[0] < window:
        return result
    sum_x = _rolling_sum_full_window(x_values, window)
    sum_y = _rolling_sum_full_window(y_values, window)
    sum_xy = _rolling_sum_full_window(x_values * y_values, window)
    sum_x2 = _rolling_sum_full_window(x_values * x_values, window)
    centered_numer = sum_xy - (sum_x * sum_y / float(window))
    centered_denom = sum_x2 - (sum_x * sum_x / float(window))
    beta = np.divide(
        centered_numer,
        centered_denom,
        out=np.zeros_like(centered_numer),
        where=centered_denom > EPS,
    )
    beta[~np.isfinite(beta)] = 0.0
    result[window - 1 :] = beta[window - 1 :]
    return result


def _prior_rolling_quantile(
    values: np.ndarray,
    *,
    history_window: int,
    quantile: float,
) -> np.ndarray:
    thresholds = np.full(values.shape[0], np.nan, dtype=np.float64)
    if values.shape[0] <= history_window:
        return thresholds
    history_windows = sliding_window_view(values, window_shape=history_window)
    thresholds[history_window:] = np.quantile(history_windows[:-1], quantile, axis=1)
    return thresholds


def _high_change_mask_from_prior_history(
    values: np.ndarray,
    *,
    history_window: int,
    quantile: float = 0.75,
) -> np.ndarray:
    value_array = np.asarray(values, dtype=np.float64)
    thresholds = _prior_rolling_quantile(
        value_array,
        history_window=history_window,
        quantile=quantile,
    )
    mask = np.zeros(thresholds.shape[0], dtype=bool)
    valid = np.isfinite(thresholds)
    if np.any(valid):
        mask[valid] = value_array[valid] > thresholds[valid]
    return mask


def _rolling_high_change_share_full_window(
    values: np.ndarray,
    *,
    history_window: int,
    share_window: int,
) -> np.ndarray:
    high_change_mask = _high_change_mask_from_prior_history(
        values,
        history_window=history_window,
    )
    share = _rolling_mean_full_window(high_change_mask.astype(np.float64), share_window)
    return _zero_before_first_valid(
        share,
        history_window + share_window - 1,
    )


def _rolling_top3_share_full_window(values: np.ndarray, window: int) -> np.ndarray:
    result = np.zeros(values.shape[0], dtype=np.float64)
    if values.shape[0] < window:
        return result
    windows = sliding_window_view(values, window_shape=window)
    top3 = np.partition(windows, -3, axis=1)[:, -3:].sum(axis=1)
    totals = np.maximum(windows.sum(axis=1), EPS)
    result[window - 1 :] = top3 / totals
    return result


def _rolling_roughness_full_window(values: np.ndarray, window: int) -> np.ndarray:
    result = np.zeros(values.shape[0], dtype=np.float64)
    if values.shape[0] < window:
        return result
    windows = sliding_window_view(values, window_shape=window)
    diffs_sum = np.abs(np.diff(windows, axis=1)).sum(axis=1)
    denom = np.abs(windows[:, -1] - windows[:, 0])
    efficiency = np.divide(
        denom,
        np.maximum(diffs_sum, EPS),
        out=np.ones_like(diffs_sum, dtype=np.float64),
        where=diffs_sum >= EPS,
    )
    result[window - 1 :] = np.clip(1.0 - efficiency, 0.0, 1.0)
    return result


def _rolling_low_denom_flag_full_window(values: np.ndarray, window: int) -> np.ndarray:
    result = np.zeros(values.shape[0], dtype=np.float64)
    if values.shape[0] < window:
        return result
    windows = sliding_window_view(values, window_shape=window)
    denom = np.abs(windows[:, -1] - windows[:, 0])
    result[window - 1 :] = (denom < EPS).astype(np.float64)
    return result


def _rolling_high_change_run_length(
    values: np.ndarray,
    *,
    history_window: int,
    cap: int,
) -> np.ndarray:
    high_change_mask = _high_change_mask_from_prior_history(
        values,
        history_window=history_window,
    )
    run_lengths = np.minimum(_run_length_from_mask(high_change_mask), cap).astype(np.float64)
    return _zero_before_first_valid(run_lengths, history_window)


def _zero_before_first_valid(values: np.ndarray, first_valid_index: int) -> np.ndarray:
    masked = np.asarray(values, dtype=np.float64).copy()
    if first_valid_index > 0:
        masked[:first_valid_index] = 0.0
    return masked


def _rowwise_linear_slope(x: np.ndarray, y: np.ndarray, valid: np.ndarray) -> np.ndarray:
    valid_counts = valid.sum(axis=1)
    slope = np.zeros(y.shape[0], dtype=np.float64)
    usable = valid_counts >= 4
    if not np.any(usable):
        return slope

    x_sum = (valid * x).sum(axis=1)
    y_sum = (valid * y).sum(axis=1)
    x_mean = np.divide(x_sum, valid_counts, out=np.zeros_like(x_sum), where=usable)
    y_mean = np.divide(y_sum, valid_counts, out=np.zeros_like(y_sum), where=usable)
    x_centered = x - x_mean[:, None]
    y_centered = y - y_mean[:, None]
    denom = (valid * (x_centered ** 2)).sum(axis=1)
    numer = (valid * x_centered * y_centered).sum(axis=1)
    slope = np.divide(numer, denom, out=np.zeros_like(numer), where=denom > EPS)
    slope[~usable] = 0.0
    slope[~np.isfinite(slope)] = 0.0
    return slope


def _rowwise_linear_fit_quality(x: np.ndarray, y: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid_counts = valid.sum(axis=1)
    slope = np.zeros(y.shape[0], dtype=np.float64)
    r2 = np.zeros(y.shape[0], dtype=np.float64)
    usable = valid_counts >= 4
    if not np.any(usable):
        return slope, r2

    x_sum = (valid * x).sum(axis=1)
    y_sum = (valid * y).sum(axis=1)
    x_mean = np.divide(x_sum, valid_counts, out=np.zeros_like(x_sum), where=usable)
    y_mean = np.divide(y_sum, valid_counts, out=np.zeros_like(y_sum), where=usable)
    x_centered = x - x_mean[:, None]
    y_centered = y - y_mean[:, None]
    denom = (valid * (x_centered ** 2)).sum(axis=1)
    numer = (valid * x_centered * y_centered).sum(axis=1)
    slope = np.divide(numer, denom, out=np.zeros_like(numer), where=denom > EPS)
    fitted = y_mean[:, None] + slope[:, None] * x_centered
    ss_res = (valid * ((y - fitted) ** 2)).sum(axis=1)
    ss_tot = (valid * (y_centered ** 2)).sum(axis=1)
    r2 = 1.0 - np.divide(ss_res, ss_tot, out=np.ones_like(ss_res), where=ss_tot > EPS)
    slope[~usable | ~np.isfinite(slope)] = 0.0
    r2[~usable | ~np.isfinite(r2)] = 0.0
    return slope, np.clip(r2, 0.0, 1.0)


def _rolling_mean_autocorr_full_window(
    values: np.ndarray,
    *,
    max_lag: int,
    window: int = _ACF_WINDOW,
) -> np.ndarray:
    result = np.zeros(values.shape[0], dtype=np.float64)
    if values.shape[0] < window:
        return result

    windows = sliding_window_view(values, window_shape=window)
    lag_corrs: list[np.ndarray] = []
    for lag in range(1, max_lag + 1):
        left = windows[:, :-lag]
        right = windows[:, lag:]
        if left.shape[1] < 2:
            break
        left_mean = left.mean(axis=1, keepdims=True)
        right_mean = right.mean(axis=1, keepdims=True)
        left_centered = left - left_mean
        right_centered = right - right_mean
        left_std = np.sqrt(np.mean(left_centered ** 2, axis=1))
        right_std = np.sqrt(np.mean(right_centered ** 2, axis=1))
        denom = left_std * right_std
        cov = np.mean(left_centered * right_centered, axis=1)
        valid = (left_std > EPS) & (right_std > EPS)
        corr = np.divide(cov, denom, out=np.zeros_like(cov), where=valid)
        corr[~np.isfinite(corr)] = 0.0
        lag_corrs.append(corr)

    if lag_corrs:
        result[window - 1 :] = np.mean(np.vstack(lag_corrs), axis=0)
    return result


def _rolling_generalized_hurst_full_window(values: np.ndarray, *, q: int) -> tuple[np.ndarray, np.ndarray]:
    result = np.zeros(values.shape[0], dtype=np.float64)
    quality = np.zeros(values.shape[0], dtype=np.float64)
    if values.shape[0] < _FRACTAL_WINDOW:
        return result, quality

    windows = sliding_window_view(values, window_shape=_FRACTAL_WINDOW)
    stats = np.column_stack(
        [
            np.mean(np.abs(windows[:, lag:] - windows[:, :-lag]) ** q, axis=1)
            for lag in _GHE_LAGS
        ]
    )
    valid = np.isfinite(stats) & (stats > EPS)
    safe_stats = np.where(valid, stats, 1.0)
    y = np.log(safe_stats)
    x = np.log(np.asarray(_GHE_LAGS, dtype=np.float64))[None, :]
    slope, r2 = _rowwise_linear_fit_quality(x, y, valid)
    result[_FRACTAL_WINDOW - 1 :] = slope
    quality[_FRACTAL_WINDOW - 1 :] = r2
    return result / float(q), quality


def _rolling_dfa_alpha_full_window(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    result = np.zeros(values.shape[0], dtype=np.float64)
    quality = np.zeros(values.shape[0], dtype=np.float64)
    if values.shape[0] < _FRACTAL_WINDOW:
        return result, quality

    windows = sliding_window_view(values, window_shape=_FRACTAL_WINDOW).astype(np.float64, copy=False)
    centered = windows - windows.mean(axis=1, keepdims=True)
    profile = np.cumsum(centered, axis=1)

    scales: list[int] = []
    fluctuations: list[np.ndarray] = []
    for scale in _DFA_SCALES:
        segments = _FRACTAL_WINDOW // scale
        if segments < 2:
            continue
        trimmed = profile[:, : segments * scale].reshape(profile.shape[0], segments, scale)
        x = np.arange(scale, dtype=np.float64)
        x_mean = x.mean()
        x_centered = x - x_mean
        denom = float(np.sum(x_centered ** 2))
        segment_mean = trimmed.mean(axis=2, keepdims=True)
        slope = np.sum((trimmed - segment_mean) * x_centered, axis=2, keepdims=True) / denom
        intercept = segment_mean - slope * x_mean
        trend = intercept + slope * x
        mse = np.mean((trimmed - trend) ** 2, axis=2)
        f_scale = np.sqrt(np.mean(mse, axis=1))
        fluctuations.append(f_scale)
        scales.append(scale)

    if len(scales) < 2:
        return result, quality

    stats = np.column_stack(fluctuations)
    valid = np.isfinite(stats) & (stats > EPS)
    safe_stats = np.where(valid, stats, 1.0)
    y = np.log(safe_stats)
    x = np.log(np.asarray(scales, dtype=np.float64))[None, :]
    slope, r2 = _rowwise_linear_fit_quality(x, y, valid)
    result[_FRACTAL_WINDOW - 1 :] = slope
    quality[_FRACTAL_WINDOW - 1 :] = r2
    return result, quality


_CONTRACT_FRACTAL_SUFFIXES = (
    "hurst_q1_1m_30",
    "hurst_q2_1m_30",
    "hurst_q3_1m_30",
    "hurst_q1_1m_60_r2",
    "hurst_q2_1m_60_r2",
    "hurst_q3_1m_60_r2",
    "delta_h_q1_q2_1m_30",
    "delta_h_q1_q3_1m_30",
    "dfa_alpha_1m_30",
    "dfa_alpha_1m_60_r2",
    "mfdfa_width_1m_30",
)


def _build_contract_fractal_lookup(contract_history: pd.DataFrame) -> pd.DataFrame:
    required_columns = {"trade_date", "DateTime", "side", "Strike", "Close"}
    missing_columns = sorted(required_columns - set(contract_history.columns))
    if missing_columns:
        raise ValueError(f"Missing contract-history columns: {missing_columns}")

    lookup_frames: list[pd.DataFrame] = []
    for (trade_date, side, strike), group in contract_history.groupby(
        ["trade_date", "side", "Strike"],
        sort=False,
    ):
        group = group.sort_values("DateTime").reset_index(drop=True)
        if group["DateTime"].duplicated().any():
            raise ValueError(f"Duplicate contract-history timestamps for {trade_date} {side} {strike}")

        close = pd.to_numeric(group["Close"], errors="coerce").to_numpy(dtype=np.float64)
        log_price = np.log(np.clip(close, a_min=EPS, a_max=None))
        logret = np.full(close.shape, np.nan, dtype=np.float64)
        if logret.size:
            logret[0] = 0.0
        if logret.size > 1:
            valid_pairs = (
                np.isfinite(close[1:])
                & np.isfinite(close[:-1])
                & (close[1:] > 0.0)
                & (close[:-1] > 0.0)
            )
            logret[1:][valid_pairs] = np.log(close[1:][valid_pairs] / close[:-1][valid_pairs])

        hurst_q1_raw, hurst_q1_quality = _rolling_generalized_hurst_full_window(log_price, q=1)
        hurst_q2_raw, hurst_q2_quality = _rolling_generalized_hurst_full_window(log_price, q=2)
        hurst_q3_raw, hurst_q3_quality = _rolling_generalized_hurst_full_window(log_price, q=3)
        hurst_q1 = _zero_before_first_valid(hurst_q1_raw, _FRACTAL_FIRST_VALID_INDEX)
        hurst_q2 = _zero_before_first_valid(hurst_q2_raw, _FRACTAL_FIRST_VALID_INDEX)
        hurst_q3 = _zero_before_first_valid(hurst_q3_raw, _FRACTAL_FIRST_VALID_INDEX)
        dfa_alpha_raw, dfa_alpha_quality = _rolling_dfa_alpha_full_window(logret)
        dfa_alpha = _zero_before_first_valid(dfa_alpha_raw, _FRACTAL_FIRST_VALID_INDEX)

        lookup_frames.append(
            pd.DataFrame(
                {
                    "trade_date": trade_date,
                    "DateTime": group["DateTime"].astype(str),
                    "side": side,
                    "Strike": int(strike),
                    "hurst_q1_1m_30": hurst_q1,
                    "hurst_q2_1m_30": hurst_q2,
                    "hurst_q3_1m_30": hurst_q3,
                    "hurst_q1_1m_60_r2": _zero_before_first_valid(hurst_q1_quality, _FRACTAL_FIRST_VALID_INDEX),
                    "hurst_q2_1m_60_r2": _zero_before_first_valid(hurst_q2_quality, _FRACTAL_FIRST_VALID_INDEX),
                    "hurst_q3_1m_60_r2": _zero_before_first_valid(hurst_q3_quality, _FRACTAL_FIRST_VALID_INDEX),
                    "delta_h_q1_q2_1m_30": hurst_q1 - hurst_q2,
                    "delta_h_q1_q3_1m_30": hurst_q1 - hurst_q3,
                    "dfa_alpha_1m_30": dfa_alpha,
                    "dfa_alpha_1m_60_r2": _zero_before_first_valid(dfa_alpha_quality, _FRACTAL_FIRST_VALID_INDEX),
                    "mfdfa_width_1m_30": np.maximum.reduce([hurst_q1, hurst_q2, hurst_q3])
                    - np.minimum.reduce([hurst_q1, hurst_q2, hurst_q3]),
                }
            )
        )

    return pd.concat(lookup_frames, ignore_index=True)


def _apply_contract_aware_option_fractals(
    df: pd.DataFrame,
    contract_history: pd.DataFrame,
) -> pd.DataFrame:
    lookup = _build_contract_fractal_lookup(contract_history)
    result = df.copy()
    for side in ("call", "put"):
        columns = [f"{side}_{suffix}" for suffix in _CONTRACT_FRACTAL_SUFFIXES]
        result = result.drop(columns=[column for column in columns if column in result.columns])
        side_lookup = lookup.loc[lookup["side"].eq(side)].drop(columns="side").copy()
        side_lookup = side_lookup.rename(
            columns={
                "Strike": f"{side}_Strike",
                **{suffix: f"{side}_{suffix}" for suffix in _CONTRACT_FRACTAL_SUFFIXES},
            }
        )
        result = result.merge(
            side_lookup,
            on=["trade_date", "DateTime", f"{side}_Strike"],
            how="left",
            validate="many_to_one",
            sort=False,
        )
        if result[columns].isna().any().any():
            raise ValueError(f"Missing contract-aware fractal values for {side}")
    return result


def _compute_regime_thresholds(train_frame: pd.DataFrame) -> dict[str, Any]:
    if "minute_index" in train_frame.columns:
        train_frame = train_frame.loc[
            train_frame["minute_index"].to_numpy(dtype=np.int64) >= _FRACTAL_FIRST_VALID_INDEX
        ].copy()
    regime_signals = _regime_signal_series(train_frame)

    def quantiles(values: np.ndarray) -> dict[str, float]:
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return {"q33": 0.0, "q66": 0.0}
        q33 = float(np.quantile(finite, 1.0 / 3.0))
        q66 = float(np.quantile(finite, 2.0 / 3.0))
        if q66 < q33:
            q66 = q33
        return {"q33": q33, "q66": q66}

    signals: dict[str, Any] = {}
    for instrument in INSTRUMENTS:
        signals[f"{instrument}_roughness"] = {
            "source_columns": [f"{instrument}_log_rv3_roughness_20"],
            **quantiles(regime_signals[f"{instrument}_roughness"].to_numpy(dtype=np.float64)),
        }
        signals[f"{instrument}_cluster"] = {
            "source_columns": [f"{instrument}_absret_acf_mean_1_8"],
            **quantiles(regime_signals[f"{instrument}_cluster"].to_numpy(dtype=np.float64)),
        }
        signals[f"{instrument}_multiscale"] = {
            "source_columns": [f"{instrument}_rv_scale_slope_3_8_24"],
            **quantiles(regime_signals[f"{instrument}_multiscale"].to_numpy(dtype=np.float64)),
        }

    return {
        "bucket_method": "train_quantiles_33_66",
        "signals": signals,
    }


def _bucketize_signal(values: pd.Series, *, q33: float, q66: float) -> np.ndarray:
    series = values.to_numpy(dtype=np.float64)
    if not np.isfinite(q33) or not np.isfinite(q66) or abs(q66 - q33) <= EPS:
        return np.zeros(series.shape[0], dtype=np.int64)
    buckets = np.zeros(series.shape[0], dtype=np.int64)
    buckets[series >= q33] = 1
    buckets[series >= q66] = 2
    buckets[~np.isfinite(series)] = 0
    return buckets


def thresholds_signal_names(thresholds: dict[str, Any]) -> list[str]:
    return sorted(str(name) for name in thresholds.get("signals", {}).keys())


def compute_market_texture_features_v2(
    df: pd.DataFrame,
    *,
    contract_history: pd.DataFrame | None = None,
) -> pd.DataFrame:
    df = compute_market_texture_features_v1(df)
    day_groups = list(df.groupby("trade_date", sort=False))
    new_columns: dict[str, np.ndarray] = {}

    def assign_column(name: str, indices: np.ndarray, values: np.ndarray) -> None:
        if name not in new_columns:
            new_columns[name] = np.zeros(len(df.index), dtype=np.float64)
        new_columns[name][indices] = values

    for _, group in day_groups:
        day_index = group.index.to_numpy(dtype=np.int64)

        for instrument in INSTRUMENTS:
            sqret = group[f"{instrument}_sqret_1"].to_numpy(dtype=np.float64)
            absret = group[f"{instrument}_absret_1"].to_numpy(dtype=np.float64)
            logret = group[f"{instrument}_logret_1"].to_numpy(dtype=np.float64)
            log_price = np.log(
                np.clip(
                    group[f"{instrument}_Close"].to_numpy(dtype=np.float64),
                    a_min=EPS,
                    a_max=None,
                )
            )

            rv_3 = _rolling_sum_full_window(sqret, 3)
            rv_8 = _rolling_sum_full_window(sqret, 8)
            rv_24 = _rolling_sum_full_window(sqret, 24)
            log_rv24 = _zero_before_first_valid(np.log1p(rv_24), _RV24_FIRST_VALID_INDEX)
            rv_8_to_24 = _zero_before_first_valid(
                rv_8 / np.maximum(rv_24, EPS),
                _RV24_FIRST_VALID_INDEX,
            )
            rv_3_to_24 = _zero_before_first_valid(
                rv_3 / np.maximum(rv_24, EPS),
                _RV24_FIRST_VALID_INDEX,
            )
            rv_scale_slope = _zero_before_first_valid(
                _vectorized_scale_slope(
                    pd.Series(rv_3),
                    pd.Series(rv_8),
                    pd.Series(rv_24),
                ),
                _RV24_FIRST_VALID_INDEX,
            )

            absret_acf_5 = _rolling_mean_autocorr_full_window(absret, max_lag=5)
            absret_acf_8 = _rolling_mean_autocorr_full_window(absret, max_lag=8)
            sqret_acf_5 = _rolling_mean_autocorr_full_window(sqret, max_lag=5)
            sqret_acf_8 = _rolling_mean_autocorr_full_window(sqret, max_lag=8)

            log_rv3 = np.log1p(rv_3)
            absret_mean3 = _rolling_mean_full_window(absret, 3)
            log_rv3_roughness_8 = _zero_before_first_valid(
                _rolling_roughness_full_window(log_rv3, 8),
                _ROUGHNESS8_ON_RV3_FIRST_VALID_INDEX,
            )
            log_rv3_roughness_8_low_denom = _zero_before_first_valid(
                _rolling_low_denom_flag_full_window(log_rv3, 8),
                _ROUGHNESS8_ON_RV3_FIRST_VALID_INDEX,
            )
            log_rv3_roughness_20 = _zero_before_first_valid(
                _rolling_roughness_full_window(log_rv3, 20),
                _ROUGHNESS20_ON_RV3_FIRST_VALID_INDEX,
            )
            log_rv3_roughness_20_low_denom = _zero_before_first_valid(
                _rolling_low_denom_flag_full_window(log_rv3, 20),
                _ROUGHNESS20_ON_RV3_FIRST_VALID_INDEX,
            )
            absret_mean3_roughness_24 = _zero_before_first_valid(
                _rolling_roughness_full_window(absret_mean3, 24),
                _ROUGHNESS24_ON_ABSRET_MEAN3_FIRST_VALID_INDEX,
            )
            absret_mean3_roughness_24_low_denom = _zero_before_first_valid(
                _rolling_low_denom_flag_full_window(absret_mean3, 24),
                _ROUGHNESS24_ON_ABSRET_MEAN3_FIRST_VALID_INDEX,
            )

            hurst_q1_raw, hurst_q1_quality = _rolling_generalized_hurst_full_window(log_price, q=1)
            hurst_q2_raw, hurst_q2_quality = _rolling_generalized_hurst_full_window(log_price, q=2)
            hurst_q3_raw, hurst_q3_quality = _rolling_generalized_hurst_full_window(log_price, q=3)
            hurst_q1 = _zero_before_first_valid(hurst_q1_raw, _FRACTAL_FIRST_VALID_INDEX)
            hurst_q2 = _zero_before_first_valid(hurst_q2_raw, _FRACTAL_FIRST_VALID_INDEX)
            hurst_q3 = _zero_before_first_valid(hurst_q3_raw, _FRACTAL_FIRST_VALID_INDEX)
            hurst_q1_quality = _zero_before_first_valid(hurst_q1_quality, _FRACTAL_FIRST_VALID_INDEX)
            hurst_q2_quality = _zero_before_first_valid(hurst_q2_quality, _FRACTAL_FIRST_VALID_INDEX)
            hurst_q3_quality = _zero_before_first_valid(hurst_q3_quality, _FRACTAL_FIRST_VALID_INDEX)
            delta_h_q1_q2 = hurst_q1 - hurst_q2
            delta_h_q1_q3 = hurst_q1 - hurst_q3
            dfa_alpha_raw, dfa_alpha_quality = _rolling_dfa_alpha_full_window(logret)
            dfa_alpha = _zero_before_first_valid(dfa_alpha_raw, _FRACTAL_FIRST_VALID_INDEX)
            dfa_alpha_quality = _zero_before_first_valid(dfa_alpha_quality, _FRACTAL_FIRST_VALID_INDEX)
            mfdfa_width = np.maximum.reduce([hurst_q1, hurst_q2, hurst_q3]) - np.minimum.reduce(
                [hurst_q1, hurst_q2, hurst_q3]
            )

            assign_column(f"{instrument}_log_rv_24", day_index, log_rv24)
            assign_column(f"{instrument}_rv_8_to_24", day_index, rv_8_to_24)
            assign_column(f"{instrument}_rv_3_to_24", day_index, rv_3_to_24)
            assign_column(f"{instrument}_rv_scale_slope_3_8_24", day_index, rv_scale_slope)
            assign_column(f"{instrument}_absret_acf_mean_1_5", day_index, absret_acf_5)
            assign_column(f"{instrument}_absret_acf_mean_1_8", day_index, absret_acf_8)
            assign_column(f"{instrument}_sqret_acf_mean_1_5", day_index, sqret_acf_5)
            assign_column(f"{instrument}_sqret_acf_mean_1_8", day_index, sqret_acf_8)
            assign_column(f"{instrument}_log_rv3_roughness_8", day_index, log_rv3_roughness_8)
            assign_column(f"{instrument}_log_rv3_roughness_8_low_denom", day_index, log_rv3_roughness_8_low_denom)
            assign_column(f"{instrument}_log_rv3_roughness_20", day_index, log_rv3_roughness_20)
            assign_column(f"{instrument}_log_rv3_roughness_20_low_denom", day_index, log_rv3_roughness_20_low_denom)
            assign_column(
                f"{instrument}_absret_mean3_roughness_24",
                day_index,
                absret_mean3_roughness_24,
            )
            assign_column(
                f"{instrument}_absret_mean3_roughness_24_low_denom",
                day_index,
                absret_mean3_roughness_24_low_denom,
            )
            assign_column(f"{instrument}_hurst_q1_1m_30", day_index, hurst_q1)
            assign_column(f"{instrument}_hurst_q2_1m_30", day_index, hurst_q2)
            assign_column(f"{instrument}_hurst_q3_1m_30", day_index, hurst_q3)
            assign_column(f"{instrument}_hurst_q1_1m_60_r2", day_index, hurst_q1_quality)
            assign_column(f"{instrument}_hurst_q2_1m_60_r2", day_index, hurst_q2_quality)
            assign_column(f"{instrument}_hurst_q3_1m_60_r2", day_index, hurst_q3_quality)
            assign_column(f"{instrument}_delta_h_q1_q2_1m_30", day_index, delta_h_q1_q2)
            assign_column(f"{instrument}_delta_h_q1_q3_1m_30", day_index, delta_h_q1_q3)
            assign_column(f"{instrument}_dfa_alpha_1m_30", day_index, dfa_alpha)
            assign_column(f"{instrument}_dfa_alpha_1m_60_r2", day_index, dfa_alpha_quality)
            assign_column(f"{instrument}_mfdfa_width_1m_30", day_index, mfdfa_width)

        for relation_column in RELATION_COLS_FOR_INSTABILITY:
            abs_delta = group[f"{relation_column}_abs_delta"].to_numpy(dtype=np.float64)
            assign_column(
                f"{relation_column}_abs_delta_acf_mean_1_5",
                day_index,
                _rolling_mean_autocorr_full_window(abs_delta, max_lag=5),
            )
            assign_column(
                f"{relation_column}_abs_delta_acf_mean_1_8",
                day_index,
                _rolling_mean_autocorr_full_window(abs_delta, max_lag=8),
            )
            assign_column(
                f"{relation_column}_abs_delta_acf_mean_1_20",
                day_index,
                _rolling_mean_autocorr_full_window(abs_delta, max_lag=20),
            )
            assign_column(
                f"{relation_column}_high_change_share_20",
                day_index,
                _rolling_high_change_share_full_window(
                    abs_delta,
                    history_window=_RELATIONAL_HIGH_CHANGE_HISTORY_WINDOW,
                    share_window=_RELATIONAL_HIGH_CHANGE_SHARE_WINDOW,
                ),
            )
            assign_column(
                f"{relation_column}_top3_abs_delta_share_20",
                day_index,
                _rolling_top3_share_full_window(abs_delta, 20),
            )
            assign_column(
                f"{relation_column}_high_change_run_length_20",
                day_index,
                _rolling_high_change_run_length(
                    abs_delta,
                    history_window=_RELATIONAL_HIGH_CHANGE_HISTORY_WINDOW,
                    cap=_RELATIONAL_HIGH_CHANGE_SHARE_WINDOW,
                ),
            )

        idx_logret = group["idx_logret_1"].to_numpy(dtype=np.float64)
        call_logret = group["call_logret_1"].to_numpy(dtype=np.float64)
        put_logret = group["put_logret_1"].to_numpy(dtype=np.float64)
        call_idx_beta_20 = _zero_before_first_valid(
            _rolling_linear_beta_full_window(
                idx_logret,
                call_logret,
                _ECONOMIC_COUPLING_WINDOW,
            ),
            _ECONOMIC_COUPLING_FIRST_VALID_INDEX,
        )
        put_idx_beta_20 = _zero_before_first_valid(
            _rolling_linear_beta_full_window(
                idx_logret,
                put_logret,
                _ECONOMIC_COUPLING_WINDOW,
            ),
            _ECONOMIC_COUPLING_FIRST_VALID_INDEX,
        )
        assign_column("call_idx_beta_20", day_index, call_idx_beta_20)
        assign_column("put_idx_beta_20", day_index, put_idx_beta_20)
        assign_column(
            "call_resid_vs_idx_1",
            day_index,
            _zero_before_first_valid(
                call_logret - call_idx_beta_20 * idx_logret,
                _ECONOMIC_COUPLING_FIRST_VALID_INDEX,
            ),
        )
        assign_column(
            "put_resid_vs_idx_1",
            day_index,
            _zero_before_first_valid(
                put_logret - put_idx_beta_20 * idx_logret,
                _ECONOMIC_COUPLING_FIRST_VALID_INDEX,
            ),
        )
        assign_column(
            "option_common_shock_1",
            day_index,
            0.5 * (call_logret + put_logret),
        )
        assign_column(
            "option_directional_spread_1",
            day_index,
            call_logret - put_logret,
        )

    for name, values in new_columns.items():
        df[name] = values

    if contract_history is not None:
        df = _apply_contract_aware_option_fractals(df, contract_history)

    df["call_minus_idx_rv_scale_slope"] = (
        df["call_rv_scale_slope_3_8_24"] - df["idx_rv_scale_slope_3_8_24"]
    )
    df["put_minus_idx_rv_scale_slope"] = (
        df["put_rv_scale_slope_3_8_24"] - df["idx_rv_scale_slope_3_8_24"]
    )
    df["call_minus_put_rv_scale_slope"] = (
        df["call_rv_scale_slope_3_8_24"] - df["put_rv_scale_slope_3_8_24"]
    )
    df["call_minus_idx_hurst_q2_1m_30"] = (
        df["call_hurst_q2_1m_30"] - df["idx_hurst_q2_1m_30"]
    )
    df["put_minus_idx_hurst_q2_1m_30"] = (
        df["put_hurst_q2_1m_30"] - df["idx_hurst_q2_1m_30"]
    )
    df["call_minus_put_hurst_q2_1m_30"] = (
        df["call_hurst_q2_1m_30"] - df["put_hurst_q2_1m_30"]
    )
    df["call_minus_put_delta_h_q1_q3_1m_30"] = (
        df["call_delta_h_q1_q3_1m_30"] - df["put_delta_h_q1_q3_1m_30"]
    )
    df["option_avg_hurst_q2_minus_idx"] = (
        (df["call_hurst_q2_1m_30"] + df["put_hurst_q2_1m_30"]) / 2.0
    ) - df["idx_hurst_q2_1m_30"]
    df["option_mfdfa_width_imbalance"] = (
        df["call_mfdfa_width_1m_30"] - df["put_mfdfa_width_1m_30"]
    )

    return df


def _regime_signal_series(df: pd.DataFrame) -> dict[str, pd.Series]:
    rounded = df[
        [
            "idx_log_rv3_roughness_20",
            "call_log_rv3_roughness_20",
            "put_log_rv3_roughness_20",
            "idx_absret_acf_mean_1_8",
            "call_absret_acf_mean_1_8",
            "put_absret_acf_mean_1_8",
            "idx_rv_scale_slope_3_8_24",
            "call_rv_scale_slope_3_8_24",
            "put_rv_scale_slope_3_8_24",
        ]
    ].round(_CSV_FLOAT_DECIMALS)
    signals: dict[str, pd.Series] = {}
    for instrument in INSTRUMENTS:
        signals[f"{instrument}_roughness"] = rounded[f"{instrument}_log_rv3_roughness_20"]
        signals[f"{instrument}_cluster"] = rounded[f"{instrument}_absret_acf_mean_1_8"]
        signals[f"{instrument}_multiscale"] = rounded[f"{instrument}_rv_scale_slope_3_8_24"]
    return signals


def compute_regime_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    train_frame = df.loc[df["split"] == "train"].copy()
    thresholds = _compute_regime_thresholds(train_frame)
    signals = _regime_signal_series(df)
    valid_regime_rows = df["minute_index"].to_numpy(dtype=np.int64) >= _FRACTAL_FIRST_VALID_INDEX

    grouped_buckets: dict[str, list[np.ndarray]] = {"roughness": [], "cluster": [], "multiscale": []}
    for instrument in INSTRUMENTS:
        for signal_name in ("roughness", "cluster", "multiscale"):
            key = f"{instrument}_{signal_name}"
            bucket = _bucketize_signal(
                signals[key],
                q33=float(thresholds["signals"][key]["q33"]),
                q66=float(thresholds["signals"][key]["q66"]),
            )
            bucket[~valid_regime_rows] = 0
            df[f"{key}_bucket"] = bucket
            grouped_buckets[signal_name].append(bucket)

    df["regime_roughness_bucket"] = np.rint(np.mean(np.vstack(grouped_buckets["roughness"]), axis=0)).astype(np.int64)
    df["regime_cluster_bucket"] = np.rint(np.mean(np.vstack(grouped_buckets["cluster"]), axis=0)).astype(np.int64)
    df["regime_multiscale_bucket"] = np.rint(np.mean(np.vstack(grouped_buckets["multiscale"]), axis=0)).astype(np.int64)
    df["regime_code"] = (
        df["regime_roughness_bucket"].astype(np.int64) * 9
        + df["regime_cluster_bucket"].astype(np.int64) * 3
        + df["regime_multiscale_bucket"].astype(np.int64)
    )
    return df, thresholds


def _apply_trinary_labels_v2(next_ret: pd.Series, tau: pd.Series | np.ndarray | float) -> pd.Series:
    tau_values = np.asarray(tau, dtype=np.float64) if not np.isscalar(tau) else float(tau)
    labels = pd.Series(np.nan, index=next_ret.index, dtype="float64")
    labels.loc[next_ret > tau_values] = 1.0
    labels.loc[next_ret < -tau_values] = -1.0
    labels.loc[next_ret.abs() <= tau_values] = 0.0
    return labels


def _dynamic_label_group_columns(df: pd.DataFrame, label_mode: str, rv_quantiles: dict[str, float]) -> pd.DataFrame:
    work = pd.DataFrame(index=df.index)
    if label_mode in {"dte_time_dynamic", "combined_dynamic"}:
        dte = pd.to_numeric(df["dte_numeric"], errors="coerce")
        minute = pd.to_numeric(df["minute_index"], errors="coerce")
        work["dte_bucket"] = np.where(dte <= 0, "0", np.where(dte <= 1, "1", "2+"))
        work["time_bucket"] = np.where(minute <= 59, "open", np.where(minute <= 179, "mid", "late"))
    if label_mode in {"rv_dynamic", "combined_dynamic"}:
        rv = pd.to_numeric(df["idx_log_rv_24"], errors="coerce").fillna(0.0)
        q33 = float(rv_quantiles.get("q33", 0.0))
        q66 = float(rv_quantiles.get("q66", q33))
        work["rv_bucket"] = np.where(rv < q33, "low", np.where(rv < q66, "mid", "high"))
    return work


def compute_labels_v2(df: pd.DataFrame, *, label_mode: str = "fixed") -> tuple[pd.DataFrame, dict[str, Any]]:
    if label_mode not in LABEL_MODES:
        raise ValueError(f"label_mode must be one of {LABEL_MODES}")
    for instrument in ("idx", "call", "put"):
        next_contract_column = f"{instrument}_same_contract_next_close"
        if instrument in {"call", "put"} and next_contract_column in df.columns:
            next_close = df[next_contract_column]
        else:
            next_close = df.groupby("trade_date")[f"{instrument}_Close"].shift(-1)
        df[f"{instrument}_next_ret"] = next_close / df[f"{instrument}_Close"] - 1.0

    train_mask = df["split"] == "train"
    base_thresholds = {
        instrument: float(np.percentile(df.loc[train_mask, f"{instrument}_next_ret"].abs().dropna(), 33.0))
        for instrument in ("idx", "call", "put")
    }
    thresholds: dict[str, Any] = {
        "label_mode": label_mode,
        "percentile": 33.0,
        "train_rows": int(train_mask.sum()),
        "tau_idx": base_thresholds["idx"],
        "tau_call": base_thresholds["call"],
        "tau_put": base_thresholds["put"],
    }
    if label_mode == "fixed":
        for instrument in ("idx", "call", "put"):
            df[f"{instrument}_label"] = _apply_trinary_labels_v2(
                df[f"{instrument}_next_ret"],
                base_thresholds[instrument],
            )
        return df, thresholds

    train_rv = pd.to_numeric(df.loc[train_mask, "idx_log_rv_24"], errors="coerce").dropna()
    rv_quantiles = {
        "q33": float(np.quantile(train_rv, 1.0 / 3.0)) if not train_rv.empty else 0.0,
        "q66": float(np.quantile(train_rv, 2.0 / 3.0)) if not train_rv.empty else 0.0,
    }
    groups = _dynamic_label_group_columns(df, label_mode, rv_quantiles)
    group_columns = list(groups.columns)
    thresholds["rv_quantiles"] = rv_quantiles
    thresholds["group_columns"] = group_columns
    thresholds["group_thresholds"] = {}

    for instrument in ("idx", "call", "put"):
        tau_by_row = pd.Series(base_thresholds[instrument], index=df.index, dtype="float64")
        thresholds["group_thresholds"][instrument] = {}
        if group_columns:
            grouped_train = pd.concat(
                [groups.loc[train_mask, group_columns], df.loc[train_mask, f"{instrument}_next_ret"].abs()],
                axis=1,
            ).dropna()
            grouped_train = grouped_train.rename(columns={f"{instrument}_next_ret": "abs_next_ret"})
            for group_key, group in grouped_train.groupby(group_columns, sort=True):
                key_tuple = group_key if isinstance(group_key, tuple) else (group_key,)
                key = "|".join(str(part) for part in key_tuple)
                tau = float(np.percentile(group["abs_next_ret"], 33.0)) if len(group.index) >= 20 else base_thresholds[instrument]
                thresholds["group_thresholds"][instrument][key] = tau
            for row_key, tau in thresholds["group_thresholds"][instrument].items():
                parts = row_key.split("|")
                mask = np.ones(len(df.index), dtype=bool)
                for column, value in zip(group_columns, parts):
                    mask &= groups[column].astype(str).to_numpy() == value
                tau_by_row.loc[mask] = float(tau)
        df[f"{instrument}_label"] = _apply_trinary_labels_v2(df[f"{instrument}_next_ret"], tau_by_row)
    return df, thresholds


def apply_train_only_clipping_v2(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    train_mask = df["split"] == "train"
    metadata: dict[str, Any] = {
        "method": "train_quantile_clip",
        "lower_quantile": _CLIP_LOWER_QUANTILE,
        "upper_quantile": _CLIP_UPPER_QUANTILE,
        "columns": {},
    }
    candidate_columns = [column for column in df.columns if column.startswith("z_")]
    if not candidate_columns:
        candidate_columns = _get_all_engineered_numeric_cols_v2()
    for column in candidate_columns:
        if column not in df.columns:
            continue
        values = pd.to_numeric(df[column], errors="coerce")
        train_values = values.loc[train_mask & values.notna()]
        if train_values.empty:
            continue
        lower = float(train_values.quantile(_CLIP_LOWER_QUANTILE))
        upper = float(train_values.quantile(_CLIP_UPPER_QUANTILE))
        if not np.isfinite(lower) or not np.isfinite(upper) or upper < lower:
            continue
        clipped = values.clip(lower=lower, upper=upper)
        changed = (clipped.to_numpy(dtype=np.float64) != values.to_numpy(dtype=np.float64)) & values.notna().to_numpy()
        if bool(changed.any()):
            df[column] = clipped
            metadata["columns"][column] = {
                "lower": lower,
                "upper": upper,
                "clipped_rows": int(changed.sum()),
            }
    return df, metadata


def _get_v2_market_texture_feature_names() -> list[str]:
    texture = list(_get_v1_market_texture_feature_names())
    for instrument in INSTRUMENTS:
        texture.extend(
            [
                f"{instrument}_log_rv_24",
                f"{instrument}_rv_8_to_24",
                f"{instrument}_rv_3_to_24",
                f"{instrument}_rv_scale_slope_3_8_24",
                f"{instrument}_absret_acf_mean_1_5",
                f"{instrument}_absret_acf_mean_1_8",
                f"{instrument}_sqret_acf_mean_1_5",
                f"{instrument}_sqret_acf_mean_1_8",
                f"{instrument}_log_rv3_roughness_8",
                f"{instrument}_log_rv3_roughness_20",
                f"{instrument}_absret_mean3_roughness_24",
                f"{instrument}_hurst_q1_1m_30",
                f"{instrument}_hurst_q2_1m_30",
                f"{instrument}_hurst_q3_1m_30",
                f"{instrument}_hurst_q1_1m_60_r2",
                f"{instrument}_hurst_q2_1m_60_r2",
                f"{instrument}_hurst_q3_1m_60_r2",
                f"{instrument}_delta_h_q1_q2_1m_30",
                f"{instrument}_delta_h_q1_q3_1m_30",
                f"{instrument}_dfa_alpha_1m_30",
                f"{instrument}_dfa_alpha_1m_60_r2",
                f"{instrument}_mfdfa_width_1m_30",
            ]
        )

    texture.extend(
        [
            "call_minus_idx_rv_scale_slope",
            "put_minus_idx_rv_scale_slope",
            "call_minus_put_rv_scale_slope",
            "call_minus_idx_hurst_q2_1m_30",
            "put_minus_idx_hurst_q2_1m_30",
            "call_minus_put_hurst_q2_1m_30",
            "call_minus_put_delta_h_q1_q3_1m_30",
            "option_avg_hurst_q2_minus_idx",
            "option_mfdfa_width_imbalance",
            "call_idx_beta_20",
            "put_idx_beta_20",
            "call_resid_vs_idx_1",
            "put_resid_vs_idx_1",
            "option_common_shock_1",
            "option_directional_spread_1",
        ]
    )

    for relation_column in RELATION_COLS_FOR_INSTABILITY:
        texture.extend(
            [
                f"{relation_column}_abs_delta_acf_mean_1_5",
                f"{relation_column}_abs_delta_acf_mean_1_8",
                f"{relation_column}_abs_delta_acf_mean_1_20",
                f"{relation_column}_high_change_share_20",
                f"{relation_column}_high_change_run_length_20",
                f"{relation_column}_top3_abs_delta_share_20",
            ]
        )
    return texture


def _get_v2_regime_feature_names() -> list[str]:
    per_instrument = [
        f"{instrument}_{signal_name}_bucket"
        for instrument in INSTRUMENTS
        for signal_name in ("roughness", "cluster", "multiscale")
    ]
    return [
        *per_instrument,
        "regime_roughness_bucket",
        "regime_cluster_bucket",
        "regime_multiscale_bucket",
        "regime_code",
    ]


def _get_v2_zero_warmup_specs() -> list[tuple[str, int]]:
    specs: list[tuple[str, int]] = []
    for instrument in INSTRUMENTS:
        specs.extend(
            [
                (f"{instrument}_log_rv_24", _RV24_FIRST_VALID_INDEX - 1),
                (f"{instrument}_rv_8_to_24", _RV24_FIRST_VALID_INDEX - 1),
                (f"{instrument}_rv_3_to_24", _RV24_FIRST_VALID_INDEX - 1),
                (f"{instrument}_rv_scale_slope_3_8_24", _RV24_FIRST_VALID_INDEX - 1),
                (f"{instrument}_absret_acf_mean_1_5", _FRACTAL_FIRST_VALID_INDEX - 1),
                (f"{instrument}_absret_acf_mean_1_8", _FRACTAL_FIRST_VALID_INDEX - 1),
                (f"{instrument}_sqret_acf_mean_1_5", _FRACTAL_FIRST_VALID_INDEX - 1),
                (f"{instrument}_sqret_acf_mean_1_8", _FRACTAL_FIRST_VALID_INDEX - 1),
                (f"{instrument}_log_rv3_roughness_8", _ROUGHNESS8_ON_RV3_FIRST_VALID_INDEX - 1),
                (f"{instrument}_log_rv3_roughness_20", _ROUGHNESS20_ON_RV3_FIRST_VALID_INDEX - 1),
                (
                    f"{instrument}_absret_mean3_roughness_24",
                    _ROUGHNESS24_ON_ABSRET_MEAN3_FIRST_VALID_INDEX - 1,
                ),
                (f"{instrument}_hurst_q1_1m_30", _FRACTAL_FIRST_VALID_INDEX - 1),
                (f"{instrument}_hurst_q2_1m_30", _FRACTAL_FIRST_VALID_INDEX - 1),
                (f"{instrument}_hurst_q3_1m_30", _FRACTAL_FIRST_VALID_INDEX - 1),
                (f"{instrument}_hurst_q1_1m_60_r2", _FRACTAL_FIRST_VALID_INDEX - 1),
                (f"{instrument}_hurst_q2_1m_60_r2", _FRACTAL_FIRST_VALID_INDEX - 1),
                (f"{instrument}_hurst_q3_1m_60_r2", _FRACTAL_FIRST_VALID_INDEX - 1),
                (f"{instrument}_delta_h_q1_q2_1m_30", _FRACTAL_FIRST_VALID_INDEX - 1),
                (f"{instrument}_delta_h_q1_q3_1m_30", _FRACTAL_FIRST_VALID_INDEX - 1),
                (f"{instrument}_dfa_alpha_1m_30", _FRACTAL_FIRST_VALID_INDEX - 1),
                (f"{instrument}_dfa_alpha_1m_60_r2", _FRACTAL_FIRST_VALID_INDEX - 1),
                (f"{instrument}_mfdfa_width_1m_30", _FRACTAL_FIRST_VALID_INDEX - 1),
            ]
        )

    specs.extend(
        [
            ("call_minus_idx_rv_scale_slope", _RV24_FIRST_VALID_INDEX - 1),
            ("put_minus_idx_rv_scale_slope", _RV24_FIRST_VALID_INDEX - 1),
            ("call_minus_put_rv_scale_slope", _RV24_FIRST_VALID_INDEX - 1),
            ("call_minus_idx_hurst_q2_1m_30", _FRACTAL_FIRST_VALID_INDEX - 1),
            ("put_minus_idx_hurst_q2_1m_30", _FRACTAL_FIRST_VALID_INDEX - 1),
            ("call_minus_put_hurst_q2_1m_30", _FRACTAL_FIRST_VALID_INDEX - 1),
            ("call_minus_put_delta_h_q1_q3_1m_30", _FRACTAL_FIRST_VALID_INDEX - 1),
            ("option_avg_hurst_q2_minus_idx", _FRACTAL_FIRST_VALID_INDEX - 1),
            ("option_mfdfa_width_imbalance", _FRACTAL_FIRST_VALID_INDEX - 1),
            ("call_idx_beta_20", _ECONOMIC_COUPLING_FIRST_VALID_INDEX - 1),
            ("put_idx_beta_20", _ECONOMIC_COUPLING_FIRST_VALID_INDEX - 1),
            ("call_resid_vs_idx_1", _ECONOMIC_COUPLING_FIRST_VALID_INDEX - 1),
            ("put_resid_vs_idx_1", _ECONOMIC_COUPLING_FIRST_VALID_INDEX - 1),
        ]
    )

    for relation_column in RELATION_COLS_FOR_INSTABILITY:
        specs.extend(
            [
                (f"{relation_column}_abs_delta_acf_mean_1_5", _FRACTAL_FIRST_VALID_INDEX - 1),
                (f"{relation_column}_abs_delta_acf_mean_1_8", _FRACTAL_FIRST_VALID_INDEX - 1),
                (f"{relation_column}_abs_delta_acf_mean_1_20", _FRACTAL_FIRST_VALID_INDEX - 1),
                (
                    f"{relation_column}_high_change_share_20",
                    _RELATIONAL_HIGH_CHANGE_SHARE_FIRST_VALID_INDEX - 1,
                ),
                (
                    f"{relation_column}_high_change_run_length_20",
                    _RELATIONAL_HIGH_CHANGE_EVENT_FIRST_VALID_INDEX - 1,
                ),
                (f"{relation_column}_top3_abs_delta_share_20", 18),
            ]
        )
    return specs


def _get_all_engineered_numeric_cols_v2() -> list[str]:
    local = [f"{instrument}_{name}" for instrument in INSTRUMENTS for name in LOCAL_STATE_FEATURE_NAMES]
    cross = [f"{prefix}_{name}" for _, _, prefix in CROSS_PAIRS for name in CROSS_RELATION_NAMES]
    calendar = ["dte_numeric", "dte_inverse", "weekday_numeric"]
    return local + cross + _get_v2_market_texture_feature_names() + calendar


def compute_zscore_features_v2(df: pd.DataFrame) -> pd.DataFrame:
    for column in _get_all_engineered_numeric_cols_v2():
        if column in df.columns:
            df[f"z_{column}"] = compute_causal_zscore(df[column])
    return df


def _get_zscore_feature_names_v2() -> list[str]:
    return [f"z_{column}" for column in _get_all_engineered_numeric_cols_v2()]


def _load_v1_default_feature_columns_for_v2() -> list[str]:
    manifest_path = CANONICAL_FEATURE_DATASET_ROOT / FEATURE_MANIFEST_FILENAME
    if not manifest_path.exists():
        return []
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return list(manifest.get("default_model_feature_columns", []))


def _is_formal_or_roughness_column(column: str) -> bool:
    markers = ("hurst_", "delta_h_", "dfa_alpha", "mfdfa_width", "roughness")
    return any(marker in column for marker in markers)


def _is_compact_v2_default_column(column: str) -> bool:
    if not column.startswith("z_") or column == "z_weekday_numeric":
        return False
    raw = column[2:]
    if _is_formal_or_roughness_column(raw):
        return False
    # The compact default intentionally keeps V2 lean: multiscale and selected
    # cross-relational state stay in, while clustering/instability remains ablation-only.
    selected_markers = (
        "logret_1",
        "absret_1",
        "sqret_1",
        "log_rv_24",
        "rv_8_to_24",
        "rv_3_to_24",
        "rv_scale_slope_3_8_24",
        "call_minus_idx_rv_scale_slope",
        "put_minus_idx_rv_scale_slope",
        "call_minus_put_rv_scale_slope",
    )
    return any(marker in raw for marker in selected_markers)


def _get_default_model_feature_columns_v2() -> list[str]:
    v1_columns = set(_load_v1_default_feature_columns_for_v2())
    zscore_columns = [
        column
        for column in _get_zscore_feature_names_v2()
        if not _is_formal_or_roughness_column(column[2:] if column.startswith("z_") else column)
        and (column in v1_columns or _is_compact_v2_default_column(column))
    ]
    binary_columns = [
        "is_expiry_day",
        "is_near_expiry",
        "weekday_1",
        "weekday_2",
        "weekday_3",
        "weekday_4",
        "weekday_5",
    ]
    return zscore_columns + binary_columns


def _default_feature_pruning_priority_v2(
    column: str,
    *,
    v1_default_columns: set[str],
) -> tuple[int, int, int, int, int, int, str]:
    raw = column[2:] if column.startswith("z_") else column
    # Prefer the frozen V1 benchmark subset first, then lower-complexity signals.
    derived_markers = (
        "minus",
        "corr",
        "same_sign",
        "opposite_sign",
        "high_change",
        "top3_abs_delta",
        "abs_delta_acf",
    )
    multiscale_markers = ("log_rv_24", "rv_8_to_24", "rv_3_to_24", "rv_scale_slope_3_8_24")
    clustering_markers = (
        "absret_acf_mean",
        "sqret_acf_mean",
        "abs_delta_acf_mean",
        "high_change",
        "top3_abs_delta",
    )
    if column in v1_default_columns:
        family_rank = 0
    elif any(marker in raw for marker in multiscale_markers):
        family_rank = 1
    elif any(marker in raw for marker in clustering_markers):
        family_rank = 2
    else:
        family_rank = 3
    is_calendar_binary = int(raw not in {"is_expiry_day", "is_near_expiry", "weekday_1", "weekday_2", "weekday_3", "weekday_4", "weekday_5"})
    has_derived_pairwise_structure = int(any(marker in raw for marker in derived_markers))
    return (
        int(column not in v1_default_columns),
        family_rank,
        is_calendar_binary,
        has_derived_pairwise_structure,
        raw.count("_"),
        len(raw),
        raw,
    )


def _prune_correlated_default_features(
    df: pd.DataFrame,
    default_columns: list[str],
) -> tuple[list[str], dict[str, Any]]:
    # Convert once to a dense numeric matrix.  On the full contract-aware
    # frame, Pandas' block-wise replace/corr path can fail after CSV writing.
    train_values = df.loc[df["split"] == "train", default_columns].to_numpy(
        dtype=np.float64,
        copy=True,
        na_value=np.nan,
    )
    np.nan_to_num(train_values, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    if len(train_values) < 2:
        corr = np.zeros((len(default_columns), len(default_columns)), dtype=float)
    else:
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.abs(np.corrcoef(train_values, rowvar=False))
        corr[~np.isfinite(corr)] = 0.0
    column_positions = {column: position for position, column in enumerate(default_columns)}
    v1_default_columns = set(_load_v1_default_feature_columns_for_v2())
    ordered_columns = sorted(
        default_columns,
        key=lambda column: _default_feature_pruning_priority_v2(
            column,
            v1_default_columns=v1_default_columns,
        ),
    )
    kept: list[str] = []
    dropped: list[dict[str, Any]] = []
    dropped_set: set[str] = set()
    for column in ordered_columns:
        if column in dropped_set:
            continue
        for kept_column in kept:
            value = float(corr[column_positions[column], column_positions[kept_column]])
            if np.isfinite(value) and value >= _CORRELATION_PRUNE_THRESHOLD:
                dropped_set.add(column)
                dropped.append(
                    {
                        "dropped_feature": column,
                        "kept_feature": kept_column,
                        "abs_correlation": value,
                    }
                )
                break
        if column not in dropped_set:
            kept.append(column)
    kept_set = set(kept)
    kept_in_default_order = [column for column in default_columns if column in kept_set]
    return kept_in_default_order, {
        "method": "train_abs_correlation_prune",
        "threshold": _CORRELATION_PRUNE_THRESHOLD,
        "selection_policy": "prefer_v1_then_lower_complexity",
        "dropped_features": dropped,
    }


def _get_audit_columns_v2(df: pd.DataFrame) -> list[str]:
    model_columns = set(_get_default_model_feature_columns_v2())
    label_columns = {*_get_label_columns(), "idx_next_ret", "idx_label"}
    identity_columns = {"DateTime", "trade_date", "minute_index", "split"}
    regime_columns = set(_get_v2_regime_feature_names())
    special_columns = model_columns | label_columns | identity_columns | regime_columns
    return [column for column in df.columns if column not in special_columns]


def build_feature_manifest_v2(
    df: pd.DataFrame,
    *,
    clipping_metadata: dict[str, Any] | None = None,
    pruning_metadata: dict[str, Any] | None = None,
    label_mode: str = "fixed",
    contract_aware: bool = False,
) -> dict[str, Any]:
    market_texture = _get_v2_market_texture_feature_names()
    regime_features = _get_v2_regime_feature_names()
    zscore_features = _get_zscore_feature_names_v2()
    labels = [*_get_label_columns(), "idx_next_ret", "idx_label"]
    unpruned_default_columns = _get_default_model_feature_columns_v2()
    default_columns, computed_pruning_metadata = _prune_correlated_default_features(
        df,
        unpruned_default_columns,
    )
    pruning_payload = pruning_metadata or computed_pruning_metadata
    audit_columns = _get_audit_columns_v2(df)

    split_ranges = {
        split: {"start": start.isoformat(), "end": end.isoformat()}
        for split, (start, end) in SPLIT_RANGES.items()
    }

    return {
        "dataset_semantics": {
            "option_contract_handling": (
                "same_contract" if contract_aware else "rolling_atm"
            ),
        },
        "feature_groups": {
            "local_state_features": sorted(_get_local_state_feature_names()),
            "cross_relation_features": sorted(_get_cross_relation_feature_names()),
            "market_texture_features": sorted(market_texture),
            "regime_features": sorted(regime_features),
            "calendar_expiry_features": sorted(_get_calendar_expiry_feature_names()),
            "zscore_features": sorted(zscore_features),
            "labels": sorted(labels),
            "audit_columns": sorted(audit_columns),
        },
        "default_model_feature_columns": sorted(default_columns),
        "unpruned_default_model_feature_columns": sorted(unpruned_default_columns),
        "default_feature_policy": {
            "name": "v2_gated_compact_default",
            "description": "V1 default subset plus lagged returns, multiscale volatility, and selected cross-relational state; clustering, formal fractal, and roughness are ablation-only.",
        },
        "correlation_pruning": pruning_payload,
        "train_only_clipping": clipping_metadata or {},
        "label_mode": label_mode,
        "label_columns": sorted(labels),
        "split_ranges": split_ranges,
    }


def write_regime_thresholds(output_root: Path, thresholds: dict[str, Any]) -> None:
    path = output_root / REGIME_THRESHOLDS_FILENAME
    path.write_text(json.dumps(thresholds, indent=2), encoding="utf-8")


def write_split_exports(
    output_root: Path,
    *,
    manifest: dict[str, Any],
    thresholds: dict[str, Any],
    regime_thresholds: dict[str, Any],
) -> None:
    split_root = output_root / SPLIT_EXPORTS_DIRNAME
    split_root.mkdir(parents=True, exist_ok=True)
    split_dirs = {
        split_name: split_root / split_name for split_name in ("train", "validation", "test")
    }
    for split_dir in split_dirs.values():
        split_dir.mkdir(parents=True, exist_ok=True)

    day_dirs = sorted(
        path for path in output_root.iterdir() if path.is_dir() and path.name[:1].isdigit()
    )
    handles: dict[str, Any] = {}
    writers: dict[str, csv.DictWriter] = {}
    try:
        for split_name, split_dir in split_dirs.items():
            handle = (split_dir / FEATURES_FILENAME).open("w", encoding="utf-8", newline="")
            handles[split_name] = handle

        header: list[str] | None = None
        for day_dir in day_dirs:
            with (day_dir / FEATURES_FILENAME).open("r", encoding="utf-8", newline="") as source_handle:
                reader = csv.DictReader(source_handle)
                if header is None:
                    header = list(reader.fieldnames or [])
                    for split_name, handle in handles.items():
                        writer = csv.DictWriter(handle, fieldnames=header)
                        writer.writeheader()
                        writers[split_name] = writer
                for row in reader:
                    split_name = row.get("split", "")
                    if split_name in writers:
                        writers[split_name].writerow(row)
    finally:
        for handle in handles.values():
            handle.close()

    for split_dir in split_dirs.values():
        write_manifest(split_dir, manifest)
        write_label_thresholds(split_dir, thresholds)
        write_regime_thresholds(split_dir, regime_thresholds)


def build_feature_dataset_v2(
    input_root: Path,
    output_root: Path,
    *,
    expected_day_count: int = 488,
    label_mode: str = "fixed",
    contract_bar_root: Path | None = None,
) -> dict[str, Any]:
    print("[build-v2] loading merged chronological frame...")
    df = load_merged_chronological_frame(input_root)
    contract_history: pd.DataFrame | None = None
    if contract_bar_root is not None:
        print("[build-v2] attaching same-contract option bars...")
        df, contract_history = attach_contract_aware_option_data(
            df,
            input_root=input_root,
            contract_bar_root=contract_bar_root,
        )
    df = df.sort_values(["trade_date", "minute_index"], kind="stable").reset_index(drop=True)

    print("[build-v2] computing local state features...")
    df = compute_local_state_features(df)

    print("[build-v2] computing cross relation features...")
    df = compute_cross_relation_features(df)

    print("[build-v2] computing V2 market texture and fractal features...")
    df = compute_market_texture_features_v2(df, contract_history=contract_history)

    print("[build-v2] computing calendar and expiry features...")
    df = compute_calendar_expiry_features(df)

    print("[build-v2] assigning splits...")
    df = assign_splits(df)

    print(f"[build-v2] computing labels ({label_mode})...")
    df, thresholds = compute_labels_v2(df, label_mode=label_mode)

    print("[build-v2] computing train-derived regime buckets...")
    df, regime_thresholds = compute_regime_features(df)

    print("[build-v2] computing V2 z-score features...")
    df = compute_zscore_features_v2(df)

    print("[build-v2] applying train-only clipping...")
    df, clipping_metadata = apply_train_only_clipping_v2(df)

    print("[build-v2] writing per-day feature files...")
    write_per_day_features(df, output_root)

    print("[build-v2] building manifest and split exports...")
    manifest = build_feature_manifest_v2(
        df,
        clipping_metadata=clipping_metadata,
        label_mode=label_mode,
        contract_aware=contract_bar_root is not None,
    )
    write_manifest(output_root, manifest)
    write_label_thresholds(output_root, thresholds)
    write_regime_thresholds(output_root, regime_thresholds)
    write_build_summary(output_root, df)
    write_split_exports(
        output_root,
        manifest=manifest,
        thresholds=thresholds,
        regime_thresholds=regime_thresholds,
    )

    print("[build-v2] verifying written V2 feature dataset...")
    verification_report = verify_feature_dataset_v2(
        output_root=output_root,
        expected_day_count=expected_day_count,
    )
    if verification_report["issues"]:
        raise RuntimeError(
            f"V2 feature dataset verification failed: {verification_report['summary']}; "
            f"issues={verification_report['issues']}"
        )

    summary = {
        "days": int(df["trade_date"].nunique()),
        "total_rows": int(len(df.index)),
        "train_rows": int((df["split"] == "train").sum()),
        "validation_rows": int((df["split"] == "validation").sum()),
        "test_rows": int((df["split"] == "test").sum()),
        "total_columns": int(len(df.columns)),
        "local_state_features": int(len(manifest["feature_groups"]["local_state_features"])),
        "cross_relation_features": int(len(manifest["feature_groups"]["cross_relation_features"])),
        "market_texture_features": int(len(manifest["feature_groups"]["market_texture_features"])),
        "regime_features": int(len(manifest["feature_groups"]["regime_features"])),
        "calendar_expiry_features": int(len(manifest["feature_groups"]["calendar_expiry_features"])),
        "zscore_features": int(len(manifest["feature_groups"]["zscore_features"])),
        "default_model_feature_columns": int(len(manifest["default_model_feature_columns"])),
        "tau_call": float(thresholds["tau_call"]),
        "tau_put": float(thresholds["tau_put"]),
        "label_mode": label_mode,
        "contract_aware": contract_bar_root is not None,
        "verification_issues": int(verification_report["summary"]["issues_count"]),
    }
    print(
        f"[build-v2] done: {summary['days']} days, {summary['total_rows']} rows, "
        f"{summary['total_columns']} columns"
    )
    return {
        "summary": summary,
        "manifest": manifest,
        "thresholds": thresholds,
        "regime_thresholds": regime_thresholds,
        "clipping_metadata": clipping_metadata,
        "verification_report": verification_report,
    }


def _compare_frames_exact(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    if list(left.columns) != list(right.columns):
        return False
    return left.reset_index(drop=True).equals(right.reset_index(drop=True))


def verify_feature_dataset_v2(
    output_root: Path,
    *,
    expected_day_count: int = 488,
) -> dict[str, Any]:
    issues: list[str] = []
    day_dirs = sorted(
        path for path in output_root.iterdir() if path.is_dir() and path.name[:1].isdigit()
    )
    if len(day_dirs) != expected_day_count:
        issues.append(f"Expected {expected_day_count} day folders, found {len(day_dirs)}")

    manifest_path = output_root / FEATURE_MANIFEST_FILENAME
    thresholds_path = output_root / LABEL_THRESHOLDS_FILENAME
    regime_thresholds_path = output_root / REGIME_THRESHOLDS_FILENAME
    if not manifest_path.exists():
        issues.append(f"Missing feature manifest: {manifest_path}")
    if not thresholds_path.exists():
        issues.append(f"Missing label thresholds: {thresholds_path}")
    if not regime_thresholds_path.exists():
        issues.append(f"Missing regime thresholds: {regime_thresholds_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    thresholds = json.loads(thresholds_path.read_text(encoding="utf-8")) if thresholds_path.exists() else {}
    regime_thresholds = (
        json.loads(regime_thresholds_path.read_text(encoding="utf-8"))
        if regime_thresholds_path.exists()
        else {}
    )

    total_rows = 0
    frames: list[pd.DataFrame] = []
    required_identity_columns = {"DateTime", "trade_date", "minute_index", "split"}
    required_regime_columns = set(_get_v2_regime_feature_names())
    required_v2_texture_columns = set(_get_v2_market_texture_feature_names())

    for day_dir in day_dirs:
        feature_path = day_dir / FEATURES_FILENAME
        if not feature_path.exists():
            issues.append(f"{day_dir.name}: missing {FEATURES_FILENAME}")
            continue

        df = pd.read_csv(feature_path, dtype={"DateTime": "string"})
        total_rows += len(df.index)
        frames.append(df)

        missing_identity = sorted(required_identity_columns - set(df.columns))
        if missing_identity:
            issues.append(f"{day_dir.name}: missing required identity columns {missing_identity}")
            continue

        if len(df.index) != EXPECTED_MINUTES_PER_DAY:
            issues.append(f"{day_dir.name}: expected {EXPECTED_MINUTES_PER_DAY} rows, found {len(df.index)}")

        if not df["trade_date"].astype(str).eq(day_dir.name).all():
            issues.append(f"{day_dir.name}: trade_date values do not match folder name")
        if df["minute_index"].tolist() != list(range(EXPECTED_MINUTES_PER_DAY)):
            issues.append(f"{day_dir.name}: minute_index is not 0..300")

        for label_column in ("idx_next_ret", "call_next_ret", "put_next_ret", "idx_label", "call_label", "put_label"):
            if label_column not in df.columns:
                issues.append(f"{day_dir.name}: missing {label_column}")
                continue
            na_mask = df[label_column].isna()
            if int(na_mask.sum()) != 1:
                issues.append(f"{day_dir.name}: {label_column} has {int(na_mask.sum())} NaN values (expected 1)")
            if not bool(na_mask.iloc[-1]):
                issues.append(f"{day_dir.name}: {label_column} NaN is not on final row")

        split_values = set(df["split"].astype(str).unique())
        if len(split_values) != 1:
            issues.append(f"{day_dir.name}: expected exactly one split value, found {sorted(split_values)}")
        else:
            actual_split = next(iter(split_values))
            expected_split = _split_for_date(date.fromisoformat(day_dir.name))
            if actual_split != expected_split:
                issues.append(f"{day_dir.name}: split={actual_split}, expected {expected_split}")

        missing_v2_texture = sorted(required_v2_texture_columns - set(df.columns))
        if missing_v2_texture:
            issues.append(f"{day_dir.name}: missing V2 texture columns {missing_v2_texture[:5]}")
        missing_regime = sorted(required_regime_columns - set(df.columns))
        if missing_regime:
            issues.append(f"{day_dir.name}: missing regime columns {missing_regime}")

        if manifest:
            default_columns = manifest.get("default_model_feature_columns", [])
            for column in default_columns:
                if column not in df.columns:
                    issues.append(f"{day_dir.name}: missing default model column {column}")
                    continue
                values = pd.to_numeric(df[column], errors="coerce")
                if not np.isfinite(values).all():
                    issues.append(f"{day_dir.name}: {column} has non-finite values")

            for group_name, columns in manifest.get("feature_groups", {}).items():
                if group_name in {"labels", "audit_columns"}:
                    continue
                missing_group_columns = [column for column in columns if column not in df.columns]
                if missing_group_columns:
                    issues.append(
                        f"{day_dir.name}: missing columns from {group_name}: {missing_group_columns[:5]}"
                    )
                for column in columns:
                    if column not in df.columns:
                        continue
                    values = pd.to_numeric(df[column], errors="coerce")
                    if not np.isfinite(values).all():
                        issues.append(f"{day_dir.name}: {column} has non-finite values")

        weekday_columns = [f"weekday_{weekday}" for weekday in range(1, 6)]
        if not df[weekday_columns].sum(axis=1).eq(1).all():
            issues.append(f"{day_dir.name}: weekday one-hot rows do not sum to 1")

        if {"call_DTE", "put_DTE", "dte_numeric", "dte_inverse"} <= set(df.columns):
            call_dte = pd.to_numeric(df["call_DTE"], errors="coerce")
            put_dte = pd.to_numeric(df["put_DTE"], errors="coerce")
            dte_numeric = pd.to_numeric(df["dte_numeric"], errors="coerce")
            if not call_dte.equals(put_dte):
                issues.append(f"{day_dir.name}: call_DTE and put_DTE mismatch")
            if not dte_numeric.equals(call_dte.astype(dte_numeric.dtype)):
                issues.append(f"{day_dir.name}: dte_numeric does not match source DTE")
            expected_inverse = 1.0 / (dte_numeric + 1.0)
            if not np.allclose(df["dte_inverse"], expected_inverse):
                issues.append(f"{day_dir.name}: dte_inverse mismatch")

        for instrument in INSTRUMENTS:
            for first_row_column in (
                f"{instrument}_logret_1",
                f"{instrument}_absret_1",
                f"{instrument}_sqret_1",
            ):
                if float(df.loc[0, first_row_column]) != 0.0:
                    issues.append(f"{day_dir.name}: {first_row_column} first row != 0")

        for column, last_insufficient_index in _get_v2_zero_warmup_specs():
            if column not in df.columns:
                continue
            warmup_values = pd.to_numeric(
                df.loc[:last_insufficient_index, column],
                errors="coerce",
            )
            if not np.allclose(warmup_values.to_numpy(dtype=np.float64), 0.0, atol=1e-12):
                issues.append(
                    f"{day_dir.name}: {column} warmup rows 0..{last_insufficient_index} are not all zero"
                )

        for regime_column in _get_v2_regime_feature_names():
            if regime_column not in df.columns:
                continue
            if not pd.to_numeric(df.loc[: _FRACTAL_FIRST_VALID_INDEX - 1, regime_column], errors="coerce").eq(0).all():
                issues.append(
                    f"{day_dir.name}: {regime_column} warmup rows 0..{_FRACTAL_FIRST_VALID_INDEX - 1} are not neutral"
                )

        for left, right, prefix in TEXTURE_PAIRS:
            if not np.allclose(
                df[f"{prefix}_log_rv20"],
                df[f"{left}_log_rv_20"] - df[f"{right}_log_rv_20"],
                equal_nan=True,
            ):
                issues.append(f"{day_dir.name}: {prefix}_log_rv20 mismatch")
            if not np.allclose(
                df[f"{prefix}_absret_roughness_20"],
                df[f"{left}_absret_roughness_20"] - df[f"{right}_absret_roughness_20"],
                equal_nan=True,
            ):
                issues.append(f"{day_dir.name}: {prefix}_absret_roughness_20 mismatch")

        if not np.allclose(
            df["call_minus_idx_rv_scale_slope"],
            df["call_rv_scale_slope_3_8_24"] - df["idx_rv_scale_slope_3_8_24"],
            equal_nan=True,
        ):
            issues.append(f"{day_dir.name}: call_minus_idx_rv_scale_slope mismatch")
        if not np.allclose(
            df["put_minus_idx_rv_scale_slope"],
            df["put_rv_scale_slope_3_8_24"] - df["idx_rv_scale_slope_3_8_24"],
            equal_nan=True,
        ):
            issues.append(f"{day_dir.name}: put_minus_idx_rv_scale_slope mismatch")
        if not np.allclose(
            df["call_minus_put_rv_scale_slope"],
            df["call_rv_scale_slope_3_8_24"] - df["put_rv_scale_slope_3_8_24"],
            equal_nan=True,
        ):
            issues.append(f"{day_dir.name}: call_minus_put_rv_scale_slope mismatch")
        if not np.allclose(
            df["option_avg_hurst_q2_minus_idx"],
            ((df["call_hurst_q2_1m_30"] + df["put_hurst_q2_1m_30"]) / 2.0) - df["idx_hurst_q2_1m_30"],
            equal_nan=True,
        ):
            issues.append(f"{day_dir.name}: option_avg_hurst_q2_minus_idx mismatch")
        if not np.allclose(
            df["option_mfdfa_width_imbalance"],
            df["call_mfdfa_width_1m_30"] - df["put_mfdfa_width_1m_30"],
            equal_nan=True,
        ):
            issues.append(f"{day_dir.name}: option_mfdfa_width_imbalance mismatch")

        for relation_column in RELATION_COLS_FOR_INSTABILITY:
            expected_abs_delta = df[relation_column].diff().abs().fillna(0.0)
            if not np.allclose(
                df[f"{relation_column}_abs_delta"],
                expected_abs_delta,
                equal_nan=True,
            ):
                issues.append(f"{day_dir.name}: {relation_column}_abs_delta mismatch")

        bucket_columns = [
            "regime_roughness_bucket",
            "regime_cluster_bucket",
            "regime_multiscale_bucket",
        ]
        for column in bucket_columns:
            values = pd.to_numeric(df[column], errors="coerce")
            if not values.isin([0, 1, 2]).all():
                issues.append(f"{day_dir.name}: {column} outside 0/1/2")
        expected_regime_code = (
            df["regime_roughness_bucket"].astype(np.int64) * 9
            + df["regime_cluster_bucket"].astype(np.int64) * 3
            + df["regime_multiscale_bucket"].astype(np.int64)
        )
        if not np.array_equal(df["regime_code"].to_numpy(dtype=np.int64), expected_regime_code.to_numpy(dtype=np.int64)):
            issues.append(f"{day_dir.name}: regime_code mismatch")

    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not combined.empty:
        expected_counts = {"train": 102641, "validation": 21973, "test": 22274}
        if expected_day_count == 488:
            for split_name, expected_count in expected_counts.items():
                actual_count = int((combined["split"] == split_name).sum())
                if actual_count != expected_count:
                    issues.append(f"split counts: {split_name}={actual_count}, expected {expected_count}")
        v1_day_dirs = sorted(
            path for path in CANONICAL_FEATURE_DATASET_ROOT.iterdir()
            if CANONICAL_FEATURE_DATASET_ROOT.exists() and path.is_dir() and path.name[:1].isdigit()
        ) if CANONICAL_FEATURE_DATASET_ROOT.exists() else []
        if expected_day_count == 488 and v1_day_dirs:
            v1_identity_frames: list[pd.DataFrame] = []
            for day_dir in v1_day_dirs:
                feature_path = day_dir / FEATURES_FILENAME
                if feature_path.exists():
                    v1_identity_frames.append(pd.read_csv(feature_path, dtype={"DateTime": "string"})[["DateTime", "trade_date", "minute_index", "split"]])
            if v1_identity_frames:
                v1_identity = pd.concat(v1_identity_frames, ignore_index=True)
                v2_identity = combined[["DateTime", "trade_date", "minute_index", "split"]].reset_index(drop=True)
                if not _compare_frames_exact(v2_identity, v1_identity):
                    issues.append("row identity mismatch versus V1 feature dataset")
    if thresholds and not combined.empty:
        train_mask = combined["split"] == "train"
        expected_train_rows = int(train_mask.sum())
        if int(thresholds.get("train_rows", -1)) != expected_train_rows:
            issues.append(
                f"thresholds: train_rows={thresholds.get('train_rows')}, expected {expected_train_rows}"
            )
        expected_tau_call = float(
            np.percentile(combined.loc[train_mask, "call_next_ret"].abs().dropna(), 33.0)
        )
        expected_tau_put = float(
            np.percentile(combined.loc[train_mask, "put_next_ret"].abs().dropna(), 33.0)
        )
        if not math.isclose(
            float(thresholds.get("tau_call", np.nan)),
            expected_tau_call,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            issues.append(f"thresholds: tau_call={thresholds.get('tau_call')}, expected {expected_tau_call}")
        if not math.isclose(
            float(thresholds.get("tau_put", np.nan)),
            expected_tau_put,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            issues.append(f"thresholds: tau_put={thresholds.get('tau_put')}, expected {expected_tau_put}")

    if regime_thresholds and not combined.empty:
        recomputed = _compute_regime_thresholds(combined.loc[combined["split"] == "train"].copy())
        if regime_thresholds.get("bucket_method") != recomputed.get("bucket_method"):
            issues.append("regime thresholds: bucket_method mismatch")
        for signal_name in thresholds_signal_names(regime_thresholds):
            actual_signal = regime_thresholds.get("signals", {}).get(signal_name, {})
            expected_signal = recomputed.get("signals", {}).get(signal_name, {})
            for key in ("q33", "q66"):
                if not math.isclose(
                    float(actual_signal.get(key, np.nan)),
                    float(expected_signal.get(key, np.nan)),
                    rel_tol=0.0,
                    abs_tol=1e-9,
                ):
                    issues.append(
                        f"regime thresholds: {signal_name}.{key}={actual_signal.get(key)}, "
                        f"expected {expected_signal.get(key)}"
                    )

        valid_regime_rows = combined["minute_index"].to_numpy(dtype=np.int64) >= _FRACTAL_FIRST_VALID_INDEX
        signals = _regime_signal_series(combined)
        grouped_buckets: dict[str, list[np.ndarray]] = {"roughness": [], "cluster": [], "multiscale": []}
        for instrument in INSTRUMENTS:
            for signal_type in ("roughness", "cluster", "multiscale"):
                signal_key = f"{instrument}_{signal_type}"
                expected_bucket = _bucketize_signal(
                    signals[signal_key],
                    q33=float(regime_thresholds["signals"][signal_key]["q33"]),
                    q66=float(regime_thresholds["signals"][signal_key]["q66"]),
                )
                expected_bucket[~valid_regime_rows] = 0
                grouped_buckets[signal_type].append(expected_bucket)
                column = f"{signal_key}_bucket"
                if not np.array_equal(combined[column].to_numpy(dtype=np.int64), expected_bucket):
                    issues.append(f"regime buckets: {column} assignment mismatch")
        for signal_type in ("roughness", "cluster", "multiscale"):
            expected_combined = np.rint(np.mean(np.vstack(grouped_buckets[signal_type]), axis=0)).astype(np.int64)
            column = f"regime_{signal_type}_bucket"
            if not np.array_equal(combined[column].to_numpy(dtype=np.int64), expected_combined):
                issues.append(f"regime buckets: {column} assignment mismatch")
        for relation_column in RELATION_COLS_FOR_INSTABILITY:
            share_column = f"{relation_column}_high_change_share_20"
            if share_column not in combined.columns:
                continue
            post_warmup = pd.to_numeric(
                combined.loc[
                    combined["minute_index"] >= _RELATIONAL_HIGH_CHANGE_SHARE_FIRST_VALID_INDEX,
                    share_column,
                ],
                errors="coerce",
            ).round(_CSV_FLOAT_DECIMALS)
            if post_warmup.nunique(dropna=False) == 1 and post_warmup.shape[0] > 0:
                constant_value = float(post_warmup.iloc[0])
                if math.isclose(constant_value, 0.25, abs_tol=1e-12):
                    issues.append(
                        f"{share_column}: post-warmup values are stuck at 0.25, indicating same-window thresholding"
                    )

    split_export_root = output_root / SPLIT_EXPORTS_DIRNAME
    if not split_export_root.exists():
        issues.append(f"Missing split export root: {split_export_root}")
    elif not combined.empty:
        for split_name in ("train", "validation", "test"):
            split_dir = split_export_root / split_name
            feature_export_path = split_dir / FEATURES_FILENAME
            if not feature_export_path.exists():
                issues.append(f"Missing split export: {feature_export_path}")
                continue

            split_frame = pd.read_csv(feature_export_path, dtype={"DateTime": "string"})
            expected_frame = combined.loc[combined["split"] == split_name].reset_index(drop=True)
            if not _compare_frames_exact(split_frame, expected_frame):
                issues.append(f"split export parity failed for {split_name}")

            for metadata_filename in (
                FEATURE_MANIFEST_FILENAME,
                LABEL_THRESHOLDS_FILENAME,
                REGIME_THRESHOLDS_FILENAME,
            ):
                split_metadata_path = split_dir / metadata_filename
                root_metadata_path = output_root / metadata_filename
                if not split_metadata_path.exists():
                    issues.append(f"Missing split metadata copy: {split_metadata_path}")
                    continue
                if split_metadata_path.read_text(encoding="utf-8") != root_metadata_path.read_text(encoding="utf-8"):
                    issues.append(f"Split metadata mismatch for {split_name}: {metadata_filename}")

    if manifest:
        all_group_columns: set[str] = set()
        for group_name, columns in manifest.get("feature_groups", {}).items():
            if group_name == "audit_columns":
                continue
            for column in columns:
                if column in all_group_columns:
                    issues.append(f"manifest: {column} appears in multiple groups")
                all_group_columns.add(column)
        for default_column in manifest.get("default_model_feature_columns", []):
            if default_column not in all_group_columns:
                issues.append(f"manifest: default column {default_column} not in any feature group")

    report = {
        "summary": {
            "days": len(day_dirs),
            "total_rows": total_rows,
            "issues_count": len(issues),
        },
        "issues": issues,
    }
    write_verification_report(output_root, report)
    return report

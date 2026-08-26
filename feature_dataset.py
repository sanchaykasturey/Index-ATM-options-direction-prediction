from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from nifty_atm_pipeline import (
    CANONICAL_INDICATOR_DATASET_ROOT,
    EXPECTED_MINUTES_PER_DAY,
    iter_trade_date_dirs,
)

CANONICAL_FEATURE_DATASET_ROOT = Path("data") / "processed" / "atm-options-state-features-v1"
CANONICAL_CONTRACT_BAR_ROOT = Path("data") / "raw" / "atm-options-contract-bars-v1"
FEATURES_FILENAME = "features.csv"
FEATURE_MANIFEST_FILENAME = "_feature_manifest.json"
BUILD_SUMMARY_FILENAME = "_feature_build_summary.csv"
LABEL_THRESHOLDS_FILENAME = "_label_thresholds.json"
VERIFICATION_REPORT_FILENAME = "_verification_report.json"

EPS = 1e-12

INSTRUMENTS = ["idx", "call", "put"]

LOCAL_STATE_FEATURE_NAMES = [
    "close_ema9_lor_price",
    "close_ema20_lor_price",
    "ema9_ema20_lor_price",
    "close_ema9_bw20",
    "close_ema20_bw20",
    "ema9_ema20_bw20",
    "bb9_pos",
    "bb20_pos",
    "bb9_lower_mid_pos",
    "bb9_mid_upper_pos",
    "bb20_lower_mid_pos",
    "bb20_mid_upper_pos",
    "bb9_width_pct",
    "bb20_width_pct",
    "rsi9_pos",
    "rsi9_lor",
    "rsi9_overbought_pressure",
    "rsi9_oversold_pressure",
    "cci9_scaled_clip",
    "cci9_lor",
    "cci9_extreme_pressure",
]

CROSS_RELATION_NAMES = [
    "bb9_pos",
    "bb20_pos",
    "bb9_lower_mid_pos",
    "bb9_mid_upper_pos",
    "bb20_lower_mid_pos",
    "bb20_mid_upper_pos",
    "bb9_width_pct",
    "bb20_width_pct",
    "rsi9_pos",
    "rsi9_lor",
    "cci9_scaled_clip",
    "cci9_lor",
    "ema9_ema20_lor_price",
    "ema9_ema20_bw20",
]

CROSS_PAIRS = [
    ("idx", "call", "idx_minus_call"),
    ("idx", "put", "idx_minus_put"),
    ("put", "call", "put_minus_call"),
]

TEXTURE_PAIRS = [
    ("idx", "call", "idx_minus_call"),
    ("idx", "put", "idx_minus_put"),
    ("call", "put", "call_minus_put"),
]

RELATION_COLS_FOR_INSTABILITY = [
    "idx_minus_call_bb9_pos",
    "idx_minus_put_bb9_pos",
    "put_minus_call_bb9_pos",
    "idx_minus_call_rsi9_pos",
    "idx_minus_put_rsi9_pos",
    "put_minus_call_rsi9_pos",
]

SPLIT_RANGES = {
    "train": (date(2024, 3, 26), date(2025, 8, 13)),
    "validation": (date(2025, 8, 14), date(2025, 12, 2)),
    "test": (date(2025, 12, 3), date(2026, 3, 20)),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _signed_lor(x: pd.Series, scale: pd.Series) -> pd.Series:
    safe_scale = scale.abs().clip(lower=EPS)
    return np.sign(x) * np.log1p(x.abs() / safe_scale)


def _clip01(series: pd.Series) -> pd.Series:
    return series.clip(0.0, 1.0)


def compute_causal_zscore(series: pd.Series, window: int = 100) -> pd.Series:
    mean = series.rolling(window=window, min_periods=1).mean()
    std = series.rolling(window=window, min_periods=1).std(ddof=0)
    z = (series - mean) / std.replace(0, np.nan)
    return z.fillna(0.0)


def _split_for_date(trade_date: date) -> str:
    for name, (start, end) in SPLIT_RANGES.items():
        if start <= trade_date <= end:
            return name
    return "unknown"


# ---------------------------------------------------------------------------
# Load / merge
# ---------------------------------------------------------------------------


def load_merged_chronological_frame(input_root: Path) -> pd.DataFrame:
    day_dirs = iter_trade_date_dirs(input_root)
    all_day_frames: list[pd.DataFrame] = []

    for day_dir in day_dirs:
        nifty = pd.read_csv(day_dir / "NIFTY.csv", dtype={"DateTime": "string"})
        call = pd.read_csv(day_dir / "ATM_CALL.csv", dtype={"DateTime": "string"})
        put = pd.read_csv(day_dir / "ATM_PUT.csv", dtype={"DateTime": "string"})

        nifty_renamed = {c: f"idx_{c}" for c in nifty.columns if c != "DateTime"}
        call_renamed = {c: f"call_{c}" for c in call.columns if c != "DateTime"}
        put_renamed = {c: f"put_{c}" for c in put.columns if c != "DateTime"}

        merged = (
            nifty.rename(columns=nifty_renamed)
            .merge(call.rename(columns=call_renamed), on="DateTime")
            .merge(put.rename(columns=put_renamed), on="DateTime")
        )

        merged["trade_date"] = day_dir.name
        merged["minute_index"] = np.arange(len(merged), dtype="int64")
        all_day_frames.append(merged)

    df = pd.concat(all_day_frames, ignore_index=True)
    return df


def attach_contract_aware_option_data(
    df: pd.DataFrame,
    *,
    input_root: Path,
    contract_bar_root: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach exact same-contract neighbours and return full intraday contract histories.

    The ATM files intentionally contain a rolling strike selection. Their adjacent
    rows cannot be used as option returns when the selected strike changes, so this
    function resolves each row against the underlying per-contract bar file.
    """
    required_columns = {
        "DateTime",
        "trade_date",
        "minute_index",
        "call_Close",
        "call_Strike",
        "put_Close",
        "put_Strike",
    }
    missing_columns = sorted(required_columns - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing contract-aware input columns: {missing_columns}")

    result = df.copy()
    history_frames: list[pd.DataFrame] = []
    for day_dir in iter_trade_date_dirs(input_root):
        trade_date = day_dir.name
        day_positions = np.flatnonzero(result["trade_date"].eq(trade_date).to_numpy())
        if len(day_positions) == 0:
            raise ValueError(f"No merged rows found for trade date {trade_date}")

        day_frame = result.iloc[day_positions]
        day_times = pd.to_datetime(day_frame["DateTime"], format="%Y-%m-%d %H:%M", errors="raise")
        if not day_times.is_monotonic_increasing or day_times.duplicated().any():
            raise ValueError(f"{trade_date}: DateTime values must be unique and chronological")

        manifest_path = contract_bar_root / trade_date / "switch_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing contract switch manifest: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expiry = str(manifest.get("expiry", ""))
        if not expiry:
            raise ValueError(f"{manifest_path}: missing expiry")

        current_times = day_times.dt.strftime("%Y-%m-%d %H:%M")
        previous_times = (day_times - pd.Timedelta(minutes=1)).dt.strftime("%Y-%m-%d %H:%M")
        next_times = (day_times + pd.Timedelta(minutes=1)).dt.strftime("%Y-%m-%d %H:%M")

        for side in ("call", "put"):
            strike_column = f"{side}_Strike"
            close_column = f"{side}_Close"
            previous_column = f"{side}_same_contract_prev_close"
            next_column = f"{side}_same_contract_next_close"
            expiry_column = f"{side}_contract_expiry"

            strikes = pd.to_numeric(day_frame[strike_column], errors="raise").astype("int64")
            chosen_close = pd.to_numeric(day_frame[close_column], errors="raise").to_numpy(dtype=np.float64)
            previous_close = np.full(len(day_positions), np.nan, dtype=np.float64)
            next_close = np.full(len(day_positions), np.nan, dtype=np.float64)

            for strike in sorted(strikes.unique()):
                contract_path = contract_bar_root / trade_date / side / expiry / f"{int(strike)}.csv"
                if not contract_path.exists():
                    raise FileNotFoundError(f"Missing contract bar file: {contract_path}")

                source = pd.read_csv(contract_path, usecols=["DateTime", "Close"], dtype={"DateTime": "string"})
                source["DateTime"] = source["DateTime"].astype(str)
                source["Close"] = pd.to_numeric(source["Close"], errors="coerce")
                if source["DateTime"].duplicated().any():
                    raise ValueError(f"{contract_path}: duplicate DateTime values")
                if source["Close"].isna().any():
                    raise ValueError(f"{contract_path}: non-numeric Close values")
                source = source.sort_values("DateTime").reset_index(drop=True)
                source_close = source.set_index("DateTime")["Close"]

                selected_mask = strikes.eq(strike).to_numpy()
                selected_times = current_times.loc[selected_mask]
                source_current = source_close.reindex(selected_times).to_numpy(dtype=np.float64)
                if not np.isfinite(source_current).all():
                    raise ValueError(f"{contract_path}: missing selected current-minute bars")
                if not np.isclose(
                    source_current,
                    chosen_close[selected_mask],
                    rtol=0.0,
                    atol=1e-8,
                ).all():
                    raise ValueError(f"{contract_path}: selected Close does not match ATM input")

                previous_close[selected_mask] = source_close.reindex(
                    previous_times.loc[selected_mask]
                ).to_numpy(dtype=np.float64)
                next_close[selected_mask] = source_close.reindex(
                    next_times.loc[selected_mask]
                ).to_numpy(dtype=np.float64)

                # Preserve missing non-selected minutes as gaps rather than allowing
                # a later rolling calculation to treat them as adjacent observations.
                history = pd.DataFrame(
                    {
                        "DateTime": current_times.to_numpy(),
                        "Close": source_close.reindex(current_times).to_numpy(dtype=np.float64),
                    }
                )
                history["trade_date"] = trade_date
                history["side"] = side
                history["Strike"] = int(strike)
                history_frames.append(history[["trade_date", "DateTime", "side", "Strike", "Close"]])

            if len(day_positions) > 1:
                if not np.isfinite(previous_close[1:]).all():
                    raise ValueError(f"{trade_date} {side}: missing same-contract prior-minute bars")
                if not np.isfinite(next_close[:-1]).all():
                    raise ValueError(f"{trade_date} {side}: missing same-contract next-minute bars")
            previous_close[0] = np.nan
            next_close[-1] = np.nan
            result.loc[day_positions, previous_column] = previous_close
            result.loc[day_positions, next_column] = next_close
            result.loc[day_positions, expiry_column] = expiry

    contract_history = pd.concat(history_frames, ignore_index=True)
    if contract_history.duplicated(["trade_date", "DateTime", "side", "Strike"]).any():
        raise ValueError("Contract history contains duplicate trade_date/DateTime/side/Strike rows")
    contract_history = contract_history.sort_values(
        ["trade_date", "side", "Strike", "DateTime"]
    ).reset_index(drop=True)
    return result, contract_history


# ---------------------------------------------------------------------------
# Local state features
# ---------------------------------------------------------------------------


def compute_local_state_features(df: pd.DataFrame) -> pd.DataFrame:
    for s in INSTRUMENTS:
        close = df[f"{s}_Close"]
        ema9 = df[f"{s}_EMA_9"]
        ema20 = df[f"{s}_EMA_20"]
        bb9_mid = df[f"{s}_BB_9_MID"]
        bb9_upper = df[f"{s}_BB_9_UPPER"]
        bb9_lower = df[f"{s}_BB_9_LOWER"]
        bb20_mid = df[f"{s}_BB_20_MID"]
        bb20_upper = df[f"{s}_BB_20_UPPER"]
        bb20_lower = df[f"{s}_BB_20_LOWER"]
        rsi9 = df[f"{s}_RSI_9"]
        cci9 = df[f"{s}_CCI_9"]

        bw9 = bb9_upper - bb9_lower
        bw20 = bb20_upper - bb20_lower

        # EMA / price position
        df[f"{s}_close_ema9_lor_price"] = _signed_lor(close - ema9, close)
        df[f"{s}_close_ema20_lor_price"] = _signed_lor(close - ema20, close)
        df[f"{s}_ema9_ema20_lor_price"] = _signed_lor(ema9 - ema20, close)

        df[f"{s}_close_ema9_bw20"] = (close - ema9) / bw20.abs().clip(lower=EPS)
        df[f"{s}_close_ema20_bw20"] = (close - ema20) / bw20.abs().clip(lower=EPS)
        df[f"{s}_ema9_ema20_bw20"] = (ema9 - ema20) / bw20.abs().clip(lower=EPS)

        # Bollinger position
        df[f"{s}_bb9_pos"] = (close - bb9_lower) / bw9.abs().clip(lower=EPS)
        df[f"{s}_bb20_pos"] = (close - bb20_lower) / bw20.abs().clip(lower=EPS)

        df[f"{s}_bb9_lower_mid_pos"] = _clip01(
            (close - bb9_lower) / (bb9_mid - bb9_lower).abs().clip(lower=EPS)
        )
        df[f"{s}_bb9_mid_upper_pos"] = _clip01(
            (close - bb9_mid) / (bb9_upper - bb9_mid).abs().clip(lower=EPS)
        )
        df[f"{s}_bb20_lower_mid_pos"] = _clip01(
            (close - bb20_lower) / (bb20_mid - bb20_lower).abs().clip(lower=EPS)
        )
        df[f"{s}_bb20_mid_upper_pos"] = _clip01(
            (close - bb20_mid) / (bb20_upper - bb20_mid).abs().clip(lower=EPS)
        )

        df[f"{s}_bb9_width_pct"] = bw9 / bb9_mid.abs().clip(lower=EPS)
        df[f"{s}_bb20_width_pct"] = bw20 / bb20_mid.abs().clip(lower=EPS)

        # RSI
        df[f"{s}_rsi9_pos"] = (rsi9 - 50.0) / 50.0
        df[f"{s}_rsi9_lor"] = _signed_lor(rsi9 - 50.0, pd.Series(50.0, index=df.index))
        df[f"{s}_rsi9_overbought_pressure"] = ((rsi9 - 70.0) / 30.0).clip(lower=0.0)
        df[f"{s}_rsi9_oversold_pressure"] = ((30.0 - rsi9) / 30.0).clip(lower=0.0)

        # CCI
        df[f"{s}_cci9_scaled_clip"] = (cci9 / 200.0).clip(-3.0, 3.0)
        df[f"{s}_cci9_lor"] = _signed_lor(cci9, pd.Series(100.0, index=df.index))
        df[f"{s}_cci9_extreme_pressure"] = (
            np.sign(cci9) * (cci9.abs() - 100.0).clip(lower=0.0) / 100.0
        )

    return df


# ---------------------------------------------------------------------------
# Cross-relation features
# ---------------------------------------------------------------------------


def compute_cross_relation_features(df: pd.DataFrame) -> pd.DataFrame:
    for a, b, prefix in CROSS_PAIRS:
        for name in CROSS_RELATION_NAMES:
            df[f"{prefix}_{name}"] = df[f"{a}_{name}"] - df[f"{b}_{name}"]
    return df


# ---------------------------------------------------------------------------
# Market texture helpers
# ---------------------------------------------------------------------------


def _highvol_share_raw(window: np.ndarray) -> float:
    q75 = np.percentile(window, 75)
    return float((window > q75).sum()) / len(window)


def _top3_share_raw(window: np.ndarray) -> float:
    if len(window) <= 3:
        top3_sum = window.sum()
    else:
        top3_sum = np.partition(window, -3)[-3:].sum()
    total = window.sum()
    return float(top3_sum) / max(total, EPS)


def _roughness_raw(window: np.ndarray) -> float:
    if len(window) < 5:
        return 0.0
    diffs = np.abs(np.diff(window))
    denom = abs(window[-1] - window[0])
    if denom < EPS:
        return 0.0
    return float(diffs.sum()) / denom


def _run_length_from_mask(mask: np.ndarray) -> np.ndarray:
    result = np.zeros(len(mask), dtype=float)
    current = 0
    for i in range(len(mask)):
        if mask[i]:
            current += 1
        else:
            current = 0
        result[i] = min(current, 20)
    return result


def _grouped_rolling_corr(
    df: pd.DataFrame, x_col: str, y_col: str, window: int = 20, min_periods: int = 8
) -> pd.Series:
    result = pd.Series(0.0, index=df.index)
    for trade_date, group in df.groupby("trade_date"):
        corr = group[x_col].rolling(window=window, min_periods=min_periods).corr(group[y_col])
        result.loc[group.index] = corr.fillna(0.0)
    return result


def _grouped_sign_share(
    df: pd.DataFrame, x_col: str, y_col: str, window: int = 20
) -> pd.Series:
    result = pd.Series(0.0, index=df.index)
    for _trade_date, group in df.groupby("trade_date"):
        same_sign = (np.sign(group[x_col]) == np.sign(group[y_col])).astype(float)
        share = same_sign.rolling(window=window, min_periods=1).mean()
        result.loc[group.index] = share.fillna(0.0)
    return result


def _grouped_opposite_sign_share(
    df: pd.DataFrame, x_col: str, y_col: str, window: int = 20
) -> pd.Series:
    result = pd.Series(0.0, index=df.index)
    for _trade_date, group in df.groupby("trade_date"):
        opposite_sign = (np.sign(group[x_col]) == -np.sign(group[y_col])).astype(float)
        share = opposite_sign.rolling(window=window, min_periods=1).mean()
        result.loc[group.index] = share.fillna(0.0)
    return result


# ---------------------------------------------------------------------------
# Market texture features
# ---------------------------------------------------------------------------


def compute_market_texture_features(df: pd.DataFrame) -> pd.DataFrame:
    for s in INSTRUMENTS:
        # Returns – reset per day
        previous_contract_column = f"{s}_same_contract_prev_close"
        if s in {"call", "put"} and previous_contract_column in df.columns:
            prev_close = df[previous_contract_column]
        else:
            prev_close = df.groupby("trade_date")[f"{s}_Close"].shift(1)
        logret = np.log(df[f"{s}_Close"] / prev_close.replace(0, np.nan))
        df[f"{s}_logret_1"] = logret.fillna(0.0)
        df[f"{s}_absret_1"] = df[f"{s}_logret_1"].abs()
        df[f"{s}_sqret_1"] = df[f"{s}_logret_1"] ** 2

        grouped = df.groupby("trade_date")

        # Realised volatility
        df[f"{s}_rv_5"] = grouped[f"{s}_sqret_1"].transform(
            lambda x: x.rolling(window=5, min_periods=1).sum()
        )
        df[f"{s}_rv_10"] = grouped[f"{s}_sqret_1"].transform(
            lambda x: x.rolling(window=10, min_periods=1).sum()
        )
        df[f"{s}_rv_20"] = grouped[f"{s}_sqret_1"].transform(
            lambda x: x.rolling(window=20, min_periods=1).sum()
        )

        df[f"{s}_log_rv_5"] = np.log1p(df[f"{s}_rv_5"])
        df[f"{s}_log_rv_10"] = np.log1p(df[f"{s}_rv_10"])
        df[f"{s}_log_rv_20"] = np.log1p(df[f"{s}_rv_20"])

        df[f"{s}_rv_5_to_20"] = df[f"{s}_rv_5"] / df[f"{s}_rv_20"].clip(lower=EPS)
        df[f"{s}_rv_10_to_20"] = df[f"{s}_rv_10"] / df[f"{s}_rv_20"].clip(lower=EPS)

        # Burstiness
        df[f"{s}_absret_mean_5"] = grouped[f"{s}_absret_1"].transform(
            lambda x: x.rolling(window=5, min_periods=1).mean()
        )
        df[f"{s}_absret_mean_20"] = grouped[f"{s}_absret_1"].transform(
            lambda x: x.rolling(window=20, min_periods=1).mean()
        )

        df[f"{s}_vol_shock_20"] = df[f"{s}_absret_1"] / df[f"{s}_absret_mean_20"].clip(lower=EPS)
        df[f"{s}_vol_accel_5_20"] = (
            df[f"{s}_absret_mean_5"] / df[f"{s}_absret_mean_20"].clip(lower=EPS)
        )

        # High-vol share / top3 share / roughness (vectorized rolling apply)
        g = df.groupby("trade_date")[f"{s}_absret_1"]
        df[f"{s}_highvol_share_20"] = g.transform(
            lambda x: x.rolling(window=20, min_periods=1).apply(_highvol_share_raw, raw=True)
        )
        df[f"{s}_top3_absret_share_20"] = g.transform(
            lambda x: x.rolling(window=20, min_periods=1).apply(_top3_share_raw, raw=True)
        )
        df[f"{s}_absret_roughness_20"] = g.transform(
            lambda x: x.rolling(window=20, min_periods=1).apply(_roughness_raw, raw=True)
        )

        # Run length (per-group vectorized mask loop)
        run_lengths: list[pd.Series] = []
        for _trade_date, group in df.groupby("trade_date"):
            absret = group[f"{s}_absret_1"]
            q75 = absret.rolling(window=20, min_periods=1).quantile(0.75)
            mask = (absret > q75).values
            run_len = pd.Series(_run_length_from_mask(mask), index=group.index)
            run_lengths.append(run_len)
        df[f"{s}_highvol_run_length_20"] = pd.concat(run_lengths)

    # Cross-instrument volatility asymmetry
    for a, b, prefix in TEXTURE_PAIRS:
        df[f"{prefix}_log_rv20"] = df[f"{a}_log_rv_20"] - df[f"{b}_log_rv_20"]
        df[f"{prefix}_vol_accel_5_20"] = (
            df[f"{a}_vol_accel_5_20"] - df[f"{b}_vol_accel_5_20"]
        )
        df[f"{prefix}_vol_shock_20"] = df[f"{a}_vol_shock_20"] - df[f"{b}_vol_shock_20"]
        df[f"{prefix}_absret_roughness_20"] = (
            df[f"{a}_absret_roughness_20"] - df[f"{b}_absret_roughness_20"]
        )

    # Option-vs-index imbalance
    df["option_log_rv20_imbalance"] = df["call_log_rv_20"] - df["put_log_rv_20"]
    df["option_avg_log_rv20_minus_idx"] = (
        (df["call_log_rv_20"] + df["put_log_rv_20"]) / 2.0
    ) - df["idx_log_rv_20"]
    df["option_vol_accel_imbalance"] = (
        df["call_vol_accel_5_20"] - df["put_vol_accel_5_20"]
    )
    df["option_roughness_imbalance"] = (
        df["call_absret_roughness_20"] - df["put_absret_roughness_20"]
    )

    # Co-movement
    df["idx_call_corr_20"] = _grouped_rolling_corr(
        df, "idx_logret_1", "call_logret_1"
    )
    df["idx_put_corr_20"] = _grouped_rolling_corr(
        df, "idx_logret_1", "put_logret_1"
    )
    df["call_put_corr_20"] = _grouped_rolling_corr(
        df, "call_logret_1", "put_logret_1"
    )

    df["idx_call_same_sign_share_20"] = _grouped_sign_share(
        df, "idx_logret_1", "call_logret_1"
    )
    df["idx_put_opposite_sign_share_20"] = _grouped_opposite_sign_share(
        df, "idx_logret_1", "put_logret_1"
    )
    df["call_put_opposite_sign_share_20"] = _grouped_opposite_sign_share(
        df, "call_logret_1", "put_logret_1"
    )

    # Relational instability
    for rel_col in RELATION_COLS_FOR_INSTABILITY:
        if rel_col not in df.columns:
            continue
        abs_delta = df.groupby("trade_date")[rel_col].diff().abs().fillna(0.0)
        abs_delta_mean_5 = abs_delta.groupby(df["trade_date"]).transform(
            lambda x: x.rolling(window=5, min_periods=1).mean()
        )
        abs_delta_mean_20 = abs_delta.groupby(df["trade_date"]).transform(
            lambda x: x.rolling(window=20, min_periods=1).mean()
        )
        shock = abs_delta / abs_delta_mean_20.clip(lower=EPS)

        df[f"{rel_col}_abs_delta"] = abs_delta
        df[f"{rel_col}_abs_delta_mean_5"] = abs_delta_mean_5
        df[f"{rel_col}_abs_delta_mean_20"] = abs_delta_mean_20
        df[f"{rel_col}_instability_shock_20"] = shock

    return df


# ---------------------------------------------------------------------------
# Calendar / expiry
# ---------------------------------------------------------------------------


def compute_calendar_expiry_features(df: pd.DataFrame) -> pd.DataFrame:
    df["dte_numeric"] = df["call_DTE"].astype(int)
    df["dte_inverse"] = 1.0 / (df["dte_numeric"] + 1.0)
    df["is_expiry_day"] = (df["dte_numeric"] == 0).astype(int)
    df["is_near_expiry"] = (df["dte_numeric"] <= 1).astype(int)
    df["weekday_numeric"] = df["call_weekday"].astype(int)

    for wd in range(1, 6):
        df[f"weekday_{wd}"] = (df["weekday_numeric"] == wd).astype(int)

    return df


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------


def assign_splits(df: pd.DataFrame) -> pd.DataFrame:
    df["split"] = df["trade_date"].apply(
        lambda td: _split_for_date(datetime.strptime(td, "%Y-%m-%d").date())
    )
    return df


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------


def compute_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    for s in ("call", "put"):
        next_contract_column = f"{s}_same_contract_next_close"
        if next_contract_column in df.columns:
            next_close = df[next_contract_column]
        else:
            next_close = df.groupby("trade_date")[f"{s}_Close"].shift(-1)
        df[f"{s}_next_ret"] = next_close / df[f"{s}_Close"] - 1.0

    train_mask = df["split"] == "train"
    tau_call = float(
        np.percentile(df.loc[train_mask, "call_next_ret"].abs().dropna(), 33.0)
    )
    tau_put = float(
        np.percentile(df.loc[train_mask, "put_next_ret"].abs().dropna(), 33.0)
    )

    df["call_label"] = _apply_trinary_labels(df["call_next_ret"], tau_call)
    df["put_label"] = _apply_trinary_labels(df["put_next_ret"], tau_put)

    thresholds = {
        "tau_call": tau_call,
        "tau_put": tau_put,
        "percentile": 33.0,
        "train_rows": int(train_mask.sum()),
    }
    return df, thresholds


def _apply_trinary_labels(next_ret: pd.Series, tau: float) -> pd.Series:
    labels = pd.Series(np.nan, index=next_ret.index, dtype="float64")
    labels.loc[next_ret > tau] = 1.0
    labels.loc[next_ret < -tau] = -1.0
    labels.loc[next_ret.abs() <= tau] = 0.0
    return labels


# ---------------------------------------------------------------------------
# Z-scores
# ---------------------------------------------------------------------------


def _get_all_engineered_numeric_cols() -> list[str]:
    local = [f"{s}_{n}" for s in INSTRUMENTS for n in LOCAL_STATE_FEATURE_NAMES]
    cross = [f"{p}_{n}" for a, b, p in CROSS_PAIRS for n in CROSS_RELATION_NAMES]

    texture: list[str] = []
    for s in INSTRUMENTS:
        texture.extend([
            f"{s}_logret_1", f"{s}_absret_1", f"{s}_sqret_1",
            f"{s}_rv_5", f"{s}_rv_10", f"{s}_rv_20",
            f"{s}_log_rv_5", f"{s}_log_rv_10", f"{s}_log_rv_20",
            f"{s}_rv_5_to_20", f"{s}_rv_10_to_20",
            f"{s}_absret_mean_5", f"{s}_absret_mean_20",
            f"{s}_vol_shock_20", f"{s}_vol_accel_5_20",
            f"{s}_highvol_share_20", f"{s}_top3_absret_share_20",
            f"{s}_highvol_run_length_20", f"{s}_absret_roughness_20",
        ])
    for a, b, p in TEXTURE_PAIRS:
        texture.extend([
            f"{p}_log_rv20", f"{p}_vol_accel_5_20",
            f"{p}_vol_shock_20", f"{p}_absret_roughness_20",
        ])
    texture.extend([
        "option_log_rv20_imbalance", "option_avg_log_rv20_minus_idx",
        "option_vol_accel_imbalance", "option_roughness_imbalance",
        "idx_call_corr_20", "idx_put_corr_20", "call_put_corr_20",
        "idx_call_same_sign_share_20", "idx_put_opposite_sign_share_20",
        "call_put_opposite_sign_share_20",
    ])
    for rel in RELATION_COLS_FOR_INSTABILITY:
        texture.extend([
            f"{rel}_abs_delta", f"{rel}_abs_delta_mean_5",
            f"{rel}_abs_delta_mean_20", f"{rel}_instability_shock_20",
        ])

    calendar = ["dte_numeric", "dte_inverse", "weekday_numeric"]
    return local + cross + texture + calendar


def compute_zscore_features(df: pd.DataFrame) -> pd.DataFrame:
    for col in _get_all_engineered_numeric_cols():
        if col in df.columns:
            df[f"z_{col}"] = compute_causal_zscore(df[col])
    return df


def _get_zscore_feature_names() -> list[str]:
    return [f"z_{c}" for c in _get_all_engineered_numeric_cols()]


# ---------------------------------------------------------------------------
# Manifest / metadata
# ---------------------------------------------------------------------------


def _get_local_state_feature_names() -> list[str]:
    return [f"{s}_{n}" for s in INSTRUMENTS for n in LOCAL_STATE_FEATURE_NAMES]


def _get_cross_relation_feature_names() -> list[str]:
    return [f"{p}_{n}" for a, b, p in CROSS_PAIRS for n in CROSS_RELATION_NAMES]


def _get_market_texture_feature_names() -> list[str]:
    texture: list[str] = []
    for s in INSTRUMENTS:
        texture.extend([
            f"{s}_logret_1", f"{s}_absret_1", f"{s}_sqret_1",
            f"{s}_rv_5", f"{s}_rv_10", f"{s}_rv_20",
            f"{s}_log_rv_5", f"{s}_log_rv_10", f"{s}_log_rv_20",
            f"{s}_rv_5_to_20", f"{s}_rv_10_to_20",
            f"{s}_absret_mean_5", f"{s}_absret_mean_20",
            f"{s}_vol_shock_20", f"{s}_vol_accel_5_20",
            f"{s}_highvol_share_20", f"{s}_top3_absret_share_20",
            f"{s}_highvol_run_length_20", f"{s}_absret_roughness_20",
        ])
    for a, b, p in TEXTURE_PAIRS:
        texture.extend([
            f"{p}_log_rv20", f"{p}_vol_accel_5_20",
            f"{p}_vol_shock_20", f"{p}_absret_roughness_20",
        ])
    texture.extend([
        "option_log_rv20_imbalance", "option_avg_log_rv20_minus_idx",
        "option_vol_accel_imbalance", "option_roughness_imbalance",
        "idx_call_corr_20", "idx_put_corr_20", "call_put_corr_20",
        "idx_call_same_sign_share_20", "idx_put_opposite_sign_share_20",
        "call_put_opposite_sign_share_20",
    ])
    for rel in RELATION_COLS_FOR_INSTABILITY:
        texture.extend([
            f"{rel}_abs_delta", f"{rel}_abs_delta_mean_5",
            f"{rel}_abs_delta_mean_20", f"{rel}_instability_shock_20",
        ])
    return texture


def _get_calendar_expiry_feature_names() -> list[str]:
    return [
        "dte_numeric", "dte_inverse", "is_expiry_day", "is_near_expiry",
        "weekday_numeric", "weekday_1", "weekday_2", "weekday_3", "weekday_4", "weekday_5",
    ]


def _get_label_columns() -> list[str]:
    return ["call_next_ret", "put_next_ret", "call_label", "put_label"]


def _get_audit_columns(df: pd.DataFrame) -> list[str]:
    # Anything not in the other groups
    model_cols = set(_get_default_model_feature_columns())
    label_cols = set(_get_label_columns())
    identity = {"DateTime", "trade_date", "minute_index", "split"}
    all_special = model_cols | label_cols | identity
    audit = [c for c in df.columns if c not in all_special]
    return audit


def _get_default_model_feature_columns() -> list[str]:
    excluded_default_zscores = {"z_weekday_numeric"}
    zscore = [col for col in _get_zscore_feature_names() if col not in excluded_default_zscores]
    binary = ["is_expiry_day", "is_near_expiry", "weekday_1", "weekday_2", "weekday_3", "weekday_4", "weekday_5"]
    return zscore + binary


def build_feature_manifest(df: pd.DataFrame) -> dict:
    local = _get_local_state_feature_names()
    cross = _get_cross_relation_feature_names()
    texture = _get_market_texture_feature_names()
    calendar = _get_calendar_expiry_feature_names()
    zscore = _get_zscore_feature_names()
    labels = _get_label_columns()
    default = _get_default_model_feature_columns()
    audit = _get_audit_columns(df)

    return {
        "feature_groups": {
            "local_state_features": sorted(local),
            "cross_relation_features": sorted(cross),
            "market_texture_features": sorted(texture),
            "calendar_expiry_features": sorted(calendar),
            "zscore_features": sorted(zscore),
            "labels": sorted(labels),
            "audit_columns": sorted(audit),
        },
        "default_model_feature_columns": sorted(default),
        "label_columns": sorted(labels),
        "split_ranges": {
            "train": {"start": "2024-03-26", "end": "2025-08-13"},
            "validation": {"start": "2025-08-14", "end": "2025-12-02"},
            "test": {"start": "2025-12-03", "end": "2026-03-20"},
        },
    }


# ---------------------------------------------------------------------------
# Write artifacts
# ---------------------------------------------------------------------------


def write_per_day_features(df: pd.DataFrame, output_root: Path) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    for trade_date, group in df.groupby("trade_date"):
        day_dir = output_root / trade_date
        day_dir.mkdir(parents=True, exist_ok=True)
        group.to_csv(day_dir / FEATURES_FILENAME, index=False, float_format="%.10f")


def write_manifest(output_root: Path, manifest: dict) -> None:
    path = output_root / FEATURE_MANIFEST_FILENAME
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def write_label_thresholds(output_root: Path, thresholds: dict) -> None:
    path = output_root / LABEL_THRESHOLDS_FILENAME
    path.write_text(json.dumps(thresholds, indent=2), encoding="utf-8")


def write_build_summary(output_root: Path, df: pd.DataFrame) -> None:
    path = output_root / BUILD_SUMMARY_FILENAME
    rows: list[dict] = []
    for trade_date, group in df.groupby("trade_date"):
        rows.append({
            "Date": trade_date,
            "Rows": len(group),
            "Split": group["split"].iloc[0],
            "TrainRows": int((group["split"] == "train").sum()),
            "ValidationRows": int((group["split"] == "validation").sum()),
            "TestRows": int((group["split"] == "test").sum()),
        })
    summary = pd.DataFrame.from_records(rows)
    summary.to_csv(path, index=False)


def write_verification_report(output_root: Path, report: dict) -> None:
    path = output_root / VERIFICATION_REPORT_FILENAME
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Build orchestration
# ---------------------------------------------------------------------------


def build_feature_dataset(
    input_root: Path,
    output_root: Path,
    *,
    contract_bar_root: Path | None = None,
) -> dict:
    print("[build] loading merged chronological frame...")
    df = load_merged_chronological_frame(input_root)
    if contract_bar_root is not None:
        print("[build] attaching same-contract option bars...")
        df, _contract_history = attach_contract_aware_option_data(
            df,
            input_root=input_root,
            contract_bar_root=contract_bar_root,
        )

    print("[build] computing local state features...")
    df = compute_local_state_features(df)

    print("[build] computing cross relation features...")
    df = compute_cross_relation_features(df)

    print("[build] computing market texture features...")
    df = compute_market_texture_features(df)

    print("[build] computing calendar and expiry features...")
    df = compute_calendar_expiry_features(df)

    print("[build] assigning splits...")
    df = assign_splits(df)

    print("[build] computing labels...")
    df, thresholds = compute_labels(df)

    print("[build] computing z-score features...")
    df = compute_zscore_features(df)

    print("[build] writing per-day feature files...")
    write_per_day_features(df, output_root)

    print("[build] building manifest...")
    manifest = build_feature_manifest(df)
    write_manifest(output_root, manifest)
    write_label_thresholds(output_root, thresholds)
    write_build_summary(output_root, df)

    print("[build] verifying written feature dataset...")
    verification_report = verify_feature_dataset(output_root)
    if verification_report["issues"]:
        raise RuntimeError(f"Feature dataset verification failed: {verification_report['summary']}")

    summary = {
        "days": int(df["trade_date"].nunique()),
        "total_rows": len(df),
        "train_rows": int((df["split"] == "train").sum()),
        "validation_rows": int((df["split"] == "validation").sum()),
        "test_rows": int((df["split"] == "test").sum()),
        "total_columns": len(df.columns),
        "local_state_features": len(manifest["feature_groups"]["local_state_features"]),
        "cross_relation_features": len(manifest["feature_groups"]["cross_relation_features"]),
        "market_texture_features": len(manifest["feature_groups"]["market_texture_features"]),
        "calendar_expiry_features": len(manifest["feature_groups"]["calendar_expiry_features"]),
        "zscore_features": len(manifest["feature_groups"]["zscore_features"]),
        "default_model_feature_columns": len(manifest["default_model_feature_columns"]),
        "tau_call": thresholds["tau_call"],
        "tau_put": thresholds["tau_put"],
        "contract_aware": contract_bar_root is not None,
        "verification_issues": verification_report["summary"]["issues_count"],
    }

    print(f"[build] done: {summary['days']} days, {summary['total_rows']} rows, "
          f"{summary['total_columns']} columns")
    return {
        "summary": summary,
        "manifest": manifest,
        "thresholds": thresholds,
        "verification_report": verification_report,
    }


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def verify_feature_dataset(output_root: Path) -> dict:
    issues: list[str] = []
    day_dirs = sorted([
        p for p in output_root.iterdir()
        if p.is_dir() and p.name[0].isdigit()
    ])

    if len(day_dirs) != 488:
        issues.append(f"Expected 488 day folders, found {len(day_dirs)}")

    manifest_path = output_root / FEATURE_MANIFEST_FILENAME
    manifest: dict | None = None
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        issues.append("Missing feature manifest")

    thresholds_path = output_root / LABEL_THRESHOLDS_FILENAME
    thresholds: dict | None = None
    if thresholds_path.exists():
        thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))
    else:
        issues.append("Missing label thresholds")

    total_rows = 0
    frames: list[pd.DataFrame] = []
    required_identity_columns = {"DateTime", "trade_date", "minute_index", "split"}
    allowed_missing_by_column = {"call_next_ret", "put_next_ret", "call_label", "put_label"}

    for day_dir in day_dirs:
        path = day_dir / FEATURES_FILENAME
        if not path.exists():
            issues.append(f"{day_dir.name}: missing {FEATURES_FILENAME}")
            continue

        df = pd.read_csv(path, dtype={"DateTime": "string"})
        rows = len(df)
        total_rows += rows
        if "trade_date" not in df.columns:
            issues.append(f"{day_dir.name}: missing required identity column trade_date")
            df["trade_date"] = day_dir.name
        frames.append(df)

        missing_identity = sorted(required_identity_columns - set(df.columns))
        if missing_identity:
            issues.append(f"{day_dir.name}: missing required identity columns {missing_identity}")

        if rows != EXPECTED_MINUTES_PER_DAY:
            issues.append(f"{day_dir.name}: expected {EXPECTED_MINUTES_PER_DAY} rows, found {rows}")
            continue

        if not df["trade_date"].astype(str).eq(day_dir.name).all():
            issues.append(f"{day_dir.name}: trade_date values do not match folder name")
        if df["minute_index"].tolist() != list(range(EXPECTED_MINUTES_PER_DAY)):
            issues.append(f"{day_dir.name}: minute_index is not 0..300")

        # Only final row may have missing next_ret / label
        for col in ("call_next_ret", "put_next_ret", "call_label", "put_label"):
            if col not in df.columns:
                issues.append(f"{day_dir.name}: missing {col}")
                continue
            na_mask = df[col].isna()
            na_count = int(na_mask.sum())
            if na_count != 1:
                issues.append(f"{day_dir.name}: {col} has {na_count} NaN values (expected 1)")
            if not na_mask.iloc[-1]:
                issues.append(f"{day_dir.name}: {col} NaN is not on final row")

        split_values = set(df["split"].astype(str).unique()) if "split" in df.columns else set()
        if len(split_values) != 1:
            issues.append(f"{day_dir.name}: expected exactly one split value, found {sorted(split_values)}")
        else:
            actual_split = next(iter(split_values))
            expected_split = _split_for_date(date.fromisoformat(day_dir.name))
            if actual_split != expected_split:
                issues.append(f"{day_dir.name}: split={actual_split}, expected {expected_split}")

        # First row return-derived texture should be zero
        for s in INSTRUMENTS:
            if df.loc[0, f"{s}_logret_1"] != 0.0:
                issues.append(f"{day_dir.name}: {s}_logret_1 first row != 0")
            if df.loc[0, f"{s}_absret_1"] != 0.0:
                issues.append(f"{day_dir.name}: {s}_absret_1 first row != 0")
            if df.loc[0, f"{s}_sqret_1"] != 0.0:
                issues.append(f"{day_dir.name}: {s}_sqret_1 first row != 0")

        # Default model columns finite
        if manifest:
            for col in manifest["default_model_feature_columns"]:
                if col in df.columns:
                    values = pd.to_numeric(df[col], errors="coerce")
                    if not np.isfinite(values).all():
                        issues.append(f"{day_dir.name}: {col} has non-finite values")
                else:
                    issues.append(f"{day_dir.name}: missing default model column {col}")

            for group_name, columns in manifest["feature_groups"].items():
                if group_name in {"labels", "audit_columns"}:
                    continue
                missing_group_cols = [col for col in columns if col not in df.columns]
                if missing_group_cols:
                    issues.append(
                        f"{day_dir.name}: missing columns from {group_name}: {missing_group_cols[:5]}"
                    )
                for col in columns:
                    if col not in df.columns:
                        continue
                    values = pd.to_numeric(df[col], errors="coerce")
                    if not np.isfinite(values).all():
                        issues.append(f"{day_dir.name}: {col} has non-finite values")

        # Weekday one-hot sums to 1
        weekday_sum = df[[f"weekday_{wd}" for wd in range(1, 6)]].sum(axis=1)
        if not (weekday_sum == 1).all():
            issues.append(f"{day_dir.name}: weekday one-hot rows do not sum to 1")

        if "call_DTE" in df.columns and "put_DTE" in df.columns:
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

        # Sign-agreement shares in [0,1]
        for col in ("idx_call_same_sign_share_20", "idx_put_opposite_sign_share_20", "call_put_opposite_sign_share_20"):
            if (df[col] < 0).any() or (df[col] > 1).any():
                issues.append(f"{day_dir.name}: {col} outside [0,1]")

        for a, b, p in CROSS_PAIRS:
            for name in CROSS_RELATION_NAMES:
                cross_col = f"{p}_{name}"
                a_col = f"{a}_{name}"
                b_col = f"{b}_{name}"
                if a_col in df.columns and b_col in df.columns and cross_col in df.columns:
                    expected = df[a_col] - df[b_col]
                    if not np.allclose(df[cross_col], expected, equal_nan=True):
                        issues.append(f"cross_exactness_fail: {cross_col} on {day_dir.name}")

    # Tau verification
    if thresholds and frames:
        if thresholds.get("train_rows", 0) <= 0:
            issues.append("thresholds: train_rows missing or non-positive")
        combined = pd.concat(frames, ignore_index=True)
        train_mask = combined["split"] == "train"
        expected_train_rows = int(train_mask.sum())
        if thresholds.get("train_rows") != expected_train_rows:
            issues.append(
                f"thresholds: train_rows={thresholds.get('train_rows')}, expected {expected_train_rows}"
            )
        expected_tau_call = float(np.percentile(combined.loc[train_mask, "call_next_ret"].abs().dropna(), 33.0))
        expected_tau_put = float(np.percentile(combined.loc[train_mask, "put_next_ret"].abs().dropna(), 33.0))
        if not math.isclose(float(thresholds.get("tau_call", np.nan)), expected_tau_call, rel_tol=0.0, abs_tol=1e-9):
            issues.append(
                f"thresholds: tau_call={thresholds.get('tau_call')}, expected {expected_tau_call}"
            )
        if not math.isclose(float(thresholds.get("tau_put", np.nan)), expected_tau_put, rel_tol=0.0, abs_tol=1e-9):
            issues.append(
                f"thresholds: tau_put={thresholds.get('tau_put')}, expected {expected_tau_put}"
            )
        if float(thresholds.get("percentile", np.nan)) != 33.0:
            issues.append(f"thresholds: percentile={thresholds.get('percentile')}, expected 33.0")

    # Manifest consistency
    if manifest:
        default_cols = set(manifest["default_model_feature_columns"])
        all_groups = set()
        for group_name, cols in manifest["feature_groups"].items():
            if group_name == "audit_columns":
                continue
            for c in cols:
                if c in all_groups:
                    issues.append(f"manifest: {c} appears in multiple groups")
                all_groups.add(c)
        for c in default_cols:
            if c not in all_groups:
                issues.append(f"manifest: default column {c} not in any feature group")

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

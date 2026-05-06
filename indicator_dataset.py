from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from nifty_atm_pipeline import (
    CANONICAL_DATASET_ROOT,
    CANONICAL_INDICATOR_DATASET_ROOT,
    CANONICAL_NIFTY_EXPIRY_FILE,
    EXPECTED_MINUTES_PER_DAY,
    WINDOW_END,
    WINDOW_START,
    calculate_atm_strike,
    iter_trade_date_dirs,
    load_expiry_calendar,
)

INDEX_FILE = "NIFTY.csv"
CALL_FILE = "ATM_CALL.csv"
PUT_FILE = "ATM_PUT.csv"
REQUIRED_FILES = (INDEX_FILE, CALL_FILE, PUT_FILE)
RAW_INDEX_COLUMNS = ["DateTime", "Open", "High", "Low", "Close"]
RAW_OPTION_COLUMNS = ["DateTime", "Open", "High", "Low", "Close", "Strike", "DTE", "weekday"]
INDICATOR_COLUMNS = [
    "EMA_9",
    "EMA_20",
    "BB_9_MID",
    "BB_9_UPPER",
    "BB_9_LOWER",
    "BB_20_MID",
    "BB_20_UPPER",
    "BB_20_LOWER",
    "RSI_9",
    "CCI_9",
]
TP_COLUMN = "TP_HLC3"
TRIMMED_EXPECTED_ROWS = EXPECTED_MINUTES_PER_DAY - 19
BOLLINGER_STD_MULTIPLIER = 2.0


@dataclass(slots=True)
class DayIndicatorSummary:
    trade_date: str
    input_rows: int
    retained_rows: int
    dropped_rows: int
    first_retained: str
    last_retained: str


def _rolling_mean_abs_deviation(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=window).apply(
        lambda values: float((pd.Series(values) - float(pd.Series(values).mean())).abs().mean()),
        raw=False,
    )


def typical_price(frame: pd.DataFrame) -> pd.Series:
    return (frame["High"] + frame["Low"] + frame["Close"]) / 3.0


def compute_wilder_rsi(close: pd.Series, period: int) -> pd.Series:
    values = [float(value) for value in close.tolist()]
    length = len(values)
    rsi_values = [float("nan")] * length
    if length <= period:
        return pd.Series(rsi_values, index=close.index, dtype="float64")

    deltas = [float("nan")] * length
    gains = [float("nan")] * length
    losses = [float("nan")] * length
    for idx in range(1, length):
        delta = values[idx] - values[idx - 1]
        deltas[idx] = delta
        gains[idx] = delta if delta > 0 else 0.0
        losses[idx] = -delta if delta < 0 else 0.0

    avg_gain = sum(gains[1 : period + 1]) / period
    avg_loss = sum(losses[1 : period + 1]) / period
    rsi_values[period] = _rsi_from_averages(avg_gain, avg_loss)

    for idx in range(period + 1, length):
        avg_gain = ((avg_gain * (period - 1)) + gains[idx]) / period
        avg_loss = ((avg_loss * (period - 1)) + losses[idx]) / period
        rsi_values[idx] = _rsi_from_averages(avg_gain, avg_loss)

    return pd.Series(rsi_values, index=close.index, dtype="float64")


def _rsi_from_averages(avg_gain: float, avg_loss: float) -> float:
    if math.isclose(avg_loss, 0.0, abs_tol=1e-12):
        if math.isclose(avg_gain, 0.0, abs_tol=1e-12):
            return 50.0
        return 100.0
    if math.isclose(avg_gain, 0.0, abs_tol=1e-12):
        return 0.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def compute_indicator_frame(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    tp_source = typical_price(result)
    result[TP_COLUMN] = tp_source

    result["EMA_9"] = tp_source.ewm(span=9, adjust=False, min_periods=9).mean()
    result["EMA_20"] = tp_source.ewm(span=20, adjust=False, min_periods=20).mean()

    for window in (9, 20):
        mid = tp_source.rolling(window=window, min_periods=window).mean()
        std = tp_source.rolling(window=window, min_periods=window).std(ddof=0)
        result[f"BB_{window}_MID"] = mid
        result[f"BB_{window}_UPPER"] = mid + (BOLLINGER_STD_MULTIPLIER * std)
        result[f"BB_{window}_LOWER"] = mid - (BOLLINGER_STD_MULTIPLIER * std)

    result["RSI_9"] = compute_wilder_rsi(result["Close"], period=9)

    tp_for_cci = typical_price(result)
    cci_mid = tp_for_cci.rolling(window=9, min_periods=9).mean()
    cci_mad = _rolling_mean_abs_deviation(tp_for_cci, window=9)
    zero_mad_mask = cci_mad.notna() & cci_mad.eq(0)
    cci_denominator = (0.015 * cci_mad).mask(zero_mad_mask)
    cci_values = (tp_for_cci - cci_mid) / cci_denominator
    cci_values = cci_values.mask(zero_mad_mask, 0.0)
    result["CCI_9"] = cci_values

    return result


def series_close_enough(left: pd.Series, right: pd.Series, *, tolerance: float = 1e-9) -> bool:
    left_values = pd.to_numeric(left, errors="raise")
    right_values = pd.to_numeric(right, errors="raise")
    return bool((left_values - right_values).abs().le(tolerance).all())


def read_day_csv(path: Path, *, expected_columns: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"DateTime": "string"})
    missing_columns = [column for column in expected_columns if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"{path} is missing expected columns: {missing_columns}")

    frame = frame.loc[:, expected_columns].copy()
    for column in ("Open", "High", "Low", "Close"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    if "Strike" in frame.columns:
        frame["Strike"] = pd.to_numeric(frame["Strike"], errors="raise").astype("int64")
    return frame


def load_raw_day_frames(day_dir: Path) -> dict[str, pd.DataFrame]:
    frames = {
        INDEX_FILE: read_day_csv(day_dir / INDEX_FILE, expected_columns=RAW_INDEX_COLUMNS),
        CALL_FILE: read_day_csv(day_dir / CALL_FILE, expected_columns=RAW_OPTION_COLUMNS),
        PUT_FILE: read_day_csv(day_dir / PUT_FILE, expected_columns=RAW_OPTION_COLUMNS),
    }
    validate_day_alignment(frames, day_dir=day_dir, expected_rows=EXPECTED_MINUTES_PER_DAY)
    return frames


def validate_day_alignment(
    frames: dict[str, pd.DataFrame],
    *,
    day_dir: Path,
    expected_rows: int,
) -> None:
    index_minutes = frames[INDEX_FILE]["DateTime"].tolist()
    if len(index_minutes) != expected_rows:
        raise ValueError(f"{day_dir} has {len(index_minutes)} NIFTY rows; expected {expected_rows}.")
    for filename in (CALL_FILE, PUT_FILE):
        candidate_minutes = frames[filename]["DateTime"].tolist()
        if len(candidate_minutes) != expected_rows:
            raise ValueError(f"{day_dir} has {len(candidate_minutes)} {filename} rows; expected {expected_rows}.")
        if candidate_minutes != index_minutes:
            raise ValueError(f"{day_dir} is not minute-aligned across {INDEX_FILE}, {filename}.")


def build_indicator_day(
    day_dir: Path,
    *,
    expected_retained_rows: int = TRIMMED_EXPECTED_ROWS,
) -> tuple[dict[str, pd.DataFrame], DayIndicatorSummary]:
    raw_frames = load_raw_day_frames(day_dir)
    enriched = {filename: compute_indicator_frame(frame) for filename, frame in raw_frames.items()}

    valid_mask = pd.Series(True, index=enriched[INDEX_FILE].index)
    for filename in REQUIRED_FILES:
        valid_mask &= enriched[filename][INDICATOR_COLUMNS].notna().all(axis=1)

    trimmed: dict[str, pd.DataFrame] = {}
    for filename, frame in enriched.items():
        trimmed_frame = frame.loc[valid_mask].reset_index(drop=True)
        if trimmed_frame.empty:
            raise ValueError(f"{day_dir} retained zero rows after indicator warm-up trimming for {filename}.")
        trimmed[filename] = trimmed_frame

    validate_day_alignment(trimmed, day_dir=day_dir, expected_rows=expected_retained_rows)

    retained_rows = len(trimmed[INDEX_FILE].index)
    if retained_rows != expected_retained_rows:
        raise ValueError(
            f"{day_dir} retained {retained_rows} rows after indicator trimming; expected {expected_retained_rows}."
        )

    summary = DayIndicatorSummary(
        trade_date=day_dir.name,
        input_rows=len(raw_frames[INDEX_FILE].index),
        retained_rows=retained_rows,
        dropped_rows=len(raw_frames[INDEX_FILE].index) - retained_rows,
        first_retained=str(trimmed[INDEX_FILE].iloc[0]["DateTime"]),
        last_retained=str(trimmed[INDEX_FILE].iloc[-1]["DateTime"]),
    )
    return trimmed, summary


def write_indicator_day(output_day_dir: Path, frames: dict[str, pd.DataFrame]) -> None:
    output_day_dir.mkdir(parents=True, exist_ok=True)
    for filename, frame in frames.items():
        frame.to_csv(output_day_dir / filename, index=False, float_format="%.10f")


def write_build_summary(output_root: Path, summaries: list[DayIndicatorSummary]) -> None:
    summary_path = output_root / "_indicator_build_summary.csv"
    output_root.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "Date",
                "InputRows",
                "RetainedRows",
                "DroppedRows",
                "FirstRetained",
                "LastRetained",
            ]
        )
        for item in summaries:
            writer.writerow(
                [
                    item.trade_date,
                    item.input_rows,
                    item.retained_rows,
                    item.dropped_rows,
                    item.first_retained,
                    item.last_retained,
                ]
            )


def load_processed_day_frames(day_dir: Path) -> dict[str, pd.DataFrame]:
    expected_index_columns = RAW_INDEX_COLUMNS + [TP_COLUMN] + INDICATOR_COLUMNS
    expected_option_columns = RAW_OPTION_COLUMNS + [TP_COLUMN] + INDICATOR_COLUMNS
    return {
        INDEX_FILE: read_day_csv(day_dir / INDEX_FILE, expected_columns=expected_index_columns),
        CALL_FILE: read_day_csv(day_dir / CALL_FILE, expected_columns=expected_option_columns),
        PUT_FILE: read_day_csv(day_dir / PUT_FILE, expected_columns=expected_option_columns),
    }


def expected_retained_minute_strings(trade_date_text: str) -> list[str]:
    trade_date = datetime.strptime(trade_date_text, "%Y-%m-%d").date()
    current = datetime.combine(trade_date, WINDOW_START)
    end = datetime.combine(trade_date, WINDOW_END)
    all_minutes: list[str] = []
    while current <= end:
        all_minutes.append(current.strftime("%Y-%m-%d %H:%M"))
        current = current.replace(second=0, microsecond=0) + timedelta(minutes=1)
    return all_minutes[19:]


def verify_indicator_day(
    raw_day_dir: Path,
    processed_day_dir: Path,
    expiries: list,
) -> list[str]:
    issues: list[str] = []
    try:
        expected_frames, summary = build_indicator_day(raw_day_dir)
    except Exception as exc:  # noqa: BLE001
        return [f"raw_rebuild_failed: {exc}"]

    try:
        actual_frames = load_processed_day_frames(processed_day_dir)
    except Exception as exc:  # noqa: BLE001
        return [f"processed_read_failed: {exc}"]

    expected_minutes = expected_retained_minute_strings(raw_day_dir.name)
    trade_date = datetime.strptime(raw_day_dir.name, "%Y-%m-%d").date()
    expected_expiry = next(expiry for expiry in expiries if expiry >= trade_date)
    expected_dte = str((expected_expiry - trade_date).days)
    expected_weekday = str(trade_date.weekday() + 1)

    for filename in REQUIRED_FILES:
        actual = actual_frames[filename].reset_index(drop=True)
        expected = expected_frames[filename].reset_index(drop=True)
        if len(actual.index) != TRIMMED_EXPECTED_ROWS:
            issues.append(f"{filename}: row_count={len(actual.index)}")
            continue
        if actual["DateTime"].tolist() != expected_minutes:
            issues.append(f"{filename}: unexpected timestamp set")
        if actual["DateTime"].tolist() != expected["DateTime"].tolist():
            issues.append(f"{filename}: timestamp mismatch versus expected build")
        if actual[INDICATOR_COLUMNS].isna().any().any():
            issues.append(f"{filename}: indicator NA values remain after trimming")

        if filename != INDEX_FILE:
            if actual["DTE"].astype(str).tolist() != [expected_dte] * TRIMMED_EXPECTED_ROWS:
                issues.append(f"{filename}: DTE mismatch")
            if actual["weekday"].astype(str).tolist() != [expected_weekday] * TRIMMED_EXPECTED_ROWS:
                issues.append(f"{filename}: weekday mismatch")

        numeric_columns = [column for column in actual.columns if column != "DateTime"]
        for column in numeric_columns:
            actual_series = pd.to_numeric(actual[column], errors="raise")
            expected_series = pd.to_numeric(expected[column], errors="raise")
            if not series_close_enough(actual_series, expected_series):
                issues.append(f"{filename}: {column} mismatch versus expected build")
                break

        if filename != INDEX_FILE:
            strike_series = pd.to_numeric(actual["Strike"], errors="raise")
            expected_strikes = pd.to_numeric(expected["Strike"], errors="raise")
            if not strike_series.equals(expected_strikes):
                issues.append(f"{filename}: strike mismatch versus expected build")

    try:
        validate_day_alignment(actual_frames, day_dir=processed_day_dir, expected_rows=TRIMMED_EXPECTED_ROWS)
    except Exception as exc:  # noqa: BLE001
        issues.append(str(exc))

    for minute, close_value in zip(
        actual_frames[INDEX_FILE]["DateTime"].tolist(),
        pd.to_numeric(actual_frames[INDEX_FILE]["Close"], errors="raise").tolist(),
        strict=True,
    ):
        expected_strike = calculate_atm_strike(close_value)
        for filename in (CALL_FILE, PUT_FILE):
            strike_value = int(pd.to_numeric(actual_frames[filename].loc[actual_frames[filename]["DateTime"] == minute, "Strike"]).iloc[0])
            if strike_value != expected_strike:
                issues.append(f"{filename}: strike mismatch versus NIFTY close at {minute}")
                break

    if summary.first_retained != expected_minutes[0]:
        issues.append(f"expected first retained minute {expected_minutes[0]}, found {summary.first_retained}")
    if summary.last_retained != expected_minutes[-1]:
        issues.append(f"expected last retained minute {expected_minutes[-1]}, found {summary.last_retained}")

    return issues


def load_expiries() -> list:
    return load_expiry_calendar(CANONICAL_NIFTY_EXPIRY_FILE, index_name="NIFTY")


def raw_trade_date_dirs(dataset_root: Path | None = None) -> list[Path]:
    return iter_trade_date_dirs(dataset_root or CANONICAL_DATASET_ROOT)


def processed_trade_date_dirs(dataset_root: Path | None = None) -> list[Path]:
    return iter_trade_date_dirs(dataset_root or CANONICAL_INDICATOR_DATASET_ROOT)

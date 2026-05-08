from __future__ import annotations

import json
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path
from typing import Callable

import pandas as pd

from indicator_dataset import (
    CALL_FILE,
    INDEX_FILE,
    INDICATOR_COLUMNS,
    PUT_FILE,
    RAW_INDEX_COLUMNS,
    RAW_OPTION_COLUMNS,
    REQUIRED_FILES,
    TP_COLUMN,
    DayIndicatorSummary,
    compute_indicator_frame,
    load_processed_day_frames,
    read_day_csv,
    series_close_enough,
    validate_day_alignment,
    write_build_summary,
    write_indicator_day,
)
from nifty_atm_pipeline import (
    CANONICAL_DATASET_ROOT,
    CANONICAL_INDICATOR_DATASET_ROOT,
    CANONICAL_NIFTY_EXPIRY_FILE,
    EXPECTED_MINUTES_PER_DAY,
    WINDOW_END,
    WINDOW_START,
    clean_index_window_rows,
    clean_option_window_rows,
    fetch_index_rows_for_window,
    fetch_option_rows_for_window,
    floor_to_minute,
    get_index_config,
    iter_trade_date_dirs,
    load_expiry_calendar,
    make_breeze_client,
    parse_breeze_datetime,
    read_session_token,
    resolve_api_credentials,
    resolve_expiry_for_trade_date,
    resolve_previous_trade_date,
)

CANONICAL_BUFFER_DATASET_ROOT = Path("data") / "raw" / "atm-options-contract-bars-v1"
TRADE_CALENDAR_FILENAME = "nse_trading_calendar_2024_2026.json"
REMOVED_NON_TRADING_DAYS_FILENAME = "removed_non_trading_days.json"
REMOVED_UNRESOLVED_DAYS_FILENAME = "removed_unresolved_trading_days.json"
PREVIOUS_SESSION_START = dtime(15, 25)
PREVIOUS_SESSION_END = dtime(15, 29)
OPTION_PREVIOUS_SESSION_START = dtime(9, 15)
CURRENT_SESSION_BUFFER_START = dtime(9, 15)
BUFFER_INDEX_FILENAME = "NIFTY_buffer.csv"
SWITCH_MANIFEST_FILENAME = "switch_manifest.json"


@dataclass(slots=True)
class SwitchEvent:
    timestamp: str
    previous_strike: int
    new_strike: int
    side: str
    expiry: str


@dataclass(slots=True)
class TradeDayContext:
    trade_date: date
    previous_trade_date: date
    expiry: str
    raw_frames: dict[str, pd.DataFrame]
    call_strikes: list[int]
    put_strikes: list[int]
    call_switches: list[SwitchEvent]
    put_switches: list[SwitchEvent]


def canonical_output_minutes(trade_date: date) -> list[str]:
    current = datetime.combine(trade_date, WINDOW_START)
    end = datetime.combine(trade_date, WINDOW_END)
    minutes: list[str] = []
    while current <= end:
        minutes.append(current.strftime("%Y-%m-%d %H:%M"))
        current += timedelta(minutes=1)
    return minutes


def minute_strings(start: datetime, end: datetime) -> list[str]:
    if start > end:
        raise ValueError("start must be before or equal to end.")
    current = start
    minutes: list[str] = []
    while current <= end:
        minutes.append(current.strftime("%Y-%m-%d %H:%M"))
        current += timedelta(minutes=1)
    return minutes


def raw_manifest_dir(raw_root: Path) -> Path:
    return raw_root / "_repair" / "manifests"


def raw_manifest_file(raw_root: Path, filename: str) -> Path:
    return raw_manifest_dir(raw_root) / filename


def read_json_file(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def resolve_nifty_expiry_file(raw_root: Path) -> Path:
    candidate = raw_root.parent / CANONICAL_NIFTY_EXPIRY_FILE.name
    if candidate.exists():
        return candidate
    if raw_root.resolve() == CANONICAL_DATASET_ROOT.resolve() and CANONICAL_NIFTY_EXPIRY_FILE.exists():
        return CANONICAL_NIFTY_EXPIRY_FILE
    raise FileNotFoundError(
        f"Missing NIFTY expiry file for raw root {raw_root}: expected {candidate}"
    )


def load_expiries_for_raw_root(raw_root: Path) -> list[date]:
    return load_expiry_calendar(resolve_nifty_expiry_file(raw_root), index_name="NIFTY")


def load_removed_trade_dates(raw_root: Path = CANONICAL_DATASET_ROOT) -> set[date]:
    removed_dates: set[date] = set()
    removed_non_trading_days_file = raw_manifest_file(raw_root, REMOVED_NON_TRADING_DAYS_FILENAME)
    removed_unresolved_days_file = raw_manifest_file(raw_root, REMOVED_UNRESOLVED_DAYS_FILENAME)
    if removed_non_trading_days_file.exists():
        payload = read_json_file(removed_non_trading_days_file)
        removed_dates.update(date.fromisoformat(item["trade_date"]) for item in payload)
    if removed_unresolved_days_file.exists():
        payload = read_json_file(removed_unresolved_days_file)
        if isinstance(payload, dict) and payload.get("trade_date"):
            removed_dates.add(date.fromisoformat(payload["trade_date"]))
    return removed_dates


def load_holiday_dates(raw_root: Path = CANONICAL_DATASET_ROOT) -> set[date]:
    calendar_file = raw_manifest_file(raw_root, TRADE_CALENDAR_FILENAME)
    if not calendar_file.exists():
        raise FileNotFoundError(f"Missing trading calendar manifest: {calendar_file}")
    payload = read_json_file(calendar_file)
    return {date.fromisoformat(day_text) for day_text in payload.get("days", {})}


def resolve_previous_valid_trade_date(
    trade_date: date,
    holiday_dates: set[date],
    removed_dates: set[date],
) -> date:
    candidate = trade_date - timedelta(days=1)
    blocked_dates = holiday_dates | removed_dates
    while candidate.weekday() >= 5 or candidate in blocked_dates:
        candidate -= timedelta(days=1)
    return candidate


def load_raw_day_frames(day_dir: Path) -> dict[str, pd.DataFrame]:
    frames = {
        INDEX_FILE: read_day_csv(day_dir / INDEX_FILE, expected_columns=RAW_INDEX_COLUMNS),
        CALL_FILE: read_day_csv(day_dir / CALL_FILE, expected_columns=RAW_OPTION_COLUMNS),
        PUT_FILE: read_day_csv(day_dir / PUT_FILE, expected_columns=RAW_OPTION_COLUMNS),
    }
    validate_day_alignment(frames, day_dir=day_dir, expected_rows=EXPECTED_MINUTES_PER_DAY)
    return frames


def detect_atm_switches(option_frame: pd.DataFrame, *, side: str, expiry: str) -> tuple[list[SwitchEvent], list[int]]:
    strikes = [int(value) for value in pd.to_numeric(option_frame["Strike"], errors="raise").tolist()]
    unique_strikes = sorted(set(strikes))
    switches: list[SwitchEvent] = []
    previous_strike = strikes[0]
    timestamps = option_frame["DateTime"].astype(str).tolist()
    for timestamp, strike in zip(timestamps[1:], strikes[1:], strict=True):
        if strike == previous_strike:
            continue
        switches.append(
            SwitchEvent(
                timestamp=timestamp,
                previous_strike=previous_strike,
                new_strike=strike,
                side=side,
                expiry=expiry,
            )
        )
        previous_strike = strike
    return switches, unique_strikes


def build_trade_day_context(
    day_dir: Path,
    expiries: list[date],
    holiday_dates: set[date],
    removed_dates: set[date],
    trade_dates: list[date] | None = None,
) -> TradeDayContext:
    trade_date = date.fromisoformat(day_dir.name)
    if trade_dates is not None:
        try:
            previous_trade_date = resolve_previous_trade_date(trade_date, trade_dates)
        except ValueError:
            previous_trade_date = resolve_previous_valid_trade_date(trade_date, holiday_dates, removed_dates)
    else:
        previous_trade_date = resolve_previous_valid_trade_date(trade_date, holiday_dates, removed_dates)
    expiry = resolve_expiry_for_trade_date(trade_date, expiries)
    raw_frames = load_raw_day_frames(day_dir)
    call_switches, call_strikes = detect_atm_switches(raw_frames[CALL_FILE], side="call", expiry=expiry)
    put_switches, put_strikes = detect_atm_switches(raw_frames[PUT_FILE], side="put", expiry=expiry)
    return TradeDayContext(
        trade_date=trade_date,
        previous_trade_date=previous_trade_date,
        expiry=expiry,
        raw_frames=raw_frames,
        call_strikes=call_strikes,
        put_strikes=put_strikes,
        call_switches=call_switches,
        put_switches=put_switches,
    )


def normalize_datetime_column(frame: pd.DataFrame) -> pd.DataFrame:
    normalized = frame.copy()
    normalized["DateTime"] = normalized["DateTime"].astype(str)
    return normalized


def day_sidecar_root(sidecar_root: Path, trade_date: date) -> Path:
    return sidecar_root / trade_date.isoformat()


def write_sidecar_frame(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.10f")


def load_sidecar_frame(path: Path, *, expected_columns: list[str]) -> pd.DataFrame:
    return read_day_csv(path, expected_columns=expected_columns)


def expected_buffer_minutes(context: TradeDayContext) -> list[str]:
    previous_start = datetime.combine(context.previous_trade_date, PREVIOUS_SESSION_START)
    previous_end = datetime.combine(context.previous_trade_date, PREVIOUS_SESSION_END)
    current_start = datetime.combine(context.trade_date, CURRENT_SESSION_BUFFER_START)
    current_end = datetime.combine(context.trade_date, WINDOW_END)
    return minute_strings(previous_start, previous_end) + minute_strings(current_start, current_end)


def validate_buffer_frame(
    frame: pd.DataFrame,
    context: TradeDayContext,
    *,
    path: Path,
    strike: int | None = None,
    required_minutes: list[str] | None = None,
    exact_minutes: bool = False,
    minimum_bars_before_first_required: int | None = None,
) -> None:
    actual_minutes = frame["DateTime"].astype(str).tolist()
    if actual_minutes != sorted(actual_minutes):
        raise ValueError(f"{path} is not sorted by DateTime.")
    if len(actual_minutes) != len(set(actual_minutes)):
        raise ValueError(f"{path} contains duplicate DateTime rows.")
    if required_minutes is not None:
        if exact_minutes:
            if actual_minutes != required_minutes:
                raise ValueError(
                    f"{path} does not match expected buffer minutes for {context.trade_date.isoformat()} "
                    f"({len(actual_minutes)} rows, expected {len(required_minutes)})."
                )
        else:
            actual_minute_set = set(actual_minutes)
            missing_minutes = [minute for minute in required_minutes if minute not in actual_minute_set]
            if missing_minutes:
                sample = ", ".join(missing_minutes[:5])
                raise ValueError(f"{path} is missing required minutes: {sample}")
            if minimum_bars_before_first_required is not None and required_minutes:
                positions = {minute: index for index, minute in enumerate(actual_minutes)}
                first_required_index = min(positions[minute] for minute in required_minutes)
                if first_required_index + 1 < minimum_bars_before_first_required:
                    raise ValueError(
                        f"{path} has only {first_required_index + 1} bars up to the first required minute; "
                        f"need at least {minimum_bars_before_first_required}."
                    )
    if strike is not None:
        strikes = pd.to_numeric(frame["Strike"], errors="raise").astype("int64")
        if not strikes.eq(strike).all():
            raise ValueError(f"{path} contains rows for a strike other than {strike}.")


def current_day_minutes(trade_date: date, start_time: dtime, end_time: dtime) -> list[str]:
    start = datetime.combine(trade_date, start_time)
    end = datetime.combine(trade_date, end_time)
    return minute_strings(start, end)


def load_valid_sidecar_frame(
    path: Path,
    *,
    expected_columns: list[str],
    context: TradeDayContext,
    fetch_missing: bool,
    strike: int | None = None,
    required_minutes: list[str] | None = None,
    exact_minutes: bool = False,
    minimum_bars_before_first_required: int | None = None,
) -> pd.DataFrame | None:
    if not path.exists():
        if fetch_missing:
            return None
        raise FileNotFoundError(f"Missing buffered sidecar file: {path}")
    try:
        frame = load_sidecar_frame(path, expected_columns=expected_columns)
        validate_buffer_frame(
            frame,
            context,
            path=path,
            strike=strike,
            required_minutes=required_minutes,
            exact_minutes=exact_minutes,
            minimum_bars_before_first_required=minimum_bars_before_first_required,
        )
        return frame
    except Exception as exc:
        if fetch_missing:
            return None
        raise ValueError(f"Invalid buffered sidecar file {path}: {exc}") from exc


def breeze_rows_to_frame(rows: list[dict], *, strike: int | None = None) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for row in rows:
        dt = parse_breeze_datetime(row.get("datetime"))
        if dt is None:
            continue
        record: dict[str, object] = {
            "DateTime": floor_to_minute(dt).strftime("%Y-%m-%d %H:%M"),
            "Open": float(row["open"]),
            "High": float(row["high"]),
            "Low": float(row["low"]),
            "Close": float(row["close"]),
        }
        if strike is not None:
            record["Strike"] = int(strike)
        records.append(record)
    frame = pd.DataFrame.from_records(records)
    if frame.empty:
        columns = RAW_INDEX_COLUMNS if strike is None else ["DateTime", "Open", "High", "Low", "Close", "Strike"]
        return pd.DataFrame(columns=columns)
    sort_columns = ["DateTime"] if strike is None else ["DateTime", "Strike"]
    return frame.sort_values(sort_columns).drop_duplicates(sort_columns, keep="last").reset_index(drop=True)


def required_option_minutes(context: TradeDayContext, *, side: str, strike: int) -> list[str]:
    filename = CALL_FILE if side == "call" else PUT_FILE
    option_frame = context.raw_frames[filename]
    strikes = pd.to_numeric(option_frame["Strike"], errors="raise").astype("int64")
    return option_frame.loc[strikes.eq(strike), "DateTime"].astype(str).tolist()


def fallback_previous_index_frame(raw_root: Path, previous_trade_date: date) -> pd.DataFrame:
    previous_day_dir = raw_root / previous_trade_date.isoformat()
    frame = read_day_csv(previous_day_dir / INDEX_FILE, expected_columns=RAW_INDEX_COLUMNS)
    if len(frame.index) < 20:
        raise ValueError(
            f"{previous_day_dir / INDEX_FILE} has only {len(frame.index)} rows; need at least 20 for index fallback."
        )
    return frame.tail(20).reset_index(drop=True)


def fetch_index_buffer_frame(
    client,
    context: TradeDayContext,
    *,
    raw_root: Path,
    sidecar_root: Path,
    config,
    sleep_fn: Callable[[float], None],
    fetch_missing: bool,
) -> pd.DataFrame:
    cache_path = day_sidecar_root(sidecar_root, context.trade_date) / "index" / BUFFER_INDEX_FILENAME
    cached_frame = load_valid_sidecar_frame(
        cache_path,
        expected_columns=RAW_INDEX_COLUMNS,
        context=context,
        fetch_missing=fetch_missing,
        required_minutes=canonical_output_minutes(context.trade_date),
        minimum_bars_before_first_required=20,
    )
    if cached_frame is not None:
        return cached_frame

    previous_start = datetime.combine(context.previous_trade_date, PREVIOUS_SESSION_START)
    previous_end = datetime.combine(context.previous_trade_date, PREVIOUS_SESSION_END)
    current_start = datetime.combine(context.trade_date, CURRENT_SESSION_BUFFER_START)
    current_end = datetime.combine(context.trade_date, WINDOW_END)

    previous_rows = clean_index_window_rows(
        fetch_index_rows_for_window(client, previous_start, previous_end, config=config, sleep_fn=sleep_fn),
        previous_start,
        previous_end,
    )
    current_rows = clean_index_window_rows(
        fetch_index_rows_for_window(client, current_start, current_end, config=config, sleep_fn=sleep_fn),
        current_start,
        current_end,
    )
    previous_frame = breeze_rows_to_frame(previous_rows)
    if previous_frame.empty:
        previous_frame = normalize_datetime_column(fallback_previous_index_frame(raw_root, context.previous_trade_date))
    frame = pd.concat(
        [
            previous_frame,
            breeze_rows_to_frame(current_rows),
        ],
        ignore_index=True,
    )
    frame = frame.sort_values("DateTime").drop_duplicates(["DateTime"], keep="last").reset_index(drop=True)
    validate_buffer_frame(
        frame,
        context,
        path=cache_path,
        required_minutes=canonical_output_minutes(context.trade_date),
        minimum_bars_before_first_required=20,
    )
    write_sidecar_frame(cache_path, frame)
    return frame


def option_sidecar_path(
    sidecar_root: Path,
    trade_date: date,
    *,
    side: str,
    expiry: str,
    strike: int,
) -> Path:
    return day_sidecar_root(sidecar_root, trade_date) / side / expiry / f"{strike}.csv"


def fetch_option_buffer_frame(
    client,
    context: TradeDayContext,
    *,
    sidecar_root: Path,
    side: str,
    strike: int,
    config,
    sleep_fn: Callable[[float], None],
    fetch_missing: bool,
) -> pd.DataFrame:
    cache_path = option_sidecar_path(
        sidecar_root,
        context.trade_date,
        side=side,
        expiry=context.expiry,
        strike=strike,
    )
    required_minutes = required_option_minutes(context, side=side, strike=strike)
    cached_frame = load_valid_sidecar_frame(
        cache_path,
        expected_columns=["DateTime", "Open", "High", "Low", "Close", "Strike"],
        context=context,
        fetch_missing=fetch_missing,
        strike=strike,
        required_minutes=required_minutes,
        minimum_bars_before_first_required=20,
    )
    if cached_frame is not None:
        return cached_frame

    previous_start = datetime.combine(context.previous_trade_date, OPTION_PREVIOUS_SESSION_START)
    previous_end = datetime.combine(context.previous_trade_date, PREVIOUS_SESSION_END)
    current_start = datetime.combine(context.trade_date, CURRENT_SESSION_BUFFER_START)
    current_end = datetime.combine(context.trade_date, WINDOW_END)

    previous_rows = clean_option_window_rows(
        fetch_option_rows_for_window(
            client,
            previous_start,
            previous_end,
            context.expiry,
            side,
            strike,
            config=config,
            sleep_fn=sleep_fn,
        ),
        previous_start,
        previous_end,
        side,
        strike,
    )
    current_rows = clean_option_window_rows(
        fetch_option_rows_for_window(
            client,
            current_start,
            current_end,
            context.expiry,
            side,
            strike,
            config=config,
            sleep_fn=sleep_fn,
        ),
        current_start,
        current_end,
        side,
        strike,
    )
    frame = pd.concat(
        [
            breeze_rows_to_frame(previous_rows, strike=strike),
            breeze_rows_to_frame(current_rows, strike=strike),
        ],
        ignore_index=True,
    )
    frame = frame.sort_values(["DateTime", "Strike"]).drop_duplicates(["DateTime", "Strike"], keep="last").reset_index(drop=True)
    validate_buffer_frame(
        frame,
        context,
        path=cache_path,
        strike=strike,
        required_minutes=required_minutes,
        minimum_bars_before_first_required=20,
    )
    write_sidecar_frame(cache_path, frame)
    return frame


def expected_output_frame(frame: pd.DataFrame, trade_date: date, *, key_columns: list[str]) -> pd.DataFrame:
    datetimes = pd.to_datetime(frame["DateTime"], format="%Y-%m-%d %H:%M", errors="raise")
    start = datetime.combine(trade_date, WINDOW_START)
    end = datetime.combine(trade_date, WINDOW_END)
    sliced = frame.loc[(datetimes >= start) & (datetimes <= end)].copy()
    if sliced.empty:
        raise ValueError(f"No rows remained in the canonical trade window for {trade_date.isoformat()}.")
    return sliced.sort_values(key_columns).drop_duplicates(key_columns, keep="last").reset_index(drop=True)


def build_processed_index_frame(raw_index_frame: pd.DataFrame, buffered_index_frame: pd.DataFrame, trade_date: date) -> pd.DataFrame:
    enriched = compute_indicator_frame(normalize_datetime_column(buffered_index_frame))
    current_rows = expected_output_frame(
        enriched.loc[:, ["DateTime", TP_COLUMN] + INDICATOR_COLUMNS].copy(),
        trade_date,
        key_columns=["DateTime"],
    )
    processed = raw_index_frame.merge(current_rows, on="DateTime", how="left", validate="one_to_one")
    if len(processed.index) != EXPECTED_MINUTES_PER_DAY:
        raise ValueError(f"Expected {EXPECTED_MINUTES_PER_DAY} NIFTY rows, found {len(processed.index)}.")
    return processed


def build_processed_option_frame(
    raw_option_frame: pd.DataFrame,
    contract_frames: list[pd.DataFrame],
    trade_date: date,
) -> pd.DataFrame:
    enriched_frames: list[pd.DataFrame] = []
    for frame in contract_frames:
        enriched = compute_indicator_frame(normalize_datetime_column(frame))
        current_rows = expected_output_frame(
            enriched.loc[:, ["DateTime", "Strike", TP_COLUMN] + INDICATOR_COLUMNS].copy(),
            trade_date,
            key_columns=["DateTime", "Strike"],
        )
        enriched_frames.append(current_rows)
    lookup = pd.concat(enriched_frames, ignore_index=True)
    lookup = lookup.sort_values(["DateTime", "Strike"]).drop_duplicates(["DateTime", "Strike"], keep="last")
    processed = raw_option_frame.merge(lookup, on=["DateTime", "Strike"], how="left", validate="one_to_one")
    if len(processed.index) != EXPECTED_MINUTES_PER_DAY:
        raise ValueError(f"Expected {EXPECTED_MINUTES_PER_DAY} option rows, found {len(processed.index)}.")
    return processed


def validate_no_indicator_nas(frames: dict[str, pd.DataFrame], *, trade_date: date) -> None:
    for filename, frame in frames.items():
        if frame[INDICATOR_COLUMNS].isna().any().any():
            raise ValueError(f"{trade_date.isoformat()} {filename} still contains indicator NA values.")


def manifest_payload(context: TradeDayContext) -> dict[str, object]:
    return {
        "trade_date": context.trade_date.isoformat(),
        "previous_trade_date": context.previous_trade_date.isoformat(),
        "expiry": context.expiry,
        "buffer_policy": {
            "index_previous_session_start": PREVIOUS_SESSION_START.strftime("%H:%M"),
            "option_previous_session_start": OPTION_PREVIOUS_SESSION_START.strftime("%H:%M"),
            "previous_session_end": PREVIOUS_SESSION_END.strftime("%H:%M"),
            "current_session_start": CURRENT_SESSION_BUFFER_START.strftime("%H:%M"),
            "current_session_end": WINDOW_END.strftime("%H:%M"),
            "canonical_output_start": WINDOW_START.strftime("%H:%M"),
            "canonical_output_end": WINDOW_END.strftime("%H:%M"),
        },
        "call_unique_strikes": context.call_strikes,
        "put_unique_strikes": context.put_strikes,
        "call_switches": [asdict(item) for item in context.call_switches],
        "put_switches": [asdict(item) for item in context.put_switches],
    }


def write_switch_manifest(sidecar_root: Path, context: TradeDayContext) -> None:
    manifest_path = day_sidecar_root(sidecar_root, context.trade_date) / SWITCH_MANIFEST_FILENAME
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest_payload(context), indent=2), encoding="utf-8")


def load_switch_manifest(sidecar_root: Path, trade_date: date) -> dict[str, object]:
    manifest_path = day_sidecar_root(sidecar_root, trade_date) / SWITCH_MANIFEST_FILENAME
    return read_json_file(manifest_path)


def summarize_processed_day(day_dir: Path) -> DayIndicatorSummary:
    frames = load_processed_day_frames(day_dir)
    validate_day_alignment(frames, day_dir=day_dir, expected_rows=EXPECTED_MINUTES_PER_DAY)
    validate_no_indicator_nas(frames, trade_date=date.fromisoformat(day_dir.name))
    index_frame = frames[INDEX_FILE].reset_index(drop=True)
    return DayIndicatorSummary(
        trade_date=day_dir.name,
        input_rows=EXPECTED_MINUTES_PER_DAY,
        retained_rows=EXPECTED_MINUTES_PER_DAY,
        dropped_rows=0,
        first_retained=str(index_frame.iloc[0]["DateTime"]),
        last_retained=str(index_frame.iloc[-1]["DateTime"]),
    )


def load_existing_stage_summaries(stage_root: Path) -> dict[str, DayIndicatorSummary]:
    summaries: dict[str, DayIndicatorSummary] = {}
    if not stage_root.exists():
        return summaries
    for day_dir in iter_trade_date_dirs(stage_root):
        try:
            summaries[day_dir.name] = summarize_processed_day(day_dir)
        except Exception:
            shutil.rmtree(day_dir, ignore_errors=True)
    return summaries


def build_corrected_indicator_day(
    day_dir: Path,
    *,
    sidecar_root: Path,
    expiries: list[date],
    holiday_dates: set[date],
    removed_dates: set[date],
    trade_dates: list[date],
    client=None,
    sleep_fn: Callable[[float], None],
    fetch_missing: bool,
    write_manifest: bool,
) -> tuple[dict[str, pd.DataFrame], DayIndicatorSummary]:
    context = build_trade_day_context(day_dir, expiries, holiday_dates, removed_dates, trade_dates=trade_dates)
    if write_manifest:
        write_switch_manifest(sidecar_root, context)

    if client is None and fetch_missing:
        raise ValueError("A Breeze client is required when fetch_missing=True.")

    config = get_index_config("NIFTY")
    buffered_index = fetch_index_buffer_frame(
        client,
        context,
        raw_root=day_dir.parent,
        sidecar_root=sidecar_root,
        config=config,
        sleep_fn=sleep_fn,
        fetch_missing=fetch_missing,
    )
    call_contract_frames = [
        fetch_option_buffer_frame(
            client,
            context,
            sidecar_root=sidecar_root,
            side="call",
            strike=strike,
            config=config,
            sleep_fn=sleep_fn,
            fetch_missing=fetch_missing,
        )
        for strike in context.call_strikes
    ]
    put_contract_frames = [
        fetch_option_buffer_frame(
            client,
            context,
            sidecar_root=sidecar_root,
            side="put",
            strike=strike,
            config=config,
            sleep_fn=sleep_fn,
            fetch_missing=fetch_missing,
        )
        for strike in context.put_strikes
    ]

    processed_frames = {
        INDEX_FILE: build_processed_index_frame(context.raw_frames[INDEX_FILE], buffered_index, context.trade_date),
        CALL_FILE: build_processed_option_frame(context.raw_frames[CALL_FILE], call_contract_frames, context.trade_date),
        PUT_FILE: build_processed_option_frame(context.raw_frames[PUT_FILE], put_contract_frames, context.trade_date),
    }

    validate_day_alignment(processed_frames, day_dir=day_dir, expected_rows=EXPECTED_MINUTES_PER_DAY)
    validate_no_indicator_nas(processed_frames, trade_date=context.trade_date)

    summary = DayIndicatorSummary(
        trade_date=context.trade_date.isoformat(),
        input_rows=EXPECTED_MINUTES_PER_DAY,
        retained_rows=EXPECTED_MINUTES_PER_DAY,
        dropped_rows=0,
        first_retained=processed_frames[INDEX_FILE].iloc[0]["DateTime"],
        last_retained=processed_frames[INDEX_FILE].iloc[-1]["DateTime"],
    )
    return processed_frames, summary


def verify_manifest(sidecar_root: Path, context: TradeDayContext) -> list[str]:
    issues: list[str] = []
    manifest_path = day_sidecar_root(sidecar_root, context.trade_date) / SWITCH_MANIFEST_FILENAME
    if not manifest_path.exists():
        return [f"missing switch manifest: {manifest_path}"]
    manifest = load_switch_manifest(sidecar_root, context.trade_date)
    if manifest.get("expiry") != context.expiry:
        issues.append("switch manifest expiry mismatch")
    expected_call = [asdict(item) for item in context.call_switches]
    expected_put = [asdict(item) for item in context.put_switches]
    if manifest.get("call_switches") != expected_call:
        issues.append("call switch manifest mismatch")
    if manifest.get("put_switches") != expected_put:
        issues.append("put switch manifest mismatch")
    if manifest.get("call_unique_strikes") != context.call_strikes:
        issues.append("call unique strikes manifest mismatch")
    if manifest.get("put_unique_strikes") != context.put_strikes:
        issues.append("put unique strikes manifest mismatch")
    for strike in context.call_strikes:
        if not option_sidecar_path(sidecar_root, context.trade_date, side="call", expiry=context.expiry, strike=strike).exists():
            issues.append(f"missing call sidecar for strike {strike}")
    for strike in context.put_strikes:
        if not option_sidecar_path(sidecar_root, context.trade_date, side="put", expiry=context.expiry, strike=strike).exists():
            issues.append(f"missing put sidecar for strike {strike}")
    return issues


def verify_corrected_indicator_day(
    raw_day_dir: Path,
    processed_day_dir: Path,
    *,
    sidecar_root: Path,
    expiries: list[date],
    holiday_dates: set[date],
    removed_dates: set[date],
    trade_dates: list[date],
) -> list[str]:
    issues: list[str] = []
    context = build_trade_day_context(raw_day_dir, expiries, holiday_dates, removed_dates, trade_dates=trade_dates)
    issues.extend(verify_manifest(sidecar_root, context))

    try:
        expected_frames, _ = build_corrected_indicator_day(
            raw_day_dir,
            sidecar_root=sidecar_root,
            expiries=expiries,
            holiday_dates=holiday_dates,
            removed_dates=removed_dates,
            trade_dates=trade_dates,
            client=None,
            sleep_fn=lambda *_: None,
            fetch_missing=False,
            write_manifest=False,
        )
    except Exception as exc:  # noqa: BLE001
        return issues + [f"sidecar_rebuild_failed: {exc}"]

    try:
        actual_frames = load_processed_day_frames(processed_day_dir)
    except Exception as exc:  # noqa: BLE001
        return issues + [f"processed_read_failed: {exc}"]

    expected_minutes = canonical_output_minutes(context.trade_date)
    expected_dte = str((date.fromisoformat(context.expiry) - context.trade_date).days)
    expected_weekday = str(context.trade_date.weekday() + 1)

    for filename in REQUIRED_FILES:
        actual = actual_frames[filename].reset_index(drop=True)
        expected = expected_frames[filename].reset_index(drop=True)
        if len(actual.index) != EXPECTED_MINUTES_PER_DAY:
            issues.append(f"{filename}: row_count={len(actual.index)}")
            continue
        if actual["DateTime"].tolist() != expected_minutes:
            issues.append(f"{filename}: unexpected timestamp set")
        if actual["DateTime"].tolist() != expected["DateTime"].tolist():
            issues.append(f"{filename}: timestamp mismatch versus sidecar rebuild")
        if actual[INDICATOR_COLUMNS].isna().any().any():
            issues.append(f"{filename}: indicator NA values remain")

        if filename != INDEX_FILE:
            if actual["DTE"].astype(str).tolist() != [expected_dte] * EXPECTED_MINUTES_PER_DAY:
                issues.append(f"{filename}: DTE mismatch")
            if actual["weekday"].astype(str).tolist() != [expected_weekday] * EXPECTED_MINUTES_PER_DAY:
                issues.append(f"{filename}: weekday mismatch")

        numeric_columns = [column for column in actual.columns if column != "DateTime"]
        for column in numeric_columns:
            actual_series = pd.to_numeric(actual[column], errors="raise")
            expected_series = pd.to_numeric(expected[column], errors="raise")
            if not series_close_enough(actual_series, expected_series):
                issues.append(f"{filename}: {column} mismatch versus sidecar rebuild")
                break

    try:
        validate_day_alignment(actual_frames, day_dir=processed_day_dir, expected_rows=EXPECTED_MINUTES_PER_DAY)
    except Exception as exc:  # noqa: BLE001
        issues.append(str(exc))

    return issues


def verify_corrected_dataset(
    *,
    raw_root: Path,
    processed_root: Path,
    sidecar_root: Path,
    json_out: Path | None = None,
) -> dict[str, object]:
    expiries = load_expiries_for_raw_root(raw_root)
    holiday_dates = load_holiday_dates(raw_root)
    removed_dates = load_removed_trade_dates(raw_root)
    day_dirs = iter_trade_date_dirs(raw_root)
    trade_dates = [date.fromisoformat(day_dir.name) for day_dir in day_dirs]
    issues_by_day: dict[str, list[str]] = {}
    for day_dir in day_dirs:
        issues = verify_corrected_indicator_day(
            day_dir,
            processed_root / day_dir.name,
            sidecar_root=sidecar_root,
            expiries=expiries,
            holiday_dates=holiday_dates,
            removed_dates=removed_dates,
            trade_dates=trade_dates,
        )
        if issues:
            issues_by_day[day_dir.name] = issues

    report = {
        "generated_at_utc": datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
        "raw_root": str(raw_root),
        "processed_root": str(processed_root),
        "sidecar_root": str(sidecar_root),
        "summary": {
            "folders": len(day_dirs),
            "healthy": len(day_dirs) - len(issues_by_day),
            "problem_days": len(issues_by_day),
        },
        "issues_by_day": issues_by_day,
    }
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def replace_directory_with_stage(output_root: Path, stage_root: Path) -> None:
    backup_root = output_root.with_name(f"{output_root.name}.backup-{datetime.now().strftime('%Y%m%d%H%M%S')}")
    if output_root.exists():
        output_root.rename(backup_root)
    try:
        stage_root.rename(output_root)
    except Exception:
        if backup_root.exists() and not output_root.exists():
            backup_root.rename(output_root)
        raise
    if backup_root.exists():
        shutil.rmtree(backup_root)


def rebuild_corrected_indicator_dataset(
    *,
    input_root: Path = CANONICAL_DATASET_ROOT,
    output_root: Path = CANONICAL_INDICATOR_DATASET_ROOT,
    sidecar_root: Path = CANONICAL_BUFFER_DATASET_ROOT,
    credentials_file: Path | None = None,
    api_key: str | None = None,
    api_secret: str | None = None,
    session_token: str | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, object]:
    if input_root.resolve() == output_root.resolve():
        raise ValueError("The indicator output root must be different from the canonical raw input root.")

    expiries = load_expiries_for_raw_root(input_root)
    holiday_dates = load_holiday_dates(input_root)
    removed_dates = load_removed_trade_dates(input_root)
    credentials = resolve_api_credentials(
        api_key=api_key,
        api_secret=api_secret,
        credentials_file=credentials_file,
    )
    runtime_session = read_session_token(session_token)
    client = make_breeze_client(
        api_key=credentials.api_key,
        api_secret=credentials.api_secret,
        session_token=runtime_session,
    )

    stage_root = output_root.with_name(f"{output_root.name}.staging")
    existing_summaries = load_existing_stage_summaries(stage_root)
    stage_root.mkdir(parents=True, exist_ok=True)

    day_dirs = iter_trade_date_dirs(input_root)
    trade_dates = [date.fromisoformat(day_dir.name) for day_dir in day_dirs]
    summaries_by_day: dict[str, DayIndicatorSummary] = dict(existing_summaries)
    if existing_summaries:
        print(
            f"Resuming corrected rolling ATM indicator dataset build from {input_root} into {stage_root} "
            f"with {len(existing_summaries)} completed day folders already present"
        )
    else:
        print(f"Building corrected rolling ATM indicator dataset from {input_root} into {stage_root}")

    for index, day_dir in enumerate(day_dirs, start=1):
        if day_dir.name in summaries_by_day:
            print(f"[{index}/{len(day_dirs)}] {day_dir.name}: reusing existing staged day")
            continue
        frames, summary = build_corrected_indicator_day(
            day_dir,
            sidecar_root=sidecar_root,
            expiries=expiries,
            holiday_dates=holiday_dates,
            removed_dates=removed_dates,
            trade_dates=trade_dates,
            client=client,
            sleep_fn=sleep_fn,
            fetch_missing=True,
            write_manifest=True,
        )
        write_indicator_day(stage_root / day_dir.name, frames)
        summaries_by_day[day_dir.name] = summary
        print(
            f"[{index}/{len(day_dirs)}] {day_dir.name}: "
            f"rebuilt {summary.retained_rows} rows with buffered indicators"
        )

    ordered_summaries = [summaries_by_day[day_dir.name] for day_dir in day_dirs]
    write_build_summary(stage_root, ordered_summaries)
    report = verify_corrected_dataset(raw_root=input_root, processed_root=stage_root, sidecar_root=sidecar_root)
    summary = report["summary"]
    print(json.dumps(summary, indent=2))
    if summary["problem_days"] != 0:
        raise RuntimeError(f"Verification failed for staged dataset: {summary}")

    replace_directory_with_stage(output_root, stage_root)
    return report

from __future__ import annotations

import argparse
import bisect
import csv
import getpass
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, time as dtime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable

API_KEY_FIELD = "API_KEY"
API_SECRET_FIELD = "API_SECRET"
API_SESSION_FIELD = "API_SESSION"
ENV_API_KEY = "BREEZE_API_KEY"
ENV_API_SECRET = "BREEZE_API_SECRET"
ENV_API_SESSION = "BREEZE_SESSION_TOKEN"

CANONICAL_DATASET_ROOT = Path("data") / "raw" / "atm-options-data"
CANONICAL_NIFTY_EXPIRY_FILE = Path("data") / "raw" / "nifty-2-year-historical-expiries.md"
CANONICAL_NIFTY_EXPIRY_MARKDOWN = (
    Path("data") / "raw" / "nifty_weekly_expiry_dates_2024-03-22_to_2026-03-21.md"
)
CANONICAL_INDICATOR_DATASET_ROOT = Path("data") / "processed" / "atm-options-indicators-raw-v1"

WINDOW_START = dtime(9, 30)
WINDOW_END = dtime(14, 30)
EXPECTED_MINUTES_PER_DAY = 301
TRADE_DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
CSV_HEADER = ["DateTime", "Open", "High", "Low", "Close", "Strike"]
SUMMARY_HEADER = [
    "Date",
    "Status",
    "Expiry",
    "ExpectedMinutes",
    "IndexRows",
    "CallRows",
    "PutRows",
    "MissingIndexMinutes",
    "MissingCallMinutes",
    "MissingPutMinutes",
    "UniqueStrikes",
    "Notes",
]
IST = timezone(timedelta(hours=5, minutes=30), "IST")


@dataclass(slots=True, frozen=True)
class IndexConfig:
    name: str
    index_stock_code: str
    index_exchange: str
    index_product_type: str
    option_stock_code: str
    option_exchange: str
    option_product_type: str
    strike_diff: int
    default_expiry_file: str


DEFAULT_INDEX_NAME = "NIFTY"
INDEX_CONFIGS = {
    "NIFTY": IndexConfig(
        name="NIFTY",
        index_stock_code="NIFTY",
        index_exchange="NSE",
        index_product_type="cash",
        option_stock_code="NIFTY",
        option_exchange="NFO",
        option_product_type="options",
        strike_diff=50,
        default_expiry_file=str(CANONICAL_NIFTY_EXPIRY_FILE),
    ),
    "SENSEX": IndexConfig(
        name="SENSEX",
        index_stock_code="BSESEN",
        index_exchange="BSE",
        index_product_type="cash",
        option_stock_code="BSESEN",
        option_exchange="BFO",
        option_product_type="options",
        strike_diff=100,
        default_expiry_file="sensex-2-year-historical-expiries.md",
    ),
}
DEFAULT_STRIKE_DIFF = INDEX_CONFIGS[DEFAULT_INDEX_NAME].strike_diff


@dataclass(slots=True)
class ApiCredentials:
    api_key: str
    api_secret: str


@dataclass(slots=True)
class DayRunSummary:
    trade_date: date
    status: str
    expiry: str
    expected_minutes: int
    index_rows: int
    call_rows: int
    put_rows: int
    missing_index_minutes: int
    missing_call_minutes: int
    missing_put_minutes: int
    unique_strikes: str
    notes: str


def warn(message: str) -> None:
    print(f"[WARN] {message}", file=sys.stderr)


def normalize_index_name(value: str) -> str:
    normalized = str(value).strip().upper()
    if normalized in INDEX_CONFIGS:
        return normalized
    supported = ", ".join(sorted(INDEX_CONFIGS))
    raise ValueError(f"Unsupported index {value!r}. Supported values: {supported}.")


def get_index_config(index_name: str) -> IndexConfig:
    return INDEX_CONFIGS[normalize_index_name(index_name)]


def get_index_aliases(index_name: str) -> set[str]:
    config = get_index_config(index_name)
    return {
        config.name.upper(),
        config.index_stock_code.upper(),
        config.option_stock_code.upper(),
    }


def parse_cli_datetime(value: str) -> datetime:
    value = str(value).strip()
    for fmt in ("%d-%m-%Y %H:%M", "%d-%m-%Y-%H:%M"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    raise ValueError(
        f"Unsupported datetime format: {value!r}. "
        "Use DD-MM-YYYY HH:MM or DD-MM-YYYY-HH:MM."
    )


def parse_breeze_datetime(value: object) -> datetime | None:
    if value is None:
        return None
    text = str(value).strip()
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%d-%b-%Y %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S.%fZ",
        "%Y-%m-%dT%H:%M:%SZ",
    ):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def format_breeze_v2_datetime(dt_local: datetime) -> str:
    # HistoricalChartsv2 behaves more reliably when we send exchange-local
    # timestamps directly instead of UTC-converted values. Using UTC caused
    # responses to stop around 10:00 for a 15:30 IST request window.
    return dt_local.replace(tzinfo=None).strftime("%Y-%m-%d %H:%M:%S")


def floor_to_minute(dt: datetime) -> datetime:
    return dt.replace(second=0, microsecond=0)


def iter_weekdays_inclusive(start_dt: datetime, end_dt: datetime) -> list[date]:
    if start_dt > end_dt:
        raise ValueError("'from' datetime must be before or equal to 'to' datetime.")
    current = start_dt.date()
    last = end_dt.date()
    days: list[date] = []
    while current <= last:
        if current.weekday() < 5:
            days.append(current)
        current += timedelta(days=1)
    return days


def expected_minutes_for_day(trade_date: date) -> list[datetime]:
    current = datetime.combine(trade_date, WINDOW_START)
    end = datetime.combine(trade_date, WINDOW_END)
    minutes: list[datetime] = []
    while current <= end:
        minutes.append(current)
        current += timedelta(minutes=1)
    return minutes


def is_trade_date_dir(path: Path) -> bool:
    return path.is_dir() and TRADE_DATE_DIR_RE.fullmatch(path.name) is not None


def iter_trade_date_dirs(root: Path) -> list[Path]:
    folders = sorted(path for path in root.iterdir() if is_trade_date_dir(path))
    if not folders:
        raise ValueError(f"No YYYY-MM-DD trading-date folders found under {root}")
    return folders


def resolve_previous_trade_date(trade_date: date, trade_dates: Iterable[date]) -> date:
    ordered = sorted(set(trade_dates))
    index = bisect.bisect_left(ordered, trade_date)
    if index <= 0:
        raise ValueError(f"No previous trade date exists before {trade_date.isoformat()}.")
    return ordered[index - 1]


def calculate_atm_strike(price: float, strike_diff: int = DEFAULT_STRIKE_DIFF) -> int:
    return int((price / strike_diff) + 0.5) * strike_diff


def _read_env_value(name: str) -> str:
    return os.getenv(name, "").strip()


def load_api_credentials(path: Path) -> ApiCredentials:
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        values[key.strip().upper()] = value.strip()

    api_key = values.get(API_KEY_FIELD, "")
    api_secret = values.get(API_SECRET_FIELD, "")
    if not api_key or not api_secret:
        raise ValueError(
            f"{path} must define {API_KEY_FIELD} and {API_SECRET_FIELD} as 'KEY: value' lines."
        )
    if values.get(API_SESSION_FIELD):
        warn(
            f"{path.name} contains {API_SESSION_FIELD}; it will be ignored because the session "
            "token must be provided fresh at runtime."
        )
    return ApiCredentials(api_key=api_key, api_secret=api_secret)


def resolve_api_credentials(
    *,
    api_key: str | None = None,
    api_secret: str | None = None,
    credentials_file: Path | None = None,
) -> ApiCredentials:
    explicit_key = str(api_key or "").strip()
    explicit_secret = str(api_secret or "").strip()
    if explicit_key or explicit_secret:
        if not explicit_key or not explicit_secret:
            raise ValueError("Both --api-key and --api-secret are required when either is provided.")
        return ApiCredentials(api_key=explicit_key, api_secret=explicit_secret)

    env_key = _read_env_value(ENV_API_KEY)
    env_secret = _read_env_value(ENV_API_SECRET)
    if env_key or env_secret:
        if not env_key or not env_secret:
            raise ValueError(
                f"Both {ENV_API_KEY} and {ENV_API_SECRET} must be set when using environment credentials."
            )
        return ApiCredentials(api_key=env_key, api_secret=env_secret)

    if credentials_file is None:
        raise ValueError(
            "API credentials are required. Provide --api-key and --api-secret, set "
            f"{ENV_API_KEY}/{ENV_API_SECRET}, or use --credentials-file."
        )
    return load_api_credentials(credentials_file)


def resolve_expiry_file_path(expiry_file: Path | None, index_name: str) -> Path:
    if expiry_file is not None:
        return expiry_file
    config = get_index_config(index_name)
    return Path(config.default_expiry_file)


def load_expiry_calendar(path: Path, *, index_name: str | None = None) -> list[date]:
    text = path.read_text(encoding="utf-8").strip()
    expiries: list[date] = []

    lines = [line for line in text.splitlines() if line.strip()]
    reader = csv.DictReader(lines)
    fieldnames = reader.fieldnames or []
    date_column = next((name for name in ("Date", "ExpiryDate") if name in fieldnames), None)
    if date_column is not None:
        index_column = next((name for name in ("Index", "Symbol", "Underlying") if name in fieldnames), None)
        expected_aliases = get_index_aliases(index_name) if index_name else None
        for row in reader:
            if expected_aliases and index_column:
                row_index = str(row.get(index_column) or "").strip().upper()
                if row_index not in expected_aliases:
                    continue
            value = (row.get(date_column) or "").strip()
            if value:
                expiries.append(datetime.strptime(value, "%Y-%m-%d").date())

    if not expiries:
        markdown_matches = re.findall(r"\|\s*\d+\s*\|\s*(\d{4}-\d{2}-\d{2})\s*\|", text)
        expiries.extend(datetime.strptime(value, "%Y-%m-%d").date() for value in markdown_matches)

    expiries = sorted(set(expiries))
    if not expiries:
        if index_name:
            raise ValueError(f"No expiry dates were found in {path} for index {normalize_index_name(index_name)}.")
        raise ValueError(f"No expiry dates were found in {path}.")
    return expiries


def resolve_expiry_for_trade_date(trade_date: date, expiries: Iterable[date]) -> str:
    for expiry in expiries:
        if expiry >= trade_date:
            # HistoricalChartsv2 expects ISO-style dates like 2025-03-04.
            return expiry.isoformat()
    raise ValueError(f"No expiry configured on or after trade date {trade_date.isoformat()}.")


def normalize_option_strike(value: object) -> int | None:
    if value is None:
        return None
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError):
        return None


def sort_and_deduplicate_rows(rows: Iterable[dict]) -> list[dict]:
    by_minute: dict[datetime, dict] = {}
    for row in rows:
        dt = parse_breeze_datetime(row.get("datetime"))
        if dt is None:
            continue
        by_minute[floor_to_minute(dt)] = row
    return [row for _, row in sorted(by_minute.items())]


def filter_rows_to_trade_window(rows: Iterable[dict], trade_date: date) -> list[dict]:
    filtered: list[dict] = []
    for row in rows:
        dt = parse_breeze_datetime(row.get("datetime"))
        if dt is None:
            continue
        if dt.date() != trade_date:
            continue
        if WINDOW_START <= dt.time().replace(second=0, microsecond=0) <= WINDOW_END:
            filtered.append(row)
    return filtered


def filter_rows_to_datetime_window(
    rows: Iterable[dict],
    start_dt: datetime,
    end_dt: datetime,
) -> list[dict]:
    if start_dt > end_dt:
        raise ValueError("start_dt must be before or equal to end_dt.")
    filtered: list[dict] = []
    for row in rows:
        dt = parse_breeze_datetime(row.get("datetime"))
        if dt is None:
            continue
        minute_key = floor_to_minute(dt)
        if start_dt <= minute_key <= end_dt:
            filtered.append(row)
    return filtered


def filter_option_contract_rows(rows: Iterable[dict], expected_right: str, expected_strike: int) -> list[dict]:
    filtered: list[dict] = []
    expected_right = expected_right.lower()
    for row in rows:
        row_right = str(row.get("right", "")).strip().lower()
        row_strike = normalize_option_strike(row.get("strike_price") or row.get("strike"))
        if row_right != expected_right:
            continue
        if row_strike != expected_strike:
            continue
        filtered.append(row)
    return filtered


def clean_index_rows(rows: Iterable[dict], trade_date: date) -> list[dict]:
    return filter_rows_to_trade_window(sort_and_deduplicate_rows(rows), trade_date)


def clean_option_rows(
    rows: Iterable[dict],
    trade_date: date,
    expected_right: str,
    expected_strike: int,
) -> list[dict]:
    # Contract filtering happens before dedupe so a wrong contract never overwrites
    # the correct candle for the same minute.
    contract_rows = filter_option_contract_rows(rows, expected_right, expected_strike)
    return filter_rows_to_trade_window(sort_and_deduplicate_rows(contract_rows), trade_date)


def clean_index_window_rows(
    rows: Iterable[dict],
    start_dt: datetime,
    end_dt: datetime,
) -> list[dict]:
    return filter_rows_to_datetime_window(sort_and_deduplicate_rows(rows), start_dt, end_dt)


def clean_option_window_rows(
    rows: Iterable[dict],
    start_dt: datetime,
    end_dt: datetime,
    expected_right: str,
    expected_strike: int,
) -> list[dict]:
    contract_rows = filter_option_contract_rows(rows, expected_right, expected_strike)
    return filter_rows_to_datetime_window(sort_and_deduplicate_rows(contract_rows), start_dt, end_dt)


def build_atm_minute_map(index_rows: Iterable[dict], *, strike_diff: int = DEFAULT_STRIKE_DIFF) -> dict[datetime, int]:
    strike_map: dict[datetime, int] = {}
    for row in index_rows:
        dt = parse_breeze_datetime(row.get("datetime"))
        if dt is None:
            continue
        try:
            close_price = float(row["close"])
        except (KeyError, TypeError, ValueError):
            continue
        strike_map[floor_to_minute(dt)] = calculate_atm_strike(close_price, strike_diff)
    return strike_map


def select_atm_option_rows(rows: Iterable[dict], strike_map: dict[datetime, int]) -> list[dict]:
    by_minute: dict[datetime, dict] = {}
    for row in rows:
        dt = parse_breeze_datetime(row.get("datetime"))
        if dt is None:
            continue
        minute_key = floor_to_minute(dt)
        expected_strike = strike_map.get(minute_key)
        if expected_strike is None:
            continue
        row_strike = normalize_option_strike(row.get("strike_price") or row.get("strike"))
        if row_strike != expected_strike:
            continue
        by_minute[minute_key] = row
    return [row for _, row in sorted(by_minute.items())]


def read_session_token(explicit_token: str | None) -> str:
    token = explicit_token.strip() if explicit_token else ""
    if token:
        return token
    env_token = _read_env_value(ENV_API_SESSION)
    if env_token:
        return env_token
    token = getpass.getpass("Enter Breeze session token: ").strip()
    if not token:
        raise ValueError("A Breeze session token is required for every run.")
    return token


def make_breeze_client(api_key: str, api_secret: str, session_token: str):
    try:
        from breeze_connect import BreezeConnect
    except ImportError as exc:
        raise RuntimeError(
            "breeze-connect is not installed. Install it with 'pip install -r requirements.txt'."
        ) from exc

    client = BreezeConnect(api_key=api_key)
    client.generate_session(api_secret=api_secret, session_token=session_token)
    return client


def call_breeze_with_retry(
    request_fn: Callable[[], dict],
    *,
    max_attempts: int = 3,
    spacing_seconds: float = 1.05,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict:
    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        if spacing_seconds > 0:
            sleep_fn(spacing_seconds)
        try:
            response = request_fn()
            if isinstance(response, dict) and response.get("Status") == 200:
                return response
            last_error = RuntimeError(
                f"Breeze response failed with Status={getattr(response, 'get', lambda *_: None)('Status')} "
                f"Error={getattr(response, 'get', lambda *_: None)('Error')}"
            )
        except Exception as exc:
            last_error = exc
        if attempt < max_attempts:
            backoff = (0.25 * (2 ** (attempt - 1))) + random.uniform(0, 0.15)
            if backoff > 0:
                sleep_fn(backoff)
    raise RuntimeError(f"Breeze request failed after {max_attempts} attempts: {last_error}")


def fetch_index_day_rows(
    client,
    trade_date: date,
    *,
    config: IndexConfig,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[dict]:
    from_dt = datetime.combine(trade_date, dtime(9, 15), tzinfo=IST)
    to_dt = datetime.combine(trade_date, dtime(15, 30), tzinfo=IST)
    return fetch_index_rows_for_window(client, from_dt, to_dt, config=config, sleep_fn=sleep_fn)


def fetch_index_rows_for_window(
    client,
    from_dt: datetime,
    to_dt: datetime,
    *,
    config: IndexConfig,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[dict]:
    response = call_breeze_with_retry(
        lambda: client.get_historical_data_v2(
            interval="1minute",
            from_date=format_breeze_v2_datetime(from_dt),
            to_date=format_breeze_v2_datetime(to_dt),
            stock_code=config.index_stock_code,
            exchange_code=config.index_exchange,
            product_type=config.index_product_type,
        ),
        sleep_fn=sleep_fn,
    )
    return list(response.get("Success", []))


def fetch_option_day_rows(
    client,
    trade_date: date,
    expiry: str,
    right: str,
    strike: int,
    *,
    config: IndexConfig,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[dict]:
    from_dt = datetime.combine(trade_date, dtime(9, 15), tzinfo=IST)
    to_dt = datetime.combine(trade_date, dtime(15, 30), tzinfo=IST)
    return fetch_option_rows_for_window(
        client,
        from_dt,
        to_dt,
        expiry,
        right,
        strike,
        config=config,
        sleep_fn=sleep_fn,
    )


def fetch_option_rows_for_window(
    client,
    from_dt: datetime,
    to_dt: datetime,
    expiry: str,
    right: str,
    strike: int,
    *,
    config: IndexConfig,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[dict]:
    request_context = (
        f"from_dt={format_breeze_v2_datetime(from_dt)} to_dt={format_breeze_v2_datetime(to_dt)} "
        f"expiry={expiry} right={right} strike={strike}"
    )
    response = call_breeze_with_retry(
        lambda: client.get_historical_data_v2(
            interval="1minute",
            from_date=format_breeze_v2_datetime(from_dt),
            to_date=format_breeze_v2_datetime(to_dt),
            stock_code=config.option_stock_code,
            exchange_code=config.option_exchange,
            product_type=config.option_product_type,
            expiry_date=expiry,
            right=right,
            strike_price=str(strike),
        ),
        sleep_fn=sleep_fn,
    )
    if response.get("Status") != 200:
        raise RuntimeError(f"Unexpected Breeze option response for {request_context}: {response}")
    return list(response.get("Success", []))


def resolve_output_dataset_root(output_root: Path, *, index_name: str, output_layout: str) -> Path:
    if output_layout == "flat":
        return output_root
    return output_root / index_name


def ensure_day_folder(output_root: Path, trade_date: date, *, index_name: str, output_layout: str) -> Path:
    folder = resolve_output_dataset_root(output_root, index_name=index_name, output_layout=output_layout) / trade_date.isoformat()
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def format_ohlc(value: object) -> str:
    return f"{float(value):.2f}"


def write_index_csv(filepath: Path, rows: Iterable[dict]) -> int:
    written = 0
    with filepath.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["DateTime", "Open", "High", "Low", "Close"])
        for row in rows:
            dt = parse_breeze_datetime(row.get("datetime"))
            if dt is None:
                continue
            writer.writerow(
                [
                    floor_to_minute(dt).strftime("%Y-%m-%d %H:%M"),
                    format_ohlc(row["open"]),
                    format_ohlc(row["high"]),
                    format_ohlc(row["low"]),
                    format_ohlc(row["close"]),
                ]
            )
            written += 1
    return written


def write_option_csv(filepath: Path, rows: Iterable[dict], strike_map: dict[datetime, int]) -> int:
    written = 0
    with filepath.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_HEADER)
        for row in rows:
            dt = parse_breeze_datetime(row.get("datetime"))
            if dt is None:
                continue
            minute_key = floor_to_minute(dt)
            strike = strike_map.get(minute_key)
            if strike is None:
                continue
            writer.writerow(
                [
                    minute_key.strftime("%Y-%m-%d %H:%M"),
                    format_ohlc(row["open"]),
                    format_ohlc(row["high"]),
                    format_ohlc(row["low"]),
                    format_ohlc(row["close"]),
                    int(strike),
                ]
            )
            written += 1
    return written


def write_run_summary(summary_path: Path, summaries: Iterable[DayRunSummary]) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(SUMMARY_HEADER)
        for item in summaries:
            writer.writerow(
                [
                    item.trade_date.isoformat(),
                    item.status,
                    item.expiry,
                    item.expected_minutes,
                    item.index_rows,
                    item.call_rows,
                    item.put_rows,
                    item.missing_index_minutes,
                    item.missing_call_minutes,
                    item.missing_put_minutes,
                    item.unique_strikes,
                    item.notes,
                ]
            )


def build_day_summary(
    *,
    trade_date: date,
    expiry: str,
    index_rows: list[dict],
    call_rows: list[dict],
    put_rows: list[dict],
    strike_map: dict[datetime, int],
    notes: str,
) -> DayRunSummary:
    return DayRunSummary(
        trade_date=trade_date,
        status="complete"
        if len(index_rows) == EXPECTED_MINUTES_PER_DAY
        and len(call_rows) == EXPECTED_MINUTES_PER_DAY
        and len(put_rows) == EXPECTED_MINUTES_PER_DAY
        else "partial",
        expiry=expiry,
        expected_minutes=EXPECTED_MINUTES_PER_DAY,
        index_rows=len(index_rows),
        call_rows=len(call_rows),
        put_rows=len(put_rows),
        missing_index_minutes=EXPECTED_MINUTES_PER_DAY - len(index_rows),
        missing_call_minutes=EXPECTED_MINUTES_PER_DAY - len(call_rows),
        missing_put_minutes=EXPECTED_MINUTES_PER_DAY - len(put_rows),
        unique_strikes="|".join(str(value) for value in sorted(set(strike_map.values()))),
        notes=notes,
    )


def run_pipeline(
    *,
    from_input: str,
    to_input: str,
    credentials_file: Path | None,
    expiry_file: Path | None,
    output_root: Path,
    index_name: str = DEFAULT_INDEX_NAME,
    output_layout: str = "flat",
    api_key: str | None = None,
    api_secret: str | None = None,
    session_token: str | None = None,
    client=None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[DayRunSummary]:
    start_dt = parse_cli_datetime(from_input)
    end_dt = parse_cli_datetime(to_input)
    days = iter_weekdays_inclusive(start_dt, end_dt)

    config = get_index_config(index_name)
    expiry_path = resolve_expiry_file_path(expiry_file, config.name)
    expiries = load_expiry_calendar(expiry_path, index_name=config.name)
    if client is None:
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

    summaries: list[DayRunSummary] = []

    for trade_day in days:
        expiry = resolve_expiry_for_trade_date(trade_day, expiries)
        print(f"[DAY] {trade_day.isoformat()} expiry={expiry}")

        raw_index_rows = fetch_index_day_rows(client, trade_day, config=config, sleep_fn=sleep_fn)
        index_rows = clean_index_rows(raw_index_rows, trade_day)
        if not index_rows:
            notes = "No index data returned after manual cleanup."
            warn(f"{trade_day.isoformat()} skipped: {notes}")
            summaries.append(
                DayRunSummary(
                    trade_date=trade_day,
                    status="skipped-no-index",
                    expiry=expiry,
                    expected_minutes=EXPECTED_MINUTES_PER_DAY,
                    index_rows=0,
                    call_rows=0,
                    put_rows=0,
                    missing_index_minutes=EXPECTED_MINUTES_PER_DAY,
                    missing_call_minutes=EXPECTED_MINUTES_PER_DAY,
                    missing_put_minutes=EXPECTED_MINUTES_PER_DAY,
                    unique_strikes="",
                    notes=notes,
                )
            )
            continue

        strike_map = build_atm_minute_map(index_rows, strike_diff=config.strike_diff)
        unique_strikes = sorted(set(strike_map.values()))

        all_call_rows: list[dict] = []
        all_put_rows: list[dict] = []
        for strike in unique_strikes:
            raw_call = fetch_option_day_rows(
                client,
                trade_day,
                expiry,
                "call",
                strike,
                config=config,
                sleep_fn=sleep_fn,
            )
            all_call_rows.extend(clean_option_rows(raw_call, trade_day, "call", strike))

            raw_put = fetch_option_day_rows(
                client,
                trade_day,
                expiry,
                "put",
                strike,
                config=config,
                sleep_fn=sleep_fn,
            )
            all_put_rows.extend(clean_option_rows(raw_put, trade_day, "put", strike))

        final_call_rows = select_atm_option_rows(all_call_rows, strike_map)
        final_put_rows = select_atm_option_rows(all_put_rows, strike_map)

        folder = ensure_day_folder(output_root, trade_day, index_name=config.name, output_layout=output_layout)
        call_count = write_option_csv(folder / "ATM_CALL.csv", final_call_rows, strike_map)
        put_count = write_option_csv(folder / "ATM_PUT.csv", final_put_rows, strike_map)

        notes_parts: list[str] = [f"manual_cleanup_applied=1", f"unique_strikes={len(unique_strikes)}"]
        if call_count < EXPECTED_MINUTES_PER_DAY:
            notes_parts.append(f"missing_call_minutes={EXPECTED_MINUTES_PER_DAY - call_count}")
        if put_count < EXPECTED_MINUTES_PER_DAY:
            notes_parts.append(f"missing_put_minutes={EXPECTED_MINUTES_PER_DAY - put_count}")
        if len(index_rows) < EXPECTED_MINUTES_PER_DAY:
            notes_parts.append(f"missing_index_minutes={EXPECTED_MINUTES_PER_DAY - len(index_rows)}")

        summaries.append(
            build_day_summary(
                trade_date=trade_day,
                expiry=expiry,
                index_rows=index_rows,
                call_rows=final_call_rows,
                put_rows=final_put_rows,
                strike_map=strike_map,
                notes=";".join(notes_parts),
            )
        )

    summary_root = resolve_output_dataset_root(output_root, index_name=config.name, output_layout=output_layout)
    write_run_summary(summary_root / "_run_summary.csv", summaries)
    return summaries


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fetch ATM call/put 1-minute historical data for NIFTY or SENSEX.")
    parser.add_argument("--from", dest="from_input", required=True, help="DD-MM-YYYY HH:MM or DD-MM-YYYY-HH:MM")
    parser.add_argument("--to", dest="to_input", required=True, help="DD-MM-YYYY HH:MM or DD-MM-YYYY-HH:MM")
    parser.add_argument(
        "--index",
        default=DEFAULT_INDEX_NAME,
        type=str.upper,
        choices=sorted(INDEX_CONFIGS),
        help="Underlying index to fetch.",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help=f"Runtime Breeze API key. Takes precedence over {ENV_API_KEY} and --credentials-file.",
    )
    parser.add_argument(
        "--api-secret",
        default=None,
        help=f"Runtime Breeze API secret. Takes precedence over {ENV_API_SECRET} and --credentials-file.",
    )
    parser.add_argument(
        "--credentials-file",
        default="api-credentials.md",
        help="Path to the API credentials markdown file.",
    )
    parser.add_argument(
        "--expiry-file",
        default=None,
        help="Optional expiry calendar file. If omitted, the default file for the selected index is used.",
    )
    parser.add_argument(
        "--output-root",
        default=str(CANONICAL_DATASET_ROOT),
        help="Base output directory for per-day CSV folders and the run summary.",
    )
    parser.add_argument(
        "--output-layout",
        choices=("flat", "nested"),
        default="flat",
        help="Use 'flat' for YYYY-MM-DD folders directly under --output-root, or 'nested' for --output-root/<INDEX>/YYYY-MM-DD.",
    )
    parser.add_argument(
        "--session-token",
        default=None,
        help=f"Runtime Breeze session token. Takes precedence over {ENV_API_SESSION}; otherwise you will be prompted securely.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    config = get_index_config(args.index)
    summaries = run_pipeline(
        from_input=args.from_input,
        to_input=args.to_input,
        credentials_file=Path(args.credentials_file) if args.credentials_file else None,
        expiry_file=Path(args.expiry_file) if args.expiry_file else None,
        output_root=Path(args.output_root),
        index_name=config.name,
        output_layout=args.output_layout,
        api_key=args.api_key,
        api_secret=args.api_secret,
        session_token=args.session_token,
    )
    processed = sum(1 for item in summaries if item.status != "skipped-no-index")
    print(
        f"[DONE] Processed {processed} trading day(s). "
        f"Summary written to "
        f"{resolve_output_dataset_root(Path(args.output_root), index_name=config.name, output_layout=args.output_layout) / '_run_summary.csv'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

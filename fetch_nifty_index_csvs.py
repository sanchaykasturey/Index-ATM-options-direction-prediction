from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import date, datetime
from pathlib import Path

from nifty_atm_pipeline import (
    EXPECTED_MINUTES_PER_DAY,
    clean_index_rows,
    fetch_index_day_rows,
    format_ohlc,
    get_index_config,
    load_api_credentials,
    make_breeze_client,
    read_session_token,
)


INDEX_CSV_HEADER = ["DateTime", "Open", "High", "Low", "Close"]


def iter_trade_date_folders(root: Path) -> list[Path]:
    folders = sorted(path for path in root.iterdir() if path.is_dir())
    if not folders:
        raise ValueError(f"No date folders found under {root}")
    return folders


def write_index_csv(filepath: Path, rows: list[dict]) -> int:
    written = 0
    with filepath.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(INDEX_CSV_HEADER)
        for row in rows:
            dt = datetime.strptime(str(row["datetime"]).strip(), "%Y-%m-%d %H:%M:%S")
            writer.writerow(
                [
                    dt.strftime("%Y-%m-%d %H:%M"),
                    format_ohlc(row["open"]),
                    format_ohlc(row["high"]),
                    format_ohlc(row["low"]),
                    format_ohlc(row["close"]),
                ]
            )
            written += 1
    return written


def run(
    *,
    dataset_root: Path,
    credentials_file: Path,
    session_token: str | None,
    sleep_seconds: float,
) -> int:
    config = get_index_config("NIFTY")
    credentials = load_api_credentials(credentials_file)
    runtime_session = read_session_token(session_token)
    client = make_breeze_client(
        api_key=credentials.api_key,
        api_secret=credentials.api_secret,
        session_token=runtime_session,
    )

    folders = iter_trade_date_folders(dataset_root)
    partial_days: list[str] = []

    print(f"Found {len(folders)} NIFTY date folders under {dataset_root}")
    for index, folder in enumerate(folders, start=1):
        trade_day = date.fromisoformat(folder.name)
        print(f"[{index}/{len(folders)}] Fetching NIFTY index for {trade_day.isoformat()}...")
        raw_rows = fetch_index_day_rows(client, trade_day, config=config, sleep_fn=time.sleep)
        cleaned_rows = clean_index_rows(raw_rows, trade_day)
        written = write_index_csv(folder / "NIFTY.csv", cleaned_rows)
        if written != EXPECTED_MINUTES_PER_DAY:
            partial_days.append(f"{trade_day.isoformat()}:{written}")
            print(
                f"[WARN] {trade_day.isoformat()} wrote {written} rows, "
                f"expected {EXPECTED_MINUTES_PER_DAY}"
            )
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)

    print(f"Completed writing NIFTY.csv for {len(folders)} folders.")
    if partial_days:
        print("Partial days:")
        for item in partial_days:
            print(f"  {item}")
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fetch and write NIFTY index OHLC CSVs for existing date folders.")
    parser.add_argument(
        "--dataset-root",
        default="2-year-data-fetched/NIFTY",
        help="Folder containing YYYY-MM-DD trading-date subfolders.",
    )
    parser.add_argument(
        "--credentials-file",
        default="api-credentials.md",
        help="Path to API credentials markdown file.",
    )
    parser.add_argument(
        "--session-token",
        default=None,
        help="Runtime Breeze session token. If omitted, you will be prompted securely.",
    )
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=0.0,
        help="Optional extra delay after each day write.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run(
        dataset_root=Path(args.dataset_root),
        credentials_file=Path(args.credentials_file),
        session_token=args.session_token,
        sleep_seconds=args.sleep_seconds,
    )


if __name__ == "__main__":
    raise SystemExit(main())

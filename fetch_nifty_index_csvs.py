from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import date, datetime
from pathlib import Path

from nifty_atm_pipeline import (
    CANONICAL_DATASET_ROOT,
    EXPECTED_MINUTES_PER_DAY,
    clean_index_rows,
    fetch_index_day_rows,
    get_index_config,
    make_breeze_client,
    read_session_token,
    resolve_api_credentials,
    write_index_csv,
)


def iter_trade_date_folders(root: Path) -> list[Path]:
    folders = sorted(path for path in root.iterdir() if path.is_dir())
    if not folders:
        raise ValueError(f"No date folders found under {root}")
    return folders

def run(
    *,
    dataset_root: Path,
    credentials_file: Path | None,
    api_key: str | None,
    api_secret: str | None,
    session_token: str | None,
    sleep_seconds: float,
) -> int:
    config = get_index_config("NIFTY")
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
        default=str(CANONICAL_DATASET_ROOT),
        help="Folder containing YYYY-MM-DD trading-date subfolders.",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Runtime Breeze API key. Takes precedence over environment variables and --credentials-file.",
    )
    parser.add_argument(
        "--api-secret",
        default=None,
        help="Runtime Breeze API secret. Takes precedence over environment variables and --credentials-file.",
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
        credentials_file=Path(args.credentials_file) if args.credentials_file else None,
        api_key=args.api_key,
        api_secret=args.api_secret,
        session_token=args.session_token,
        sleep_seconds=args.sleep_seconds,
    )


if __name__ == "__main__":
    raise SystemExit(main())

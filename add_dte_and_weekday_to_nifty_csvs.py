"""Add DTE and weekday columns to NIFTY ATM option CSV files."""

from __future__ import annotations

import argparse
import csv
from datetime import date
from pathlib import Path

from nifty_atm_pipeline import (
    CANONICAL_DATASET_ROOT,
    CANONICAL_NIFTY_EXPIRY_FILE,
    iter_trade_date_dirs,
    load_expiry_calendar,
)

BASE_DIR = CANONICAL_DATASET_ROOT
EXPIRY_FILE = CANONICAL_NIFTY_EXPIRY_FILE
FILES_TO_UPDATE = ("ATM_CALL.csv", "ATM_PUT.csv")

DATE_COLUMN = "DateTime"
STRIKE_COLUMN = "Strike"
DTE_COLUMN = "DTE"
WEEKDAY_COLUMN = "weekday"


def next_expiry_for(trading_date: date, expiries: list[date]) -> date:
    for expiry in expiries:
        if expiry >= trading_date:
            return expiry
    raise ValueError(f"No expiry found on or after {trading_date.isoformat()}")


def weekday_value(trading_date: date) -> str:
    value = trading_date.weekday() + 1
    if value > 5:
        raise ValueError(
            f"Expected a weekday trading date, got {trading_date.isoformat()} with value {value}"
        )
    return str(value)


def build_target_header(header: list[str]) -> tuple[list[str], int, int]:
    if STRIKE_COLUMN not in header:
        raise ValueError(f"Missing '{STRIKE_COLUMN}' column in header: {header}")

    header_without_new = [col for col in header if col not in {DTE_COLUMN, WEEKDAY_COLUMN}]
    insert_at = header_without_new.index(STRIKE_COLUMN) + 1
    target_header = (
        header_without_new[:insert_at]
        + [DTE_COLUMN, WEEKDAY_COLUMN]
        + header_without_new[insert_at:]
    )

    dte_index = target_header.index(DTE_COLUMN)
    weekday_index = target_header.index(WEEKDAY_COLUMN)
    return target_header, dte_index, weekday_index


def align_row_to_target(
    row: list[str],
    header: list[str],
    target_header: list[str],
    dte: str,
    weekday: str,
) -> list[str]:
    row_map = {column: row[idx] if idx < len(row) else "" for idx, column in enumerate(header)}
    row_map[DTE_COLUMN] = dte
    row_map[WEEKDAY_COLUMN] = weekday
    return [row_map.get(column, "") for column in target_header]


def update_csv_file(file_path: Path, dte: str, weekday: str) -> dict[str, object]:
    with file_path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))

    if not rows:
        raise ValueError(f"CSV is empty: {file_path}")

    header = rows[0]
    if DATE_COLUMN not in header:
        raise ValueError(f"Missing '{DATE_COLUMN}' column in header: {header}")

    target_header, _, _ = build_target_header(header)
    updated_rows = [target_header]
    for row in rows[1:]:
        updated_rows.append(align_row_to_target(row, header, target_header, dte, weekday))

    with file_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerows(updated_rows)

    return {
        "file": str(file_path),
        "rows": len(rows) - 1,
        "columns_before": len(header),
        "columns_after": len(target_header),
    }


def update_day_folder(date_dir: Path, expiries: list[date]) -> dict[str, int]:
    trading_date = date.fromisoformat(date_dir.name)
    expiry = next_expiry_for(trading_date, expiries)
    dte = str((expiry - trading_date).days)
    weekday = weekday_value(trading_date)

    files_updated = 0
    row_total = 0
    for file_name in FILES_TO_UPDATE:
        file_path = date_dir / file_name
        if not file_path.exists():
            raise FileNotFoundError(f"Missing expected file: {file_path}")

        stats = update_csv_file(file_path, dte, weekday)
        files_updated += 1
        row_total += int(stats["rows"])

    return {"files_updated": files_updated, "row_total": row_total}


def run(*, dataset_root: Path, expiry_file: Path) -> None:
    expiries = load_expiry_calendar(expiry_file, index_name="NIFTY")
    date_dirs = iter_trade_date_dirs(dataset_root)

    files_updated = 0
    row_total = 0

    print(f"Loaded {len(expiries)} expiry dates from {expiry_file}")
    print(f"Processing {len(date_dirs)} trading-date folders in {dataset_root}")

    for date_dir in date_dirs:
        stats = update_day_folder(date_dir, expiries)
        files_updated += stats["files_updated"]
        row_total += stats["row_total"]

    print(f"Updated {files_updated} files and {row_total} data rows.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Add or refresh DTE and weekday columns for NIFTY ATM option CSVs.")
    parser.add_argument(
        "--dataset-root",
        default=str(BASE_DIR),
        help="Folder containing YYYY-MM-DD trading-date subfolders.",
    )
    parser.add_argument(
        "--expiry-file",
        default=str(EXPIRY_FILE),
        help="Canonical expiry calendar file used to compute DTE.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run(dataset_root=Path(args.dataset_root), expiry_file=Path(args.expiry_file))


if __name__ == "__main__":
    main()

"""
Add DTE and weekday columns to NIFTY ATM option CSV files.

`DTE` is calculated as the number of calendar days between the folder date and
the next actual expiry date listed in the markdown source.

`weekday` maps the trading date to:
Monday=1, Tuesday=2, Wednesday=3, Thursday=4, Friday=5
"""

from __future__ import annotations

import csv
import re
from datetime import date
from pathlib import Path


BASE_DIR = Path("2-year-data-fetched/NIFTY")
EXPIRY_MARKDOWN = Path("nifty_weekly_expiry_dates_2024-03-22_to_2026-03-21.md")
FILES_TO_UPDATE = ("ATM_CALL.csv", "ATM_PUT.csv")

DATE_COLUMN = "DateTime"
STRIKE_COLUMN = "Strike"
DTE_COLUMN = "DTE"
WEEKDAY_COLUMN = "weekday"


def load_actual_expiries(markdown_path: Path) -> list[date]:
    text = markdown_path.read_text(encoding="utf-8")
    expiries = [
        date.fromisoformat(match.group(1))
        for match in re.finditer(r"\|\s*\d+\s*\|\s*(\d{4}-\d{2}-\d{2})\s*\|", text)
    ]
    if not expiries:
        raise ValueError(f"No expiry dates found in {markdown_path}")
    return expiries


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

    strike_index = header.index(STRIKE_COLUMN)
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


def main() -> None:
    expiries = load_actual_expiries(EXPIRY_MARKDOWN)
    date_dirs = sorted(path for path in BASE_DIR.iterdir() if path.is_dir())

    files_updated = 0
    row_total = 0

    print(f"Loaded {len(expiries)} actual expiry dates from {EXPIRY_MARKDOWN}")
    print(f"Processing {len(date_dirs)} trading-date folders in {BASE_DIR}")

    for date_dir in date_dirs:
        trading_date = date.fromisoformat(date_dir.name)
        expiry = next_expiry_for(trading_date, expiries)
        dte = str((expiry - trading_date).days)
        weekday = weekday_value(trading_date)

        for file_name in FILES_TO_UPDATE:
            file_path = date_dir / file_name
            if not file_path.exists():
                raise FileNotFoundError(f"Missing expected file: {file_path}")

            stats = update_csv_file(file_path, dte, weekday)
            files_updated += 1
            row_total += int(stats["rows"])

    print(f"Updated {files_updated} files and {row_total} data rows.")


if __name__ == "__main__":
    main()

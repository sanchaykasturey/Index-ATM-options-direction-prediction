from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from indicator_dataset import (
    CANONICAL_DATASET_ROOT,
    CANONICAL_INDICATOR_DATASET_ROOT,
    load_expiries,
    raw_trade_date_dirs,
    verify_indicator_day,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify the raw-indicator NIFTY ATM dataset against the canonical raw dataset."
    )
    parser.add_argument(
        "--raw-root",
        default=str(CANONICAL_DATASET_ROOT),
        help="Canonical raw dataset root.",
    )
    parser.add_argument(
        "--processed-root",
        default=str(CANONICAL_INDICATOR_DATASET_ROOT),
        help="Processed indicator dataset root.",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional JSON path for the verification report.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    raw_root = Path(args.raw_root)
    processed_root = Path(args.processed_root)
    expiries = load_expiries()

    day_dirs = raw_trade_date_dirs(raw_root)
    issues_by_day: dict[str, list[str]] = {}
    for day_dir in day_dirs:
        issues = verify_indicator_day(day_dir, processed_root / day_dir.name, expiries)
        if issues:
            issues_by_day[day_dir.name] = issues

    report = {
        "generated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "raw_root": str(raw_root),
        "processed_root": str(processed_root),
        "summary": {
            "folders": len(day_dirs),
            "healthy": len(day_dirs) - len(issues_by_day),
            "problem_days": len(issues_by_day),
        },
        "issues_by_day": issues_by_day,
    }

    if args.json_out:
        json_path = Path(args.json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report["summary"], indent=2))
    return 1 if issues_by_day else 0


if __name__ == "__main__":
    raise SystemExit(main())

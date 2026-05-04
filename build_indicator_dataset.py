from __future__ import annotations

import argparse
from pathlib import Path

from indicator_dataset import (
    CANONICAL_DATASET_ROOT,
    CANONICAL_INDICATOR_DATASET_ROOT,
    build_indicator_day,
    raw_trade_date_dirs,
    write_build_summary,
    write_indicator_day,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the raw-indicator NIFTY ATM dataset without altering the canonical raw input."
    )
    parser.add_argument(
        "--input-root",
        default=str(CANONICAL_DATASET_ROOT),
        help="Canonical raw dataset root containing YYYY-MM-DD folders.",
    )
    parser.add_argument(
        "--output-root",
        default=str(CANONICAL_INDICATOR_DATASET_ROOT),
        help="Processed output root for the indicator-ready dataset.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    input_root = Path(args.input_root)
    output_root = Path(args.output_root)

    if input_root.resolve() == output_root.resolve():
        raise ValueError("The indicator output root must be different from the canonical raw input root.")

    day_dirs = raw_trade_date_dirs(input_root)
    summaries = []
    print(f"Building indicator dataset from {input_root} into {output_root}")
    print("EMA and Bollinger source: TP_HLC3 = (High + Low + Close) / 3")

    for index, day_dir in enumerate(day_dirs, start=1):
        enriched_frames, summary = build_indicator_day(day_dir)
        write_indicator_day(output_root / day_dir.name, enriched_frames)
        summaries.append(summary)
        print(
            f"[{index}/{len(day_dirs)}] {day_dir.name}: "
            f"retained {summary.retained_rows} rows, dropped {summary.dropped_rows}, "
            f"{summary.first_retained} -> {summary.last_retained}"
        )

    write_build_summary(output_root, summaries)
    print(
        f"[DONE] Built {len(summaries)} trading-day folders. "
        f"Summary written to {output_root / '_indicator_build_summary.csv'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

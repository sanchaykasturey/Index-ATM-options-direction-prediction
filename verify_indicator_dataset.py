from __future__ import annotations

import argparse
import json
from pathlib import Path

from rolling_atm_indicator_rebuild import (
    CANONICAL_BUFFER_DATASET_ROOT,
    CANONICAL_DATASET_ROOT,
    CANONICAL_INDICATOR_DATASET_ROOT,
    verify_corrected_dataset,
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
        "--sidecar-root",
        default=str(CANONICAL_BUFFER_DATASET_ROOT),
        help="Sidecar root containing cached fixed-contract and buffered NIFTY bars.",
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
    sidecar_root = Path(args.sidecar_root)
    report = verify_corrected_dataset(
        raw_root=raw_root,
        processed_root=processed_root,
        sidecar_root=sidecar_root,
        json_out=Path(args.json_out) if args.json_out else None,
    )

    print(json.dumps(report["summary"], indent=2))
    return 1 if report["issues_by_day"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
from pathlib import Path

from feature_dataset_v2 import (
    CANONICAL_V2_REPAIRED_DATASET_ROOT,
    CANONICAL_V2_SOURCE_DATASET_ROOT,
    build_feature_dataset_v2,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the repaired V2 feature dataset from the frozen V2 source dataset."
    )
    parser.add_argument(
        "--source-root",
        default=str(CANONICAL_V2_SOURCE_DATASET_ROOT),
        help="Frozen V2 source dataset root.",
    )
    parser.add_argument(
        "--output-root",
        default=str(CANONICAL_V2_REPAIRED_DATASET_ROOT),
        help="Output root for the repaired V2 feature dataset.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    result = build_feature_dataset_v2(
        source_root=Path(args.source_root),
        output_root=Path(args.output_root),
    )
    summary = result["summary"]
    print(
        f"[DONE] Built repaired V2 feature dataset with {summary['days']} days, "
        f"{summary['total_rows']} rows at {Path(args.output_root)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

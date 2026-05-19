from __future__ import annotations

import argparse
import json
from pathlib import Path

from feature_dataset_v2 import CANONICAL_FEATURE_V2_DATASET_ROOT
from lorentzian_v2 import freeze_v2_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Freeze the verified V2 fractal feature dataset into a reproducible report."
    )
    parser.add_argument(
        "--dataset-root",
        default=str(CANONICAL_FEATURE_V2_DATASET_ROOT),
        help="Feature dataset root containing YYYY-MM-DD folders and root-level artifacts.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    report = freeze_v2_dataset(Path(args.dataset_root), write_report=True)
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

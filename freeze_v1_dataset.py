from __future__ import annotations

import argparse
import json
from pathlib import Path

from feature_dataset import CANONICAL_FEATURE_DATASET_ROOT
from lorentzian_v1 import freeze_v1_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Freeze the verified V1 state-feature dataset into a reproducible report."
    )
    parser.add_argument(
        "--dataset-root",
        default=str(CANONICAL_FEATURE_DATASET_ROOT),
        help="Feature dataset root containing YYYY-MM-DD folders and root-level artifacts.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    report = freeze_v1_dataset(Path(args.dataset_root), write_report=True)
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

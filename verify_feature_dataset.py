from __future__ import annotations

import argparse
import json
from pathlib import Path

from feature_dataset import (
    CANONICAL_FEATURE_DATASET_ROOT,
    verify_feature_dataset,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify the engineered state-feature dataset."
    )
    parser.add_argument(
        "--output-root",
        default=str(CANONICAL_FEATURE_DATASET_ROOT),
        help="Feature dataset root to verify.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    output_root = Path(args.output_root)
    report = verify_feature_dataset(output_root=output_root)
    print(json.dumps(report["summary"], indent=2))
    return 1 if report["issues"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

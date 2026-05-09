from __future__ import annotations

import argparse
import json
from pathlib import Path

from lorentzian_v1 import verify_training_run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify a Lorentzian V1 training run."
    )
    parser.add_argument(
        "run_root",
        help="Training run folder to verify.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    report = verify_training_run(Path(args.run_root))
    print(json.dumps(report["summary"], indent=2))
    return 1 if report["issues"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

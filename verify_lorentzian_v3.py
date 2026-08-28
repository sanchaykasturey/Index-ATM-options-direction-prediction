from __future__ import annotations

import argparse
import json
from pathlib import Path

from lorentzian_v2 import verify_training_run_v2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify a V3 same-contract training run.")
    parser.add_argument("run_root", help="V3 training run folder to verify.")
    args = parser.parse_args(argv)
    report = verify_training_run_v2(Path(args.run_root))
    print(json.dumps(report["summary"], indent=2))
    return 1 if report["issues"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

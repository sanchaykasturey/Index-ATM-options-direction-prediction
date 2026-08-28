from __future__ import annotations

import json
from pathlib import Path

from feature_dataset_v2 import (
    CANONICAL_FEATURE_V3_CONTRACT_AWARE_DATASET_ROOT,
    verify_feature_dataset_v2,
)


def main() -> int:
    report = verify_feature_dataset_v2(
        CANONICAL_FEATURE_V3_CONTRACT_AWARE_DATASET_ROOT,
        expected_day_count=488,
    )
    print(json.dumps(report["summary"], indent=2))
    return 1 if report["issues"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

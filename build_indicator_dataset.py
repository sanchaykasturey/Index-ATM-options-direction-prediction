from __future__ import annotations

import argparse
from pathlib import Path

from rolling_atm_indicator_rebuild import (
    CANONICAL_BUFFER_DATASET_ROOT,
    CANONICAL_DATASET_ROOT,
    CANONICAL_INDICATOR_DATASET_ROOT,
    rebuild_corrected_indicator_dataset,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the corrected rolling ATM indicator dataset with fixed-contract buffers."
    )
    parser.add_argument(
        "--input-root",
        default=str(CANONICAL_DATASET_ROOT),
        help="Canonical raw dataset root containing YYYY-MM-DD folders.",
    )
    parser.add_argument(
        "--output-root",
        default=str(CANONICAL_INDICATOR_DATASET_ROOT),
        help="Processed output root for the corrected indicator dataset.",
    )
    parser.add_argument(
        "--sidecar-root",
        default=str(CANONICAL_BUFFER_DATASET_ROOT),
        help="Sidecar root for cached fixed-contract and buffered NIFTY bars.",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Runtime Breeze API key. Takes precedence over environment variables and --credentials-file.",
    )
    parser.add_argument(
        "--api-secret",
        default=None,
        help="Runtime Breeze API secret. Takes precedence over environment variables and --credentials-file.",
    )
    parser.add_argument(
        "--credentials-file",
        default="api-credentials.md",
        help="Path to API credentials markdown file.",
    )
    parser.add_argument(
        "--session-token",
        default=None,
        help="Runtime Breeze session token. If omitted, you will be prompted securely.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    sidecar_root = Path(args.sidecar_root)
    report = rebuild_corrected_indicator_dataset(
        input_root=input_root,
        output_root=output_root,
        sidecar_root=sidecar_root,
        credentials_file=Path(args.credentials_file) if args.credentials_file else None,
        api_key=args.api_key,
        api_secret=args.api_secret,
        session_token=args.session_token,
    )
    summary = report["summary"]
    print(
        f"[DONE] Built corrected indicator dataset with {summary['healthy']} healthy trading-day folders "
        f"at {output_root}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path

from feature_dataset_v2 import CANONICAL_FEATURE_V3_CONTRACT_AWARE_DATASET_ROOT


ARCHIVE_ROOT = "atm-options-v3-contract-aware-training"
DEFAULT_OUTPUT_PATH = Path("output_results") / "atm-options-v3-contract-aware-training.zip"
PACKAGE_FILES = (
    "CLOUD_TRAINING_V3.md",
    "requirements-v3-cloud.txt",
    "requirements-gpu-cuda13.txt",
    "nifty_atm_pipeline.py",
    "feature_dataset.py",
    "feature_dataset_v2.py",
    "lorentzian_v1.py",
    "lorentzian_v2.py",
    "train_lorentzian_v3.py",
    "verify_feature_dataset_v3.py",
    "verify_lorentzian_v3.py",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _package_paths(project_root: Path) -> list[Path]:
    paths = [project_root / relative_path for relative_path in PACKAGE_FILES]
    dataset_root = project_root / CANONICAL_FEATURE_V3_CONTRACT_AWARE_DATASET_ROOT
    paths.extend(sorted(path for path in dataset_root.rglob("*") if path.is_file()))
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Required V3 bundle files are missing: {missing}")
    return paths


def _relative_archive_name(project_root: Path, path: Path) -> str:
    return path.relative_to(project_root).as_posix()


def build_bundle(project_root: Path, output_path: Path) -> dict[str, int | str]:
    paths = _package_paths(project_root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_lines: list[str] = []
    with zipfile.ZipFile(
        output_path,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
        allowZip64=True,
    ) as archive:
        for path in paths:
            relative_name = _relative_archive_name(project_root, path)
            archive.write(path, f"{ARCHIVE_ROOT}/{relative_name}")
            manifest_lines.append(f"{_sha256_file(path)}  {relative_name}")
        archive.writestr(
            f"{ARCHIVE_ROOT}/ARCHIVE_MANIFEST.sha256",
            "\n".join(manifest_lines) + "\n",
        )
    return {
        "archive": str(output_path),
        "files": len(paths),
        "input_bytes": sum(path.stat().st_size for path in paths),
        "archive_bytes": output_path.stat().st_size,
    }


def verify_bundle(output_path: Path) -> None:
    with zipfile.ZipFile(output_path) as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise RuntimeError(f"Archive CRC verification failed: {bad_member}")
        manifest_path = f"{ARCHIVE_ROOT}/ARCHIVE_MANIFEST.sha256"
        manifest = archive.read(manifest_path).decode("utf-8").splitlines()
        for line in manifest:
            expected, relative_name = line.split("  ", maxsplit=1)
            digest = hashlib.sha256()
            with archive.open(f"{ARCHIVE_ROOT}/{relative_name}") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != expected:
                raise RuntimeError(f"Archive SHA-256 verification failed: {archive_name}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build and verify the V3 Linux cloud training ZIP.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH))
    args = parser.parse_args(argv)
    project_root = Path(__file__).resolve().parent
    output_path = Path(args.output).resolve()
    summary = build_bundle(project_root, output_path)
    verify_bundle(output_path)
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

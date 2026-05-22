from __future__ import annotations

import os
import hashlib
import json
import math
import pickle
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from feature_dataset import (
    BUILD_SUMMARY_FILENAME,
    CANONICAL_FEATURE_DATASET_ROOT,
    FEATURE_MANIFEST_FILENAME,
    FEATURES_FILENAME,
    LABEL_THRESHOLDS_FILENAME,
    VERIFICATION_REPORT_FILENAME,
    verify_feature_dataset,
)

CANONICAL_LC_V1_OUTPUT_ROOT = Path("data") / "processed" / "atm-options-lorentzian-v1"

FREEZE_REPORT_FILENAME = "freeze_report.json"
RUN_CONFIG_FILENAME = "run_config.json"
VALIDATION_GRID_FILENAME = "validation_grid.csv"
SELECTED_MODELS_FILENAME = "selected_models.json"
METRICS_FILENAME = "metrics.csv"
CONFUSION_MATRIX_FILENAME = "confusion_matrices.csv"
PREDICTIONS_FILENAME = "predictions.csv"
RETURN_DIAGNOSTICS_FILENAME = "return_diagnostics.csv"
SEGMENT_DIAGNOSTICS_FILENAME = "segment_diagnostics.csv"
RUN_SUMMARY_FILENAME = "run_summary.md"
TRAINING_VERIFICATION_FILENAME = "training_verification_report.json"
METRICS_TRAIN_FILENAME = "metrics_train.csv"
METRICS_VALIDATION_FILENAME = "metrics_validation.csv"
METRICS_TEST_FILENAME = "metrics_test.csv"
PREDICTIONS_TRAIN_FILENAME = "predictions_train.csv"
PREDICTIONS_VALIDATION_FILENAME = "predictions_validation.csv"
PREDICTIONS_TEST_PRIMARY_FILENAME = "predictions_test_primary.csv"

_WALKFORWARD_PROGRESS_LOCK = threading.Lock()
PREDICTIONS_TEST_TRAIN_ONLY_FILENAME = "predictions_test_train_only.csv"
CONFUSION_MATRICES_DIRNAME = "confusion_matrices"

MODEL_CALL_FILENAME = "model_call.joblib"
MODEL_PUT_FILENAME = "model_put.joblib"

TARGET_CONFIG = {
    "call": {
        "label_column": "call_label",
        "next_ret_column": "call_next_ret",
        "threshold_key": "tau_call",
    },
    "put": {
        "label_column": "put_label",
        "next_ret_column": "put_next_ret",
        "threshold_key": "tau_put",
    },
}
CLASS_LABELS = (-1, 0, 1)
RAW_SOURCE_SUFFIXES = {
    "Open",
    "High",
    "Low",
    "Close",
    "TP_HLC3",
    "Strike",
    "DTE",
    "weekday",
    "EMA_9",
    "EMA_20",
    "BB_9_MID",
    "BB_9_UPPER",
    "BB_9_LOWER",
    "BB_20_MID",
    "BB_20_UPPER",
    "BB_20_LOWER",
    "RSI_9",
    "CCI_9",
}
REQUIRED_PREDICTION_COLUMNS = {
    "stage",
    "target",
    "model",
    "feature_set",
    "evaluation_mode",
    "DateTime",
    "trade_date",
    "minute_index",
    "split",
    "y_true",
    "y_pred",
    "score",
    "next_ret",
}
REQUIRED_METRIC_COLUMNS = {
    "stage",
    "target",
    "model",
    "feature_set",
    "evaluation_mode",
    "metric_name",
    "metric_value",
}
FORBIDDEN_DEFAULT_FEATURES = {
    "DateTime",
    "trade_date",
    "minute_index",
    "split",
    "call_label",
    "put_label",
    "call_next_ret",
    "put_next_ret",
    "idx_Close",
    "call_Close",
    "put_Close",
    "weekday_numeric",
    "z_weekday_numeric",
}
FORBIDDEN_DEFAULT_FEATURES |= {
    f"{prefix}_{suffix}"
    for prefix in ("idx", "call", "put")
    for suffix in RAW_SOURCE_SUFFIXES
}


@dataclass(frozen=True)
class DatasetBundle:
    dataset_root: Path
    frame: pd.DataFrame
    manifest: dict[str, Any]
    thresholds: dict[str, Any]
    verification_report: dict[str, Any]


@dataclass(frozen=True)
class DistanceBackend:
    requested_device: str
    resolved_device: str
    backend: str
    gpu_name: str | None = None
    cupy_version: str | None = None
    cuda_runtime_version: str | None = None
    cuda_driver_version: str | None = None


_CUPY_MODULE: Any | None = None
_CUPY_IMPORT_ERROR: Exception | None = None


def _resolve_max_workers(max_workers: int | None) -> int:
    if max_workers is None:
        return 1
    if max_workers <= 0:
        raise ValueError("max_workers must be positive")
    return int(max_workers)


def _default_training_workers(*, smoke: bool) -> int:
    if smoke:
        return 1
    return max(1, min(8, os.cpu_count() or 1))


def _train_log(msg: str, quiet: bool) -> None:
    if not quiet:
        print(f"[train] {msg}")


def _format_cuda_version(version: int | None) -> str | None:
    if version is None:
        return None
    major = version // 1000
    minor = (version % 1000) // 10
    return f"{major}.{minor}"


def _load_cupy() -> Any:
    global _CUPY_MODULE, _CUPY_IMPORT_ERROR
    if _CUPY_MODULE is not None:
        return _CUPY_MODULE
    if _CUPY_IMPORT_ERROR is not None:
        raise RuntimeError(
            "distance_device='cuda' requires CuPy with a working CUDA runtime. "
            "Install the optional GPU dependency, for example: "
            "python -m pip install -r requirements-gpu-cuda13.txt"
        ) from _CUPY_IMPORT_ERROR
    try:
        if "CUPY_CACHE_DIR" not in os.environ:
            cupy_cache_dir = Path(".cache") / "cupy"
            cupy_cache_dir.mkdir(parents=True, exist_ok=True)
            os.environ["CUPY_CACHE_DIR"] = str(cupy_cache_dir.resolve())
        import cupy as cp  # type: ignore

        if cp.cuda.runtime.getDeviceCount() <= 0:
            raise RuntimeError("CuPy is installed, but no CUDA device is available")
        if not hasattr(cp, "lexsort"):
            raise RuntimeError("CuPy backend does not expose lexsort, required for deterministic top-k")
        _CUPY_MODULE = cp
        return cp
    except Exception as exc:
        _CUPY_IMPORT_ERROR = exc
        raise RuntimeError(
            "distance_device='cuda' requires CuPy with a working CUDA runtime. "
            "Install the optional GPU dependency, for example: "
            "python -m pip install -r requirements-gpu-cuda13.txt"
        ) from exc


def _try_load_cupy() -> Any | None:
    try:
        return _load_cupy()
    except RuntimeError:
        return None


def _cuda_backend_info(cp: Any, requested_device: str) -> DistanceBackend:
    runtime_version: int | None = None
    driver_version: int | None = None
    gpu_name: str | None = None
    try:
        runtime_version = int(cp.cuda.runtime.runtimeGetVersion())
    except Exception:
        runtime_version = None
    try:
        driver_version = int(cp.cuda.runtime.driverGetVersion())
    except Exception:
        driver_version = None
    try:
        props = cp.cuda.runtime.getDeviceProperties(0)
        raw_name = props.get("name") if isinstance(props, dict) else None
        if isinstance(raw_name, bytes):
            gpu_name = raw_name.decode("utf-8", errors="replace")
        elif raw_name is not None:
            gpu_name = str(raw_name)
    except Exception:
        gpu_name = None
    return DistanceBackend(
        requested_device=requested_device,
        resolved_device="cuda",
        backend="cupy",
        gpu_name=gpu_name,
        cupy_version=str(getattr(cp, "__version__", "")) or None,
        cuda_runtime_version=_format_cuda_version(runtime_version),
        cuda_driver_version=_format_cuda_version(driver_version),
    )


def _resolve_distance_backend(distance_device: str) -> DistanceBackend:
    requested_device = str(distance_device).lower()
    if requested_device not in {"cpu", "cuda", "auto"}:
        raise ValueError("distance_device must be one of: cpu, cuda, auto")
    if requested_device == "cpu":
        return DistanceBackend(
            requested_device=requested_device,
            resolved_device="cpu",
            backend="numpy",
        )
    if requested_device == "cuda":
        return _cuda_backend_info(_load_cupy(), requested_device)
    cp = _try_load_cupy()
    if cp is None:
        return DistanceBackend(
            requested_device=requested_device,
            resolved_device="cpu",
            backend="numpy",
        )
    return _cuda_backend_info(cp, requested_device)


def _distance_backend_to_config(backend: DistanceBackend) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "requested_distance_device": backend.requested_device,
        "resolved_distance_device": backend.resolved_device,
        "distance_backend": backend.backend,
    }
    if backend.resolved_device == "cuda":
        payload["gpu_name"] = backend.gpu_name
        payload["cupy_version"] = backend.cupy_version
        payload["cuda_runtime_version"] = backend.cuda_runtime_version
        payload["cuda_driver_version"] = backend.cuda_driver_version
    return payload


def _read_json_file(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json_file(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _dump_model_artifact(path: Path, payload: dict[str, Any]) -> None:
    try:
        import joblib  # type: ignore

        joblib.dump(payload, path)
        return
    except Exception:
        pass

    with path.open("wb") as handle:
        pickle.dump(payload, handle)


def _load_model_artifact(path: Path) -> dict[str, Any]:
    try:
        import joblib  # type: ignore

        return joblib.load(path)
    except Exception:
        pass

    with path.open("rb") as handle:
        return pickle.load(handle)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_json_payload(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _root_artifact_hashes(dataset_root: Path) -> dict[str, str]:
    artifact_names = [
        FEATURE_MANIFEST_FILENAME,
        LABEL_THRESHOLDS_FILENAME,
        VERIFICATION_REPORT_FILENAME,
        BUILD_SUMMARY_FILENAME,
    ]
    hashes: dict[str, str] = {}
    for artifact_name in artifact_names:
        path = dataset_root / artifact_name
        if path.exists():
            hashes[artifact_name] = _sha256_file(path)
    return hashes


def _git_info(cwd: Path) -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=cwd,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
        return {"commit": commit, "dirty": dirty}
    except Exception as exc:  # pragma: no cover - defensive only
        return {"commit": None, "dirty": None, "error": str(exc)}


def _feature_day_dirs(dataset_root: Path) -> list[Path]:
    return sorted(
        [
            path
            for path in dataset_root.iterdir()
            if path.is_dir() and path.name and path.name[0].isdigit()
        ]
    )


def load_feature_dataset(dataset_root: Path) -> DatasetBundle:
    manifest_path = dataset_root / FEATURE_MANIFEST_FILENAME
    thresholds_path = dataset_root / LABEL_THRESHOLDS_FILENAME
    verification_path = dataset_root / VERIFICATION_REPORT_FILENAME
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    if not thresholds_path.exists():
        raise FileNotFoundError(f"Missing label thresholds: {thresholds_path}")
    if not verification_path.exists():
        raise FileNotFoundError(f"Missing verification report: {verification_path}")

    day_dirs = _feature_day_dirs(dataset_root)
    frames: list[pd.DataFrame] = []
    for day_dir in day_dirs:
        path = day_dir / FEATURES_FILENAME
        if not path.exists():
            raise FileNotFoundError(f"Missing feature day file: {path}")
        frames.append(pd.read_csv(path, dtype={"DateTime": "string"}))

    if not frames:
        raise ValueError(f"No per-day feature files found under {dataset_root}")

    frame = pd.concat(frames, ignore_index=True)
    frame = frame.sort_values(["trade_date", "minute_index"], kind="stable").reset_index(drop=True)
    return DatasetBundle(
        dataset_root=dataset_root,
        frame=frame,
        manifest=_read_json_file(manifest_path),
        thresholds=_read_json_file(thresholds_path),
        verification_report=_read_json_file(verification_path),
    )


def _class_balance(frame: pd.DataFrame, label_column: str) -> dict[str, dict[str, int]]:
    rows: dict[str, dict[str, int]] = {}
    for split, group in frame.groupby("split"):
        labeled = group[label_column].dropna().astype(int)
        rows[str(split)] = {
            "rows": int(len(group.index)),
            "labeled_rows": int(labeled.shape[0]),
            "class_-1": int((labeled == -1).sum()),
            "class_0": int((labeled == 0).sum()),
            "class_1": int((labeled == 1).sum()),
        }
    return rows


def freeze_v1_dataset(
    dataset_root: Path = CANONICAL_FEATURE_DATASET_ROOT,
    *,
    write_report: bool = True,
) -> dict[str, Any]:
    verification_report = verify_feature_dataset(dataset_root)
    if verification_report["issues"]:
        raise RuntimeError(
            f"Feature dataset verification failed and cannot be frozen: {verification_report['summary']}"
        )

    bundle = load_feature_dataset(dataset_root)
    day_dirs = _feature_day_dirs(dataset_root)
    report = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_root": str(dataset_root),
        "git": _git_info(Path(__file__).resolve().parent),
        "summary": {
            "days": int(bundle.frame["trade_date"].nunique()),
            "rows": int(len(bundle.frame.index)),
            "train_rows": int((bundle.frame["split"] == "train").sum()),
            "validation_rows": int((bundle.frame["split"] == "validation").sum()),
            "test_rows": int((bundle.frame["split"] == "test").sum()),
            "default_model_feature_columns": int(
                len(bundle.manifest["default_model_feature_columns"])
            ),
        },
        "label_thresholds": bundle.thresholds,
        "verification_summary": verification_report["summary"],
        "manifest_sha256": _sha256_file(dataset_root / FEATURE_MANIFEST_FILENAME),
        "default_model_feature_columns_sha256": _sha256_json_payload(
            bundle.manifest["default_model_feature_columns"]
        ),
        "thresholds_sha256": _sha256_file(dataset_root / LABEL_THRESHOLDS_FILENAME),
        "verification_sha256": _sha256_file(dataset_root / VERIFICATION_REPORT_FILENAME),
        "root_artifact_hashes": _root_artifact_hashes(dataset_root),
        "day_hashes": {
            day_dir.name: _sha256_file(day_dir / FEATURES_FILENAME)
            for day_dir in day_dirs
        },
        "class_balance": {
            target: _class_balance(bundle.frame, config["label_column"])
            for target, config in TARGET_CONFIG.items()
        },
    }
    if write_report:
        _write_json_file(dataset_root / FREEZE_REPORT_FILENAME, report)
    return report


def _ordered_subset(columns: list[str], allowed: set[str]) -> list[str]:
    return [column for column in columns if column in allowed]


def build_feature_sets(manifest: dict[str, Any]) -> dict[str, list[str]]:
    default_columns = list(manifest["default_model_feature_columns"])
    default_set = set(default_columns)

    local_state_z = _ordered_subset(
        default_columns,
        {f"z_{column}" for column in manifest["feature_groups"]["local_state_features"]},
    )
    cross_state_z = _ordered_subset(
        default_columns,
        {f"z_{column}" for column in manifest["feature_groups"]["cross_relation_features"]},
    )
    texture_z = _ordered_subset(
        default_columns,
        {f"z_{column}" for column in manifest["feature_groups"]["market_texture_features"]},
    )
    calendar_numeric_z = _ordered_subset(default_columns, {"z_dte_numeric", "z_dte_inverse"})
    calendar_binary = _ordered_subset(
        default_columns,
        {"is_expiry_day", "is_near_expiry", "weekday_1", "weekday_2", "weekday_3", "weekday_4", "weekday_5"},
    )

    full_default = list(default_columns)
    no_market_texture = [
        column
        for column in default_columns
        if column not in set(texture_z)
    ]
    local_calendar = _ordered_subset(
        full_default,
        set(local_state_z) | set(calendar_numeric_z) | set(calendar_binary),
    )
    local_cross_calendar = _ordered_subset(
        full_default,
        set(local_state_z) | set(cross_state_z) | set(calendar_numeric_z) | set(calendar_binary),
    )

    feature_sets = {
        "local_calendar": local_calendar,
        "local_cross_calendar": local_cross_calendar,
        "no_market_texture": no_market_texture,
        "full_v1_default": full_default,
    }
    for name, columns in feature_sets.items():
        validate_feature_columns(columns, manifest)
        if not columns:
            raise ValueError(f"Feature set {name} resolved to zero columns")
        unknown = [column for column in columns if column not in default_set]
        if unknown:
            raise ValueError(f"Feature set {name} contains non-default columns: {unknown[:5]}")
    return feature_sets


def validate_feature_columns(
    columns: list[str],
    manifest: dict[str, Any],
    *,
    allow_any_manifest_group: bool = False,
) -> None:
    if allow_any_manifest_group:
        allowed_columns = {
            column
            for group_columns in manifest.get("feature_groups", {}).values()
            if isinstance(group_columns, list)
            for column in group_columns
        }
    else:
        allowed_columns = set(manifest["default_model_feature_columns"])
    missing = [column for column in columns if column not in allowed_columns]
    if missing:
        scope = "manifest feature groups" if allow_any_manifest_group else "manifest default columns"
        raise ValueError(f"Selected features are not in {scope}: {missing[:5]}")
    forbidden = sorted(set(columns) & FORBIDDEN_DEFAULT_FEATURES)
    if forbidden:
        raise ValueError(f"Forbidden leakage-prone columns selected as features: {forbidden}")


def _smoke_subset(frame: pd.DataFrame, days_per_split: int) -> pd.DataFrame:
    selected: list[pd.DataFrame] = []
    for split, group in frame.groupby("split", sort=False):
        unique_days = list(group["trade_date"].drop_duplicates().head(days_per_split))
        selected.append(group[group["trade_date"].isin(unique_days)])
    subset = pd.concat(selected, ignore_index=True)
    subset = subset.sort_values(["trade_date", "minute_index"], kind="stable").reset_index(drop=True)
    return subset


def _label_to_index(y: np.ndarray) -> np.ndarray:
    return y.astype(np.int64) + 1


def _stable_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / exp_scores.sum(axis=1, keepdims=True)


def fit_softmax_linear(
    X: np.ndarray,
    y: np.ndarray,
    *,
    epochs: int = 80,
    learning_rate: float = 0.15,
    l2: float = 1e-4,
) -> dict[str, Any]:
    if X.size == 0:
        raise ValueError("Cannot fit softmax baseline on empty feature matrix")
    n_rows, n_cols = X.shape
    class_index = _label_to_index(y)
    one_hot = np.zeros((n_rows, len(CLASS_LABELS)), dtype=np.float64)
    one_hot[np.arange(n_rows), class_index] = 1.0

    weights = np.zeros((n_cols, len(CLASS_LABELS)), dtype=np.float64)
    bias = np.zeros(len(CLASS_LABELS), dtype=np.float64)
    X64 = X.astype(np.float64, copy=False)

    for _ in range(epochs):
        logits = X64 @ weights + bias
        probs = _stable_softmax(logits)
        error = probs - one_hot
        grad_w = (X64.T @ error) / n_rows + (l2 * weights)
        grad_b = error.mean(axis=0)
        weights -= learning_rate * grad_w
        bias -= learning_rate * grad_b

    return {
        "weights": weights.astype(np.float32),
        "bias": bias.astype(np.float32),
        "epochs": epochs,
        "learning_rate": learning_rate,
        "l2": l2,
    }


def predict_softmax_linear(model: dict[str, Any], X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    logits = X.astype(np.float32, copy=False) @ model["weights"] + model["bias"]
    predicted_index = np.argmax(logits, axis=1)
    labels = predicted_index.astype(np.int64) - 1
    score = logits.max(axis=1).astype(np.float64)
    return labels, score


def fit_logistic_regression_baseline(X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    try:
        from sklearn.linear_model import LogisticRegression  # type: ignore

        model = LogisticRegression(
            max_iter=2000,
            solver="lbfgs",
            random_state=42,
        )
        model.fit(X, y)
        return {"backend": "sklearn", "model": model}
    except Exception:
        return {"backend": "softmax_fallback", "model": fit_softmax_linear(X, y, epochs=80, learning_rate=0.15)}


def predict_logistic_regression_baseline(
    model_bundle: dict[str, Any],
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if model_bundle["backend"] == "sklearn":
        model = model_bundle["model"]
        predicted = model.predict(X).astype(np.int64)
        score = model.decision_function(X)
        if score.ndim == 1:
            score = score.astype(np.float64)
        else:
            score = np.max(score, axis=1).astype(np.float64)
        return predicted, score
    return predict_softmax_linear(model_bundle["model"], X)


def _distance_chunk(
    query_chunk: np.ndarray,
    reference_chunk: np.ndarray,
    *,
    mode: str,
    feature_weights: np.ndarray | None = None,
) -> np.ndarray:
    delta = np.abs(
        query_chunk[:, np.newaxis, :] - reference_chunk[np.newaxis, :, :]
    ).astype(np.float32, copy=False)
    weights = None if feature_weights is None else feature_weights.astype(np.float32, copy=False)
    if mode == "lorentzian":
        values = np.log1p(delta)
        if weights is not None:
            values = values * weights[np.newaxis, np.newaxis, :]
        return values.sum(axis=2, dtype=np.float64)
    if mode == "manhattan":
        if weights is not None:
            delta = delta * weights[np.newaxis, np.newaxis, :]
        return delta.sum(axis=2, dtype=np.float64)
    raise ValueError(f"Unsupported distance mode: {mode}")


def _distance_chunk_cuda(
    cp: Any,
    query_chunk: Any,
    reference_chunk: Any,
    *,
    mode: str,
    accumulation_dtype: Any | None = None,
    feature_weights: Any | None = None,
) -> Any:
    delta = cp.abs(query_chunk[:, cp.newaxis, :] - reference_chunk[cp.newaxis, :, :])
    dtype = cp.float64 if accumulation_dtype is None else accumulation_dtype
    if mode == "lorentzian":
        values = cp.log1p(delta)
        if feature_weights is not None:
            values = values * feature_weights[cp.newaxis, cp.newaxis, :]
        return values.sum(axis=2, dtype=dtype)
    if mode == "manhattan":
        if feature_weights is not None:
            delta = delta * feature_weights[cp.newaxis, cp.newaxis, :]
        return delta.sum(axis=2, dtype=dtype)
    raise ValueError(f"Unsupported distance mode: {mode}")


def _regime_penalty_chunk(
    query_regime_chunk: np.ndarray | None,
    reference_regime_chunk: np.ndarray | None,
) -> np.ndarray | None:
    if query_regime_chunk is None or reference_regime_chunk is None:
        return None
    delta = np.abs(
        query_regime_chunk[:, np.newaxis, :] - reference_regime_chunk[np.newaxis, :, :]
    ).astype(np.float32, copy=False)
    return delta.sum(axis=2, dtype=np.float64) / float(2 * query_regime_chunk.shape[1])


def _regime_penalty_chunk_cuda(
    cp: Any,
    query_regime_chunk: Any | None,
    reference_regime_chunk: Any | None,
    *,
    accumulation_dtype: Any | None = None,
) -> Any | None:
    if query_regime_chunk is None or reference_regime_chunk is None:
        return None
    dtype = cp.float64 if accumulation_dtype is None else accumulation_dtype
    delta = cp.abs(query_regime_chunk[:, cp.newaxis, :] - reference_regime_chunk[cp.newaxis, :, :])
    return delta.sum(axis=2, dtype=dtype) / float(2 * int(query_regime_chunk.shape[1]))


def _update_topk(
    best_distances: np.ndarray,
    best_indices: np.ndarray,
    new_distances: np.ndarray,
    new_indices: np.ndarray,
    max_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    combined_distances = np.concatenate([best_distances, new_distances], axis=1)
    combined_indices = np.concatenate([best_indices, new_indices], axis=1)
    kth_distances = np.partition(combined_distances, kth=max_k - 1, axis=1)[:, max_k - 1]
    keep = np.argpartition(combined_distances, kth=max_k - 1, axis=1)[:, :max_k]
    updated_distances = np.empty((combined_distances.shape[0], max_k), dtype=combined_distances.dtype)
    updated_indices = np.empty((combined_indices.shape[0], max_k), dtype=combined_indices.dtype)
    for row in range(combined_distances.shape[0]):
        if int((combined_distances[row] <= kth_distances[row]).sum()) == max_k:
            candidate_positions = keep[row]
        else:
            candidate_positions = np.flatnonzero(combined_distances[row] <= kth_distances[row])
        order = np.lexsort(
            (
                combined_indices[row, candidate_positions],
                combined_distances[row, candidate_positions],
            )
        )[:max_k]
        selected_positions = candidate_positions[order]
        updated_distances[row] = combined_distances[row, selected_positions]
        updated_indices[row] = combined_indices[row, selected_positions]
    return updated_distances, updated_indices


def _update_topk_cuda(
    cp: Any,
    best_distances: Any,
    best_indices: Any,
    new_distances: Any,
    new_indices: Any,
    max_k: int,
) -> tuple[Any, Any]:
    combined_distances = cp.concatenate([best_distances, new_distances], axis=1)
    combined_indices = cp.concatenate([best_indices, new_indices], axis=1)
    index_order = cp.argsort(combined_indices, axis=1, kind="stable")
    index_sorted_distances = cp.take_along_axis(combined_distances, index_order, axis=1)
    distance_order = cp.argsort(index_sorted_distances, axis=1, kind="stable")[:, :max_k]
    selected_positions = cp.take_along_axis(index_order, distance_order, axis=1)
    updated_distances = cp.take_along_axis(combined_distances, selected_positions, axis=1)
    updated_indices = cp.take_along_axis(combined_indices, selected_positions, axis=1)
    updated_indices = cp.where(cp.isfinite(updated_distances), updated_indices, -1)
    return updated_distances, updated_indices


def _batched_topk_neighbors_cuda(
    query_matrix: np.ndarray,
    reference_matrix: np.ndarray,
    reference_indices: np.ndarray,
    *,
    max_k: int,
    mode: str,
    query_batch_size: int,
    reference_chunk_size: int,
    query_reference_limits: np.ndarray | None = None,
    query_regime_matrix: np.ndarray | None = None,
    reference_regime_matrix: np.ndarray | None = None,
    regime_lambda: float = 0.0,
    feature_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if reference_matrix.shape[0] == 0:
        empty_indices = np.full((query_matrix.shape[0], 0), -1, dtype=np.int64)
        empty_distances = np.full((query_matrix.shape[0], 0), np.nan, dtype=np.float64)
        return empty_indices, empty_distances

    cp = _load_cupy()
    reference_gpu = cp.asarray(reference_matrix, dtype=cp.float32)
    feature_weights_gpu = cp.asarray(feature_weights, dtype=cp.float32) if feature_weights is not None else None
    reference_indices_gpu = cp.asarray(reference_indices, dtype=cp.int64)
    reference_regime_gpu = (
        cp.asarray(reference_regime_matrix, dtype=cp.float32)
        if reference_regime_matrix is not None and regime_lambda > 0.0
        else None
    )
    limits_gpu = (
        cp.asarray(query_reference_limits, dtype=cp.int64)
        if query_reference_limits is not None
        else None
    )
    effective_k = min(max_k, reference_matrix.shape[0])
    all_indices = np.full((query_matrix.shape[0], effective_k), -1, dtype=np.int64)
    all_distances = np.full((query_matrix.shape[0], effective_k), np.inf, dtype=np.float64)

    for query_start in range(0, query_matrix.shape[0], query_batch_size):
        query_end = min(query_start + query_batch_size, query_matrix.shape[0])
        query_chunk = cp.asarray(query_matrix[query_start:query_end], dtype=cp.float32)
        query_regime_chunk = (
            cp.asarray(query_regime_matrix[query_start:query_end], dtype=cp.float32)
            if query_regime_matrix is not None and reference_regime_gpu is not None and regime_lambda > 0.0
            else None
        )
        query_limits = limits_gpu[query_start:query_end] if limits_gpu is not None else None
        best_distances = cp.full((query_chunk.shape[0], effective_k), cp.inf, dtype=cp.float64)
        best_indices = cp.full((query_chunk.shape[0], effective_k), -1, dtype=cp.int64)

        for reference_start in range(0, reference_matrix.shape[0], reference_chunk_size):
            reference_end = min(reference_start + reference_chunk_size, reference_matrix.shape[0])
            reference_chunk = reference_gpu[reference_start:reference_end]
            chunk_reference_indices = reference_indices_gpu[reference_start:reference_end]
            chunk_distances = _distance_chunk_cuda(
                cp,
                query_chunk,
                reference_chunk,
                mode=mode,
                feature_weights=feature_weights_gpu,
            )
            if query_regime_chunk is not None and reference_regime_gpu is not None:
                reference_regime_chunk = reference_regime_gpu[reference_start:reference_end]
                regime_penalty = _regime_penalty_chunk_cuda(
                    cp,
                    query_regime_chunk,
                    reference_regime_chunk,
                )
                if regime_penalty is not None:
                    chunk_distances = chunk_distances + float(regime_lambda) * regime_penalty
            if query_limits is not None:
                valid = chunk_reference_indices[cp.newaxis, :] < query_limits[:, cp.newaxis]
                chunk_distances = cp.where(valid, chunk_distances, cp.inf)
            chunk_indices = cp.broadcast_to(chunk_reference_indices, chunk_distances.shape)
            best_distances, best_indices = _update_topk_cuda(
                cp,
                best_distances,
                best_indices,
                chunk_distances,
                chunk_indices,
                effective_k,
            )

        all_indices[query_start:query_end] = cp.asnumpy(best_indices)
        all_distances[query_start:query_end] = cp.asnumpy(best_distances)

    all_indices[~np.isfinite(all_distances)] = -1
    return all_indices, all_distances


def _batched_topk_neighbors_for_candidate_spacings_cuda(
    query_matrix: np.ndarray,
    reference_matrix: np.ndarray,
    candidate_spacing_grid: list[int],
    *,
    max_k: int,
    mode: str,
    query_batch_size: int,
    reference_chunk_size: int,
    query_regime_matrix: np.ndarray | None = None,
    reference_regime_matrix: np.ndarray | None = None,
    regime_lambda: float = 0.0,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    if any(candidate_spacing <= 0 for candidate_spacing in candidate_spacing_grid):
        raise ValueError("candidate_spacing values must be positive")

    spacings = sorted(set(candidate_spacing_grid))
    if reference_matrix.shape[0] == 0:
        empty_indices = np.full((query_matrix.shape[0], 0), -1, dtype=np.int64)
        empty_distances = np.full((query_matrix.shape[0], 0), np.nan, dtype=np.float64)
        return {candidate_spacing: (empty_indices, empty_distances) for candidate_spacing in spacings}

    cp = _load_cupy()
    reference_gpu = cp.asarray(reference_matrix, dtype=cp.float32)
    reference_indices_gpu = cp.arange(reference_matrix.shape[0], dtype=cp.int64)
    reference_regime_gpu = (
        cp.asarray(reference_regime_matrix, dtype=cp.float32)
        if reference_regime_matrix is not None and regime_lambda > 0.0
        else None
    )
    effective_ks = {
        candidate_spacing: min(
            max_k,
            int(np.arange(reference_matrix.shape[0], dtype=np.int64)[::candidate_spacing].shape[0]),
        )
        for candidate_spacing in spacings
    }
    all_indices = {
        candidate_spacing: np.full(
            (query_matrix.shape[0], effective_k),
            -1,
            dtype=np.int64,
        )
        for candidate_spacing, effective_k in effective_ks.items()
    }
    all_distances = {
        candidate_spacing: np.full(
            (query_matrix.shape[0], effective_k),
            np.inf,
            dtype=np.float64,
        )
        for candidate_spacing, effective_k in effective_ks.items()
    }

    for query_start in range(0, query_matrix.shape[0], query_batch_size):
        query_end = min(query_start + query_batch_size, query_matrix.shape[0])
        query_chunk = cp.asarray(query_matrix[query_start:query_end], dtype=cp.float32)
        query_regime_chunk = (
            cp.asarray(query_regime_matrix[query_start:query_end], dtype=cp.float32)
            if query_regime_matrix is not None and reference_regime_gpu is not None and regime_lambda > 0.0
            else None
        )
        best_distances_by_spacing = {
            candidate_spacing: cp.full(
                (query_chunk.shape[0], effective_k),
                cp.inf,
                dtype=cp.float64,
            )
            for candidate_spacing, effective_k in effective_ks.items()
        }
        best_indices_by_spacing = {
            candidate_spacing: cp.full(
                (query_chunk.shape[0], effective_k),
                -1,
                dtype=cp.int64,
            )
            for candidate_spacing, effective_k in effective_ks.items()
        }

        for reference_start in range(0, reference_matrix.shape[0], reference_chunk_size):
            reference_end = min(reference_start + reference_chunk_size, reference_matrix.shape[0])
            reference_chunk = reference_gpu[reference_start:reference_end]
            chunk_distances = _distance_chunk_cuda(cp, query_chunk, reference_chunk, mode=mode)
            if query_regime_chunk is not None and reference_regime_gpu is not None:
                reference_regime_chunk = reference_regime_gpu[reference_start:reference_end]
                regime_penalty = _regime_penalty_chunk_cuda(
                    cp,
                    query_regime_chunk,
                    reference_regime_chunk,
                )
                if regime_penalty is not None:
                    chunk_distances = chunk_distances + float(regime_lambda) * regime_penalty
            chunk_reference_indices_np = np.arange(reference_start, reference_end, dtype=np.int64)
            chunk_reference_indices_gpu = reference_indices_gpu[reference_start:reference_end]

            for candidate_spacing in spacings:
                first_spacing_position = (-reference_start) % candidate_spacing
                if first_spacing_position >= chunk_reference_indices_np.size:
                    continue
                spacing_distances = chunk_distances[:, first_spacing_position::candidate_spacing]
                spacing_reference_indices = chunk_reference_indices_gpu[
                    first_spacing_position::candidate_spacing
                ]
                spacing_indices = cp.broadcast_to(spacing_reference_indices, spacing_distances.shape)
                best_distances, best_indices = _update_topk_cuda(
                    cp,
                    best_distances_by_spacing[candidate_spacing],
                    best_indices_by_spacing[candidate_spacing],
                    spacing_distances,
                    spacing_indices,
                    effective_ks[candidate_spacing],
                )
                best_distances_by_spacing[candidate_spacing] = best_distances
                best_indices_by_spacing[candidate_spacing] = best_indices

        for candidate_spacing in spacings:
            all_indices[candidate_spacing][query_start:query_end] = cp.asnumpy(
                best_indices_by_spacing[candidate_spacing]
            )
            all_distances[candidate_spacing][query_start:query_end] = cp.asnumpy(
                best_distances_by_spacing[candidate_spacing]
            )

    for candidate_spacing in spacings:
        all_indices[candidate_spacing][~np.isfinite(all_distances[candidate_spacing])] = -1

    return {
        candidate_spacing: (all_indices[candidate_spacing], all_distances[candidate_spacing])
        for candidate_spacing in spacings
    }


def _batched_topk_neighbors_for_spacings_and_regime_lambdas_cuda(
    query_matrix: np.ndarray,
    reference_matrix: np.ndarray,
    candidate_spacing_grid: list[int],
    regime_lambda_grid: list[float],
    *,
    max_k: int,
    mode: str,
    query_batch_size: int,
    reference_chunk_size: int,
    query_regime_matrix: np.ndarray | None = None,
    reference_regime_matrix: np.ndarray | None = None,
) -> dict[tuple[int, float], tuple[np.ndarray, np.ndarray]]:
    if any(candidate_spacing <= 0 for candidate_spacing in candidate_spacing_grid):
        raise ValueError("candidate_spacing values must be positive")

    spacings = sorted(set(int(value) for value in candidate_spacing_grid))
    lambdas = sorted(set(float(value) for value in regime_lambda_grid))
    if reference_matrix.shape[0] == 0:
        empty_indices = np.full((query_matrix.shape[0], 0), -1, dtype=np.int64)
        empty_distances = np.full((query_matrix.shape[0], 0), np.nan, dtype=np.float32)
        return {
            (candidate_spacing, regime_lambda): (empty_indices, empty_distances)
            for candidate_spacing in spacings
            for regime_lambda in lambdas
        }

    cp = _load_cupy()
    reference_gpu = cp.asarray(reference_matrix, dtype=cp.float32)
    reference_indices_gpu = cp.arange(reference_matrix.shape[0], dtype=cp.int64)
    use_regime = (
        query_regime_matrix is not None
        and reference_regime_matrix is not None
        and any(regime_lambda > 0.0 for regime_lambda in lambdas)
    )
    reference_regime_gpu = (
        cp.asarray(reference_regime_matrix, dtype=cp.float32)
        if use_regime
        else None
    )
    reference_positions = np.arange(reference_matrix.shape[0], dtype=np.int64)
    effective_ks = {
        candidate_spacing: min(max_k, int(reference_positions[::candidate_spacing].shape[0]))
        for candidate_spacing in spacings
    }
    all_indices = {
        (candidate_spacing, regime_lambda): np.full(
            (query_matrix.shape[0], effective_ks[candidate_spacing]),
            -1,
            dtype=np.int64,
        )
        for candidate_spacing in spacings
        for regime_lambda in lambdas
    }
    all_distances = {
        (candidate_spacing, regime_lambda): np.full(
            (query_matrix.shape[0], effective_ks[candidate_spacing]),
            np.inf,
            dtype=np.float32,
        )
        for candidate_spacing in spacings
        for regime_lambda in lambdas
    }

    for query_start in range(0, query_matrix.shape[0], query_batch_size):
        query_end = min(query_start + query_batch_size, query_matrix.shape[0])
        query_chunk = cp.asarray(query_matrix[query_start:query_end], dtype=cp.float32)
        query_regime_chunk = (
            cp.asarray(query_regime_matrix[query_start:query_end], dtype=cp.float32)
            if use_regime and reference_regime_gpu is not None
            else None
        )
        best_distances_by_key = {
            (candidate_spacing, regime_lambda): cp.full(
                (query_chunk.shape[0], effective_ks[candidate_spacing]),
                cp.inf,
                dtype=cp.float32,
            )
            for candidate_spacing in spacings
            for regime_lambda in lambdas
        }
        best_indices_by_key = {
            (candidate_spacing, regime_lambda): cp.full(
                (query_chunk.shape[0], effective_ks[candidate_spacing]),
                -1,
                dtype=cp.int64,
            )
            for candidate_spacing in spacings
            for regime_lambda in lambdas
        }

        for reference_start in range(0, reference_matrix.shape[0], reference_chunk_size):
            reference_end = min(reference_start + reference_chunk_size, reference_matrix.shape[0])
            reference_chunk = reference_gpu[reference_start:reference_end]
            base_distances = _distance_chunk_cuda(
                cp,
                query_chunk,
                reference_chunk,
                mode=mode,
                accumulation_dtype=cp.float32,
            )
            regime_penalty = None
            if query_regime_chunk is not None and reference_regime_gpu is not None:
                regime_penalty = _regime_penalty_chunk_cuda(
                    cp,
                    query_regime_chunk,
                    reference_regime_gpu[reference_start:reference_end],
                    accumulation_dtype=cp.float32,
                )

            chunk_reference_indices_np = np.arange(reference_start, reference_end, dtype=np.int64)
            chunk_reference_indices_gpu = reference_indices_gpu[reference_start:reference_end]
            for candidate_spacing in spacings:
                first_spacing_position = (-reference_start) % candidate_spacing
                if first_spacing_position >= chunk_reference_indices_np.size:
                    continue
                spacing_reference_indices = chunk_reference_indices_gpu[
                    first_spacing_position::candidate_spacing
                ]
                spacing_indices = cp.broadcast_to(
                    spacing_reference_indices,
                    (query_chunk.shape[0], spacing_reference_indices.shape[0]),
                )
                spacing_base = base_distances[:, first_spacing_position::candidate_spacing]
                spacing_penalty = (
                    regime_penalty[:, first_spacing_position::candidate_spacing]
                    if regime_penalty is not None
                    else None
                )
                for regime_lambda in lambdas:
                    if regime_lambda > 0.0 and spacing_penalty is not None:
                        spacing_distances = spacing_base + cp.float32(regime_lambda) * spacing_penalty
                    else:
                        spacing_distances = spacing_base
                    key = (candidate_spacing, regime_lambda)
                    best_distances, best_indices = _update_topk_cuda(
                        cp,
                        best_distances_by_key[key],
                        best_indices_by_key[key],
                        spacing_distances,
                        spacing_indices,
                        effective_ks[candidate_spacing],
                    )
                    best_distances_by_key[key] = best_distances
                    best_indices_by_key[key] = best_indices

        for key in best_indices_by_key:
            all_indices[key][query_start:query_end] = cp.asnumpy(best_indices_by_key[key])
            all_distances[key][query_start:query_end] = cp.asnumpy(best_distances_by_key[key])

    for key in all_distances:
        all_indices[key][~np.isfinite(all_distances[key])] = -1
    return all_indices


def _batched_topk_neighbors(
    query_matrix: np.ndarray,
    reference_matrix: np.ndarray,
    reference_indices: np.ndarray,
    *,
    max_k: int,
    mode: str,
    query_batch_size: int,
    reference_chunk_size: int,
    max_workers: int = 1,
    distance_device: str = "cpu",
    query_reference_limits: np.ndarray | None = None,
    query_regime_matrix: np.ndarray | None = None,
    reference_regime_matrix: np.ndarray | None = None,
    regime_lambda: float = 0.0,
    feature_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if reference_matrix.shape[0] == 0:
        empty_indices = np.full((query_matrix.shape[0], 0), -1, dtype=np.int64)
        empty_distances = np.full((query_matrix.shape[0], 0), np.nan, dtype=np.float64)
        return empty_indices, empty_distances

    backend = _resolve_distance_backend(distance_device)
    if backend.resolved_device == "cuda":
        return _batched_topk_neighbors_cuda(
            query_matrix,
            reference_matrix,
            reference_indices,
            max_k=max_k,
            mode=mode,
            query_batch_size=query_batch_size,
            reference_chunk_size=reference_chunk_size,
            query_reference_limits=query_reference_limits,
            query_regime_matrix=query_regime_matrix,
            reference_regime_matrix=reference_regime_matrix,
            regime_lambda=regime_lambda,
            feature_weights=feature_weights,
        )
    if query_reference_limits is not None:
        raise ValueError("query_reference_limits is only supported by the CUDA distance backend")

    max_workers = _resolve_max_workers(max_workers)
    all_indices = np.full((query_matrix.shape[0], max_k), -1, dtype=np.int64)
    all_distances = np.full((query_matrix.shape[0], max_k), np.inf, dtype=np.float64)
    effective_k = min(max_k, reference_matrix.shape[0])

    query_ranges = [
        (query_start, min(query_start + query_batch_size, query_matrix.shape[0]))
        for query_start in range(0, query_matrix.shape[0], query_batch_size)
    ]

    def process_query_range(query_range: tuple[int, int]) -> tuple[int, int, np.ndarray, np.ndarray]:
        query_start, query_end = query_range
        query_chunk = query_matrix[query_start:query_end]
        query_regime_chunk = (
            query_regime_matrix[query_start:query_end]
            if query_regime_matrix is not None and reference_regime_matrix is not None and regime_lambda > 0.0
            else None
        )
        best_distances = np.full((query_chunk.shape[0], effective_k), np.inf, dtype=np.float64)
        best_indices = np.full((query_chunk.shape[0], effective_k), -1, dtype=np.int64)

        for reference_start in range(0, reference_matrix.shape[0], reference_chunk_size):
            reference_end = min(reference_start + reference_chunk_size, reference_matrix.shape[0])
            reference_chunk = reference_matrix[reference_start:reference_end]
            chunk_distances = _distance_chunk(
                query_chunk,
                reference_chunk,
                mode=mode,
                feature_weights=feature_weights,
            )
            if query_regime_chunk is not None and reference_regime_matrix is not None:
                reference_regime_chunk = reference_regime_matrix[reference_start:reference_end]
                regime_penalty = _regime_penalty_chunk(
                    query_regime_chunk,
                    reference_regime_chunk,
                )
                if regime_penalty is not None:
                    chunk_distances = chunk_distances + float(regime_lambda) * regime_penalty
            chunk_indices = np.broadcast_to(
                reference_indices[reference_start:reference_end],
                chunk_distances.shape,
            )
            best_distances, best_indices = _update_topk(
                best_distances,
                best_indices,
                chunk_distances,
                chunk_indices,
                effective_k,
            )

        return query_start, query_end, best_indices, best_distances

    if max_workers == 1 or len(query_ranges) <= 1:
        results_iter = map(process_query_range, query_ranges)
    else:
        worker_count = min(max_workers, len(query_ranges))
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            results_iter = list(executor.map(process_query_range, query_ranges))

    for query_start, query_end, best_indices, best_distances in results_iter:
        all_indices[query_start:query_end, :effective_k] = best_indices
        all_distances[query_start:query_end, :effective_k] = best_distances

    return all_indices[:, :effective_k], all_distances[:, :effective_k]


def _vote_from_neighbor_labels(
    neighbor_labels: np.ndarray,
    *,
    k: int,
    vote_threshold: int,
    neighbor_distances: np.ndarray | None = None,
    vote_weighting: str = "uniform",
    vote_rule: str = "legacy_signed_sum",
) -> tuple[np.ndarray, np.ndarray]:
    if neighbor_labels.shape[1] == 0:
        return (
            np.full(neighbor_labels.shape[0], np.nan, dtype=np.float64),
            np.full(neighbor_labels.shape[0], np.nan, dtype=np.float64),
        )
    k_eff = min(k, neighbor_labels.shape[1])
    labels = neighbor_labels[:, :k_eff].astype(np.float64)
    if vote_weighting == "inverse_distance":
        if neighbor_distances is None:
            raise ValueError("neighbor_distances are required for inverse_distance voting")
        distances = neighbor_distances[:, :k_eff].astype(np.float64)
        weights = np.divide(1.0, distances + 1e-12, out=np.zeros_like(distances), where=np.isfinite(distances))
        weight_sums = weights.sum(axis=1, dtype=np.float64)
        raw_score = (labels * weights).sum(axis=1, dtype=np.float64)
        score = np.divide(raw_score, weight_sums, out=np.zeros_like(raw_score), where=weight_sums > 0.0)
    elif vote_weighting == "uniform":
        score = labels.sum(axis=1, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported vote_weighting: {vote_weighting}")
    if vote_rule == "legacy_signed_sum":
        prediction = np.where(score > vote_threshold, 1, np.where(score < -vote_threshold, -1, 0))
        return prediction.astype(np.float64), score
    if vote_rule != "class_vote":
        raise ValueError(f"Unsupported vote_rule: {vote_rule}")

    class_weights = np.zeros((labels.shape[0], len(CLASS_LABELS)), dtype=np.float64)
    for class_index, label in enumerate(CLASS_LABELS):
        mask = labels == float(label)
        if vote_weighting == "uniform":
            class_weights[:, class_index] = mask.sum(axis=1, dtype=np.float64)
        else:
            class_weights[:, class_index] = np.where(mask, weights, 0.0).sum(axis=1, dtype=np.float64)

    tie_break_rank = np.asarray(
        [
            0 if label == 0 else 1 if abs(label) == 1 else 2
            for label in CLASS_LABELS
        ],
        dtype=np.int64,
    )
    prediction = np.zeros(labels.shape[0], dtype=np.float64)
    confidence = np.zeros(labels.shape[0], dtype=np.float64)
    for row in range(labels.shape[0]):
        row_weights = class_weights[row]
        best_index = max(
            range(len(CLASS_LABELS)),
            key=lambda idx: (row_weights[idx], -tie_break_rank[idx], -abs(CLASS_LABELS[idx]), -CLASS_LABELS[idx]),
        )
        sorted_weights = np.sort(row_weights)[::-1]
        second_weight = float(sorted_weights[1]) if sorted_weights.size > 1 else 0.0
        prediction[row] = float(CLASS_LABELS[best_index])
        confidence[row] = float(row_weights[best_index] - second_weight)
    return prediction, confidence


def _static_topk_neighbors(
    X_reference: np.ndarray,
    X_query: np.ndarray,
    *,
    k: int,
    candidate_spacing: int,
    mode: str,
    query_batch_size: int,
    reference_chunk_size: int,
    max_workers: int = 1,
    distance_device: str = "cpu",
    reference_regime_matrix: np.ndarray | None = None,
    query_regime_matrix: np.ndarray | None = None,
    regime_lambda: float = 0.0,
    feature_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if candidate_spacing <= 0:
        raise ValueError("candidate_spacing must be positive")
    candidate_reference_indices = np.arange(X_reference.shape[0], dtype=np.int64)[::candidate_spacing]
    reference_matrix = X_reference[candidate_reference_indices]
    return _batched_topk_neighbors(
        X_query,
        reference_matrix,
        candidate_reference_indices,
        max_k=k,
        mode=mode,
        query_batch_size=query_batch_size,
        reference_chunk_size=reference_chunk_size,
        max_workers=max_workers,
        distance_device=distance_device,
        query_regime_matrix=query_regime_matrix,
        reference_regime_matrix=reference_regime_matrix,
        regime_lambda=regime_lambda,
        feature_weights=feature_weights,
    )


def _static_distance_predictions(
    X_reference: np.ndarray,
    y_reference: np.ndarray,
    X_query: np.ndarray,
    *,
    k: int,
    vote_threshold: int,
    candidate_spacing: int,
    mode: str,
    query_batch_size: int,
    reference_chunk_size: int,
    max_workers: int = 1,
    distance_device: str = "cpu",
    reference_regime_matrix: np.ndarray | None = None,
    query_regime_matrix: np.ndarray | None = None,
    regime_lambda: float = 0.0,
    feature_weights: np.ndarray | None = None,
    vote_weighting: str = "uniform",
    vote_rule: str = "legacy_signed_sum",
) -> tuple[np.ndarray, np.ndarray]:
    top_indices, top_distances = _static_topk_neighbors(
        X_reference,
        X_query,
        k=k,
        candidate_spacing=candidate_spacing,
        mode=mode,
        query_batch_size=query_batch_size,
        reference_chunk_size=reference_chunk_size,
        max_workers=max_workers,
        distance_device=distance_device,
        reference_regime_matrix=reference_regime_matrix,
        query_regime_matrix=query_regime_matrix,
        regime_lambda=regime_lambda,
        feature_weights=feature_weights,
    )
    if top_indices.shape[1] == 0:
        return (
            np.full(X_query.shape[0], np.nan, dtype=np.float64),
            np.full(X_query.shape[0], np.nan, dtype=np.float64),
        )
    neighbor_labels = y_reference[top_indices]
    return _vote_from_neighbor_labels(
        neighbor_labels,
        k=k,
        vote_threshold=vote_threshold,
        neighbor_distances=top_distances,
        vote_weighting=vote_weighting,
        vote_rule=vote_rule,
    )


def _walkforward_distance_predictions_serial(
    X: np.ndarray,
    y: np.ndarray,
    *,
    eval_positions: np.ndarray,
    k: int,
    vote_threshold: int,
    candidate_spacing: int,
    mode: str,
    reference_chunk_size: int,
    quiet: bool = False,
    distance_device: str = "cpu",
    regime_matrix: np.ndarray | None = None,
    regime_lambda: float = 0.0,
    feature_weights: np.ndarray | None = None,
    vote_weighting: str = "uniform",
    vote_rule: str = "legacy_signed_sum",
) -> tuple[np.ndarray, np.ndarray]:
    predictions = np.full(eval_positions.shape[0], np.nan, dtype=np.float64)
    scores = np.full(eval_positions.shape[0], np.nan, dtype=np.float64)
    total = eval_positions.shape[0]
    report_every = max(1, total // 10)
    for offset, position in enumerate(eval_positions):
        if not quiet and offset > 0 and offset % report_every == 0:
            with _WALKFORWARD_PROGRESS_LOCK:
                print(f"[train]    walkforward {offset}/{total} positions...", flush=True)
        candidate_positions = np.arange(position, dtype=np.int64)[::candidate_spacing]
        if candidate_positions.size == 0:
            continue
        query = X[position:position + 1]
        reference = X[candidate_positions]
        query_regime = (
            regime_matrix[position:position + 1]
            if regime_matrix is not None and regime_lambda > 0.0
            else None
        )
        reference_regime = (
            regime_matrix[candidate_positions]
            if regime_matrix is not None and regime_lambda > 0.0
            else None
        )
        top_indices, top_distances = _batched_topk_neighbors(
            query,
            reference,
            candidate_positions,
            max_k=k,
            mode=mode,
            query_batch_size=1,
            reference_chunk_size=reference_chunk_size,
            max_workers=1,
            distance_device=distance_device,
            query_regime_matrix=query_regime,
            reference_regime_matrix=reference_regime,
            regime_lambda=regime_lambda,
            feature_weights=feature_weights,
        )
        neighbor_labels = y[top_indices]
        prediction, score = _vote_from_neighbor_labels(
            neighbor_labels,
            k=k,
            vote_threshold=vote_threshold,
            neighbor_distances=top_distances,
            vote_weighting=vote_weighting,
            vote_rule=vote_rule,
        )
        predictions[offset] = prediction[0]
        scores[offset] = score[0]
    return predictions, scores


def _vote_walkforward_neighbors(
    y: np.ndarray,
    top_indices: np.ndarray,
    top_distances: np.ndarray,
    *,
    k: int,
    vote_threshold: int,
    vote_weighting: str = "uniform",
    vote_rule: str = "legacy_signed_sum",
) -> tuple[np.ndarray, np.ndarray]:
    predictions = np.full(top_indices.shape[0], np.nan, dtype=np.float64)
    scores = np.full(top_indices.shape[0], np.nan, dtype=np.float64)
    for row in range(top_indices.shape[0]):
        valid = (top_indices[row] >= 0) & np.isfinite(top_distances[row])
        if not valid.any():
            continue
        neighbor_labels = y[top_indices[row, valid]][np.newaxis, :]
        prediction, score = _vote_from_neighbor_labels(
            neighbor_labels,
            k=k,
            vote_threshold=vote_threshold,
            neighbor_distances=top_distances[row, valid][np.newaxis, :],
            vote_weighting=vote_weighting,
            vote_rule=vote_rule,
        )
        predictions[row] = prediction[0]
        scores[row] = score[0]
    return predictions, scores


def _walkforward_topk_neighbors_cuda(
    X: np.ndarray,
    *,
    eval_positions: np.ndarray,
    k: int,
    candidate_spacing: int,
    mode: str,
    query_batch_size: int,
    reference_chunk_size: int,
    quiet: bool = False,
    regime_matrix: np.ndarray | None = None,
    regime_lambda: float = 0.0,
    feature_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    top_indices_all = np.full((eval_positions.shape[0], k), -1, dtype=np.int64)
    top_distances_all = np.full((eval_positions.shape[0], k), np.inf, dtype=np.float64)
    total = eval_positions.shape[0]
    report_every = max(1, total // 10)
    for start in range(0, total, query_batch_size):
        if not quiet and start > 0 and start % report_every == 0:
            with _WALKFORWARD_PROGRESS_LOCK:
                print(f"[train]    walkforward {start}/{total} positions...", flush=True)
        end = min(start + query_batch_size, total)
        chunk_positions = eval_positions[start:end]
        max_position = int(chunk_positions.max(initial=0))
        candidate_positions = np.arange(max_position, dtype=np.int64)[::candidate_spacing]
        if candidate_positions.size == 0:
            continue
        query_regime = (
            regime_matrix[chunk_positions]
            if regime_matrix is not None and regime_lambda > 0.0
            else None
        )
        reference_regime = (
            regime_matrix[candidate_positions]
            if regime_matrix is not None and regime_lambda > 0.0
            else None
        )
        top_indices, top_distances = _batched_topk_neighbors(
            X[chunk_positions],
            X[candidate_positions],
            candidate_positions,
            max_k=k,
            mode=mode,
            query_batch_size=query_batch_size,
            reference_chunk_size=reference_chunk_size,
            max_workers=1,
            distance_device="cuda",
            query_reference_limits=chunk_positions,
            query_regime_matrix=query_regime,
            reference_regime_matrix=reference_regime,
            regime_lambda=regime_lambda,
            feature_weights=feature_weights,
        )
        top_indices_all[start:end, :top_indices.shape[1]] = top_indices
        top_distances_all[start:end, :top_distances.shape[1]] = top_distances
    top_indices_all[~np.isfinite(top_distances_all)] = -1
    return top_indices_all, top_distances_all


def _walkforward_distance_predictions_cuda(
    X: np.ndarray,
    y: np.ndarray,
    *,
    eval_positions: np.ndarray,
    k: int,
    vote_threshold: int,
    candidate_spacing: int,
    mode: str,
    query_batch_size: int,
    reference_chunk_size: int,
    quiet: bool = False,
    regime_matrix: np.ndarray | None = None,
    regime_lambda: float = 0.0,
    feature_weights: np.ndarray | None = None,
    vote_weighting: str = "uniform",
    vote_rule: str = "legacy_signed_sum",
) -> tuple[np.ndarray, np.ndarray]:
    top_indices, top_distances = _walkforward_topk_neighbors_cuda(
        X,
        eval_positions=eval_positions,
        k=k,
        candidate_spacing=candidate_spacing,
        mode=mode,
        query_batch_size=query_batch_size,
        reference_chunk_size=reference_chunk_size,
        quiet=quiet,
        regime_matrix=regime_matrix,
        regime_lambda=regime_lambda,
        feature_weights=feature_weights,
    )
    return _vote_walkforward_neighbors(
        y,
        top_indices,
        top_distances,
        k=k,
        vote_threshold=vote_threshold,
        vote_weighting=vote_weighting,
        vote_rule=vote_rule,
    )


def _walkforward_distance_predictions(
    X: np.ndarray,
    y: np.ndarray,
    *,
    eval_positions: np.ndarray,
    k: int,
    vote_threshold: int,
    candidate_spacing: int,
    mode: str,
    reference_chunk_size: int,
    query_batch_size: int = 32,
    max_workers: int = 1,
    quiet: bool = False,
    distance_device: str = "cpu",
    regime_matrix: np.ndarray | None = None,
    regime_lambda: float = 0.0,
    feature_weights: np.ndarray | None = None,
    vote_weighting: str = "uniform",
    vote_rule: str = "legacy_signed_sum",
) -> tuple[np.ndarray, np.ndarray]:
    backend = _resolve_distance_backend(distance_device)
    if backend.resolved_device == "cuda":
        return _walkforward_distance_predictions_cuda(
            X,
            y,
            eval_positions=eval_positions,
            k=k,
            vote_threshold=vote_threshold,
            candidate_spacing=candidate_spacing,
            mode=mode,
            query_batch_size=query_batch_size,
            reference_chunk_size=reference_chunk_size,
            quiet=quiet,
            regime_matrix=regime_matrix,
            regime_lambda=regime_lambda,
            feature_weights=feature_weights,
            vote_weighting=vote_weighting,
            vote_rule=vote_rule,
        )

    max_workers = _resolve_max_workers(max_workers)
    if max_workers == 1 or eval_positions.shape[0] <= 1:
        return _walkforward_distance_predictions_serial(
            X,
            y,
            eval_positions=eval_positions,
            k=k,
            vote_threshold=vote_threshold,
            candidate_spacing=candidate_spacing,
            mode=mode,
            reference_chunk_size=reference_chunk_size,
            quiet=quiet,
            distance_device=backend.resolved_device,
            regime_matrix=regime_matrix,
            regime_lambda=regime_lambda,
            feature_weights=feature_weights,
            vote_weighting=vote_weighting,
            vote_rule=vote_rule,
        )

    chunks = [
        chunk
        for chunk in np.array_split(eval_positions, min(max_workers, eval_positions.shape[0]))
        if chunk.size > 0
    ]

    def process_chunk(chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return _walkforward_distance_predictions_serial(
            X,
            y,
            eval_positions=chunk,
            k=k,
            vote_threshold=vote_threshold,
            candidate_spacing=candidate_spacing,
            mode=mode,
            reference_chunk_size=reference_chunk_size,
            quiet=quiet,
            distance_device=backend.resolved_device,
            regime_matrix=regime_matrix,
            regime_lambda=regime_lambda,
            feature_weights=feature_weights,
            vote_weighting=vote_weighting,
            vote_rule=vote_rule,
        )

    with ThreadPoolExecutor(max_workers=min(max_workers, len(chunks))) as executor:
        results = list(executor.map(process_chunk, chunks))

    predictions = np.concatenate([prediction for prediction, _ in results])
    scores = np.concatenate([score for _, score in results])
    return predictions, scores


def _majority_class(y: np.ndarray) -> int:
    counts = {label: int((y == label).sum()) for label in CLASS_LABELS}
    return max(CLASS_LABELS, key=lambda label: (counts[label], -abs(label), -label))


def _persistence_predictions(y_true: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    predictions = np.full(y_true.shape[0], np.nan, dtype=np.float64)
    scores = np.full(y_true.shape[0], np.nan, dtype=np.float64)
    if y_true.shape[0] <= 1:
        return predictions, scores
    predictions[1:] = y_true[:-1]
    scores[1:] = y_true[:-1]
    return predictions, scores


def _metric_value(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size == 0:
        return float("nan")
    if name == "accuracy":
        return float((y_true == y_pred).mean())
    if name == "balanced_accuracy":
        recalls: list[float] = []
        for label in CLASS_LABELS:
            mask = y_true == label
            recalls.append(float((y_pred[mask] == label).mean()) if mask.any() else 0.0)
        return float(np.mean(recalls))
    if name == "macro_f1":
        values = [_binary_f1_for_label(y_true, y_pred, label) for label in CLASS_LABELS]
        return float(np.mean(values))
    if name == "weighted_f1":
        supports = np.array([(y_true == label).sum() for label in CLASS_LABELS], dtype=np.float64)
        total = supports.sum()
        if total <= 0:
            return float("nan")
        values = np.array([_binary_f1_for_label(y_true, y_pred, label) for label in CLASS_LABELS], dtype=np.float64)
        return float(np.sum(values * supports) / total)
    if name == "mcc":
        confusion = confusion_matrix_counts(y_true, y_pred)
        values = confusion.to_numpy(dtype=np.float64)
        total = values.sum()
        if total <= 0:
            return float("nan")
        trace = np.trace(values)
        row_sums = values.sum(axis=1)
        col_sums = values.sum(axis=0)
        cov_ytyp = trace * total - np.dot(row_sums, col_sums)
        cov_ypyp = total * total - np.dot(col_sums, col_sums)
        cov_ytyt = total * total - np.dot(row_sums, row_sums)
        denom = math.sqrt(max(cov_ytyt * cov_ypyp, 0.0))
        return float(cov_ytyp / denom) if denom > 0.0 else 0.0
    if name == "cohen_kappa":
        confusion = confusion_matrix_counts(y_true, y_pred).to_numpy(dtype=np.float64)
        total = confusion.sum()
        if total <= 0:
            return float("nan")
        po = np.trace(confusion) / total
        pe = np.dot(confusion.sum(axis=1), confusion.sum(axis=0)) / (total * total)
        denom = 1.0 - pe
        return float((po - pe) / denom) if denom != 0.0 else 0.0
    raise ValueError(f"Unsupported metric: {name}")


def _binary_precision_recall_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label: int,
) -> tuple[float, float, float]:
    true_positive = float(((y_true == label) & (y_pred == label)).sum())
    false_positive = float(((y_true != label) & (y_pred == label)).sum())
    false_negative = float(((y_true == label) & (y_pred != label)).sum())
    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) > 0 else 0.0
    recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) > 0 else 0.0
    if precision + recall == 0.0:
        f1 = 0.0
    else:
        f1 = 2.0 * precision * recall / (precision + recall)
    return precision, recall, f1


def _binary_f1_for_label(y_true: np.ndarray, y_pred: np.ndarray, label: int) -> float:
    return _binary_precision_recall_f1(y_true, y_pred, label)[2]


def confusion_matrix_counts(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    matrix = np.zeros((len(CLASS_LABELS), len(CLASS_LABELS)), dtype=np.int64)
    for i, actual in enumerate(CLASS_LABELS):
        for j, predicted in enumerate(CLASS_LABELS):
            matrix[i, j] = int(((y_true == actual) & (y_pred == predicted)).sum())
    return pd.DataFrame(
        matrix,
        index=pd.Index(CLASS_LABELS, name="actual"),
        columns=pd.Index(CLASS_LABELS, name="predicted"),
    )


def compute_classification_metrics(
    frame: pd.DataFrame,
    *,
    stage: str,
    target: str,
    model: str,
    feature_set: str | None,
    evaluation_mode: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    total_rows = int(len(frame.index))
    covered = frame["y_pred"].notna()
    covered_frame = frame.loc[covered].copy()
    metrics: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []

    base = {
        "stage": stage,
        "target": target,
        "model": model,
        "feature_set": feature_set or "",
        "evaluation_mode": evaluation_mode,
    }

    metrics.append({**base, "metric_name": "rows_total", "metric_value": float(total_rows)})
    metrics.append({**base, "metric_name": "rows_predicted", "metric_value": float(int(covered.sum()))})
    metrics.append(
        {
            **base,
            "metric_name": "prediction_coverage",
            "metric_value": float(covered.mean()) if total_rows > 0 else float("nan"),
        }
    )

    if covered_frame.empty:
        return metrics, confusion_rows

    y_true = covered_frame["y_true"].astype(int).to_numpy()
    y_pred = covered_frame["y_pred"].astype(int).to_numpy()
    for metric_name in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "mcc", "cohen_kappa"):
        metrics.append(
            {**base, "metric_name": metric_name, "metric_value": _metric_value(metric_name, y_true, y_pred)}
        )

    metrics.append(
        {
            **base,
            "metric_name": "non_neutral_prediction_rate",
            "metric_value": float((y_pred != 0).mean()),
        }
    )

    for label in CLASS_LABELS:
        precision, recall, f1 = _binary_precision_recall_f1(y_true, y_pred, label)
        support = int((y_true == label).sum())
        metrics.extend(
            [
                {**base, "metric_name": f"class_{label}_precision", "metric_value": float(precision)},
                {**base, "metric_name": f"class_{label}_recall", "metric_value": float(recall)},
                {**base, "metric_name": f"class_{label}_f1", "metric_value": float(f1)},
                {**base, "metric_name": f"class_{label}_support", "metric_value": float(support)},
            ]
        )

    confusion = confusion_matrix_counts(y_true, y_pred)
    for actual in CLASS_LABELS:
        for predicted in CLASS_LABELS:
            confusion_rows.append(
                {
                    **base,
                    "actual": actual,
                    "predicted": predicted,
                    "count": int(confusion.loc[actual, predicted]),
                }
            )
    return metrics, confusion_rows


def _dte_bucket(series: pd.Series) -> pd.Series:
    return np.where(series <= 0, "0", np.where(series <= 1, "1", "2+"))


def _time_bucket(series: pd.Series) -> pd.Series:
    return np.where(series <= 59, "open", np.where(series <= 179, "mid", "late"))


def compute_return_diagnostics(
    frame: pd.DataFrame,
    *,
    stage: str,
    target: str,
    model: str,
    feature_set: str | None,
    tau: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    covered = frame.loc[frame["y_pred"].notna()].copy()
    if covered.empty:
        return [], []

    covered["gross_signal_return"] = covered["y_pred"].astype(float) * covered["next_ret"].astype(float)
    covered["month"] = covered["trade_date"].astype(str).str.slice(0, 7)
    covered["dte_bucket"] = _dte_bucket(pd.to_numeric(covered["dte_numeric"], errors="coerce"))
    covered["time_bucket"] = _time_bucket(pd.to_numeric(covered["minute_index"], errors="coerce"))
    covered["weekday_bucket"] = covered["weekday_numeric"].astype(int).astype(str)

    base = {
        "stage": stage,
        "target": target,
        "model": model,
        "feature_set": feature_set or "",
    }

    by_prediction: list[dict[str, Any]] = []
    for predicted_label, group in covered.groupby("y_pred", sort=True):
        non_neutral = group[group["y_pred"] != 0]
        directional_hit = (
            float((np.sign(non_neutral["y_pred"]) == np.sign(non_neutral["next_ret"])).mean())
            if not non_neutral.empty
            else float("nan")
        )
        neutral_group = group[group["y_pred"] == 0]
        neutral_hit = (
            float((neutral_group["next_ret"].abs() <= tau).mean())
            if not neutral_group.empty
            else float("nan")
        )
        by_prediction.append(
            {
                **base,
                "diagnostic_type": "predicted_class",
                "segment_value": str(int(predicted_label)),
                "rows": int(len(group.index)),
                "avg_next_ret": float(group["next_ret"].mean()),
                "median_next_ret": float(group["next_ret"].median()),
                "avg_gross_signal_return": float(group["gross_signal_return"].mean()),
                "directional_hit_rate": directional_hit,
                "neutral_hit_rate": neutral_hit,
            }
        )

    segment_rows: list[dict[str, Any]] = []
    for segment_name in ("dte_bucket", "weekday_bucket", "time_bucket", "month"):
        for segment_value, group in covered.groupby(segment_name, sort=True):
            y_true = group["y_true"].astype(int).to_numpy()
            y_pred = group["y_pred"].astype(int).to_numpy()
            segment_rows.append(
                {
                    **base,
                    "diagnostic_type": segment_name,
                    "segment_value": str(segment_value),
                    "rows": int(len(group.index)),
                    "accuracy": _metric_value("accuracy", y_true, y_pred),
                    "macro_f1": _metric_value("macro_f1", y_true, y_pred),
                    "avg_gross_signal_return": float(group["gross_signal_return"].mean()),
                    "non_neutral_prediction_rate": float((y_pred != 0).mean()),
                }
            )
    return by_prediction, segment_rows


def _prediction_frame(
    source: pd.DataFrame,
    *,
    stage: str,
    target: str,
    model: str,
    feature_set: str | None,
    evaluation_mode: str,
    y_pred: np.ndarray,
    score: np.ndarray,
    candidate_spacing: int | None,
    k: int | None,
    vote_threshold: int | None,
    model_family: str | None = None,
    feature_bundle: str | None = None,
    vote_rule: str | None = None,
    stack_source: str | None = None,
    confidence_score: np.ndarray | None = None,
) -> pd.DataFrame:
    frame = source[
        [
            "DateTime",
            "trade_date",
            "minute_index",
            "split",
            "dte_numeric",
            "weekday_numeric",
            "next_ret",
            "y_true",
        ]
    ].copy()
    frame["stage"] = stage
    frame["target"] = target
    frame["model"] = model
    frame["feature_set"] = feature_set or ""
    frame["evaluation_mode"] = evaluation_mode
    frame["candidate_spacing"] = np.nan if candidate_spacing is None else candidate_spacing
    frame["k"] = np.nan if k is None else k
    frame["vote_threshold"] = np.nan if vote_threshold is None else vote_threshold
    frame["y_pred"] = y_pred
    frame["score"] = score
    frame["model_family"] = model_family or ""
    frame["feature_bundle"] = feature_bundle or frame["feature_set"]
    frame["vote_rule"] = vote_rule or ""
    frame["stack_source"] = stack_source or ""
    frame["confidence_score"] = score if confidence_score is None else confidence_score
    return frame


def _prepare_target_frame(
    frame: pd.DataFrame,
    *,
    feature_columns: list[str],
    target: str,
) -> pd.DataFrame:
    config = TARGET_CONFIG[target]
    label_column = config["label_column"]
    next_ret_column = config["next_ret_column"]
    required_columns = [
        "DateTime",
        "trade_date",
        "minute_index",
        "split",
        "dte_numeric",
        "weekday_numeric",
        next_ret_column,
        label_column,
        *feature_columns,
    ]
    work = frame[required_columns].copy()
    work = work.loc[work[label_column].notna()].reset_index(drop=True)
    for column in feature_columns:
        if not np.isfinite(pd.to_numeric(work[column], errors="coerce")).all():
            raise ValueError(f"Feature column {column} contains non-finite values in target frame")
    work = work.rename(
        columns={
            label_column: "y_true",
            next_ret_column: "next_ret",
        }
    )
    work["y_true"] = work["y_true"].astype(int)
    return work


def _row_identity_frame(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[["DateTime", "trade_date", "minute_index", "split"]].reset_index(drop=True)


def _same_row_identity(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    return _row_identity_frame(left).equals(_row_identity_frame(right))


def _validation_grid_rows_from_neighbor_labels(
    *,
    neighbor_labels: np.ndarray,
    y_validation: np.ndarray,
    target: str,
    feature_set_name: str,
    candidate_spacing: int,
    k_grid: list[int],
    vote_threshold_grid: list[int],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for k in k_grid:
        for vote_threshold in vote_threshold_grid:
            y_pred, _ = _vote_from_neighbor_labels(
                neighbor_labels,
                k=k,
                vote_threshold=vote_threshold,
            )
            covered = ~np.isnan(y_pred)
            if not covered.any():
                macro_f1 = float("nan")
                balanced_accuracy = float("nan")
            else:
                macro_f1 = _metric_value(
                    "macro_f1",
                    y_validation[covered],
                    y_pred[covered].astype(int),
                )
                balanced_accuracy = _metric_value(
                    "balanced_accuracy",
                    y_validation[covered],
                    y_pred[covered].astype(int),
                )
            rows.append(
                {
                    "target": target,
                    "feature_set": feature_set_name,
                    "distance_mode": "lorentzian",
                    "candidate_spacing": candidate_spacing,
                    "k": k,
                    "vote_threshold": vote_threshold,
                    "macro_f1": macro_f1,
                    "balanced_accuracy": balanced_accuracy,
                }
            )
    return rows


def _build_validation_grid_for_target(
    frame: pd.DataFrame,
    *,
    feature_columns: list[str],
    target: str,
    feature_set_name: str,
    k_grid: list[int],
    vote_threshold_grid: list[int],
    candidate_spacing_grid: list[int],
    query_batch_size: int,
    reference_chunk_size: int,
    max_workers: int = 1,
    distance_device: str = "cpu",
) -> pd.DataFrame:
    target_work = _prepare_target_frame(frame, feature_columns=feature_columns, target=target)
    train_mask = target_work["split"] == "train"
    validation_mask = target_work["split"] == "validation"
    X_train = target_work.loc[train_mask, feature_columns].to_numpy(dtype=np.float32)
    y_train = target_work.loc[train_mask, "y_true"].astype(int).to_numpy()
    X_validation = target_work.loc[validation_mask, feature_columns].to_numpy(dtype=np.float32)
    y_validation = target_work.loc[validation_mask, "y_true"].astype(int).to_numpy()

    if X_train.shape[0] == 0 or X_validation.shape[0] == 0:
        raise ValueError(f"Training and validation rows are required for target {target} model selection")

    validation_grid_rows: list[dict[str, Any]] = []
    distance_backend = _resolve_distance_backend(distance_device)
    if distance_backend.resolved_device == "cuda":
        top_indices_by_spacing = _batched_topk_neighbors_for_candidate_spacings_cuda(
            X_validation,
            X_train,
            candidate_spacing_grid,
            max_k=max(k_grid),
            mode="lorentzian",
            query_batch_size=query_batch_size,
            reference_chunk_size=reference_chunk_size,
        )
        for candidate_spacing in candidate_spacing_grid:
            top_indices, _ = top_indices_by_spacing[candidate_spacing]
            validation_grid_rows.extend(
                _validation_grid_rows_from_neighbor_labels(
                    neighbor_labels=y_train[top_indices],
                    y_validation=y_validation,
                    target=target,
                    feature_set_name=feature_set_name,
                    candidate_spacing=candidate_spacing,
                    k_grid=k_grid,
                    vote_threshold_grid=vote_threshold_grid,
                )
            )
        return pd.DataFrame.from_records(validation_grid_rows)

    for candidate_spacing in candidate_spacing_grid:
        candidate_indices = np.arange(X_train.shape[0], dtype=np.int64)[::candidate_spacing]
        top_indices, _ = _batched_topk_neighbors(
            X_validation,
            X_train[candidate_indices],
            candidate_indices,
            max_k=max(k_grid),
            mode="lorentzian",
            query_batch_size=query_batch_size,
            reference_chunk_size=reference_chunk_size,
            max_workers=max_workers,
            distance_device=distance_device,
        )
        neighbor_labels = y_train[top_indices]
        validation_grid_rows.extend(
            _validation_grid_rows_from_neighbor_labels(
                neighbor_labels=neighbor_labels,
                y_validation=y_validation,
                target=target,
                feature_set_name=feature_set_name,
                candidate_spacing=candidate_spacing,
                k_grid=k_grid,
                vote_threshold_grid=vote_threshold_grid,
            )
        )
    return pd.DataFrame.from_records(validation_grid_rows)


def _build_validation_grids_for_targets(
    frame: pd.DataFrame,
    *,
    feature_columns: list[str],
    targets: tuple[str, ...],
    feature_set_name: str,
    k_grid: list[int],
    vote_threshold_grid: list[int],
    candidate_spacing_grid: list[int],
    query_batch_size: int,
    reference_chunk_size: int,
    max_workers: int = 1,
    distance_device: str = "cpu",
    quiet: bool = False,
) -> pd.DataFrame:
    target_frames = {
        target: _prepare_target_frame(frame, feature_columns=feature_columns, target=target)
        for target in targets
    }
    split_frames = {
        target: {
            "train": target_frame.loc[target_frame["split"] == "train"].reset_index(drop=True),
            "validation": target_frame.loc[target_frame["split"] == "validation"].reset_index(drop=True),
        }
        for target, target_frame in target_frames.items()
    }
    for target, frames_by_split in split_frames.items():
        if frames_by_split["train"].empty or frames_by_split["validation"].empty:
            raise ValueError(f"Training and validation rows are required for target {target} model selection")

    reference_target = targets[0]
    can_reuse_neighbors = all(
        _same_row_identity(split_frames[reference_target]["train"], split_frames[target]["train"])
        and _same_row_identity(split_frames[reference_target]["validation"], split_frames[target]["validation"])
        for target in targets[1:]
    )
    if not can_reuse_neighbors:
        return pd.concat(
            [
                _build_validation_grid_for_target(
                    frame,
                    feature_columns=feature_columns,
                    target=target,
                    feature_set_name=feature_set_name,
                    k_grid=k_grid,
                    vote_threshold_grid=vote_threshold_grid,
                    candidate_spacing_grid=candidate_spacing_grid,
                    query_batch_size=query_batch_size,
                    reference_chunk_size=reference_chunk_size,
                    max_workers=max_workers,
                    distance_device=distance_device,
                )
                for target in targets
            ],
            ignore_index=True,
        )

    reference_train = split_frames[reference_target]["train"]
    reference_validation = split_frames[reference_target]["validation"]
    X_train = reference_train.loc[:, feature_columns].to_numpy(dtype=np.float32)
    X_validation = reference_validation.loc[:, feature_columns].to_numpy(dtype=np.float32)

    validation_grid_rows: list[dict[str, Any]] = []
    distance_backend = _resolve_distance_backend(distance_device)
    if distance_backend.resolved_device == "cuda":
        top_indices_by_spacing = _batched_topk_neighbors_for_candidate_spacings_cuda(
            X_validation,
            X_train,
            candidate_spacing_grid,
            max_k=max(k_grid),
            mode="lorentzian",
            query_batch_size=query_batch_size,
            reference_chunk_size=reference_chunk_size,
        )
        for candidate_spacing in candidate_spacing_grid:
            _train_log(f"  candidate_spacing={candidate_spacing} (max_k={max(k_grid)})", quiet)
            top_indices, _ = top_indices_by_spacing[candidate_spacing]
            for target in targets:
                y_train = split_frames[target]["train"]["y_true"].astype(int).to_numpy()
                y_validation = split_frames[target]["validation"]["y_true"].astype(int).to_numpy()
                validation_grid_rows.extend(
                    _validation_grid_rows_from_neighbor_labels(
                        neighbor_labels=y_train[top_indices],
                        y_validation=y_validation,
                        target=target,
                        feature_set_name=feature_set_name,
                        candidate_spacing=candidate_spacing,
                        k_grid=k_grid,
                        vote_threshold_grid=vote_threshold_grid,
                    )
                )
        return pd.DataFrame.from_records(validation_grid_rows)

    for candidate_spacing in candidate_spacing_grid:
        _train_log(f"  candidate_spacing={candidate_spacing} (max_k={max(k_grid)})", quiet)
        candidate_indices = np.arange(X_train.shape[0], dtype=np.int64)[::candidate_spacing]
        top_indices, _ = _batched_topk_neighbors(
            X_validation,
            X_train[candidate_indices],
            candidate_indices,
            max_k=max(k_grid),
            mode="lorentzian",
            query_batch_size=query_batch_size,
            reference_chunk_size=reference_chunk_size,
            max_workers=max_workers,
            distance_device=distance_device,
        )
        for target in targets:
            y_train = split_frames[target]["train"]["y_true"].astype(int).to_numpy()
            y_validation = split_frames[target]["validation"]["y_true"].astype(int).to_numpy()
            validation_grid_rows.extend(
                _validation_grid_rows_from_neighbor_labels(
                    neighbor_labels=y_train[top_indices],
                    y_validation=y_validation,
                    target=target,
                    feature_set_name=feature_set_name,
                    candidate_spacing=candidate_spacing,
                    k_grid=k_grid,
                    vote_threshold_grid=vote_threshold_grid,
                )
            )
    return pd.DataFrame.from_records(validation_grid_rows)


def _select_best_validation_config(grid: pd.DataFrame, target: str) -> dict[str, Any]:
    target_rows = grid.loc[grid["target"] == target].copy()
    if target_rows.empty:
        raise ValueError(f"No validation grid rows found for target {target}")
    ordered = target_rows.sort_values(
        by=["macro_f1", "balanced_accuracy", "k"],
        ascending=[False, False, True],
        kind="stable",
    ).reset_index(drop=True)
    best = ordered.iloc[0]
    return {
        "target": target,
        "model": "lorentzian_knn",
        "feature_set": str(best["feature_set"]),
        "distance_mode": "lorentzian",
        "candidate_spacing": int(best["candidate_spacing"]),
        "k": int(best["k"]),
        "vote_threshold": int(best["vote_threshold"]),
        "validation_macro_f1": float(best["macro_f1"]),
        "validation_balanced_accuracy": float(best["balanced_accuracy"]),
    }


def _metrics_to_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=sorted(REQUIRED_METRIC_COLUMNS))
    return pd.DataFrame.from_records(rows)


def _model_artifact(
    *,
    selected_config: dict[str, Any],
    feature_columns: list[str],
    reference_frame: pd.DataFrame,
) -> dict[str, Any]:
    return {
        "selected_config": selected_config,
        "feature_columns": feature_columns,
        "reference_matrix": reference_frame[feature_columns].to_numpy(dtype=np.float32, copy=True),
        "reference_labels": reference_frame["y_true"].astype(np.int8).to_numpy(copy=True),
        "reference_metadata": reference_frame[["DateTime", "trade_date", "minute_index", "split"]].to_dict("records"),
    }


def _run_summary_markdown(
    *,
    run_id: str,
    freeze_report: dict[str, Any],
    selected_models: dict[str, Any],
    metrics_frame: pd.DataFrame,
) -> str:
    lines = [
        f"# Lorentzian V1 Run `{run_id}`",
        "",
        f"- Dataset rows: {freeze_report['summary']['rows']}",
        f"- Train / validation / test rows: {freeze_report['summary']['train_rows']} / "
        f"{freeze_report['summary']['validation_rows']} / {freeze_report['summary']['test_rows']}",
        "",
        "## Selected Models",
    ]
    for target in ("call", "put"):
        selected = selected_models[target]
        lines.append(
            f"- `{target}`: feature_set=`{selected['feature_set']}`, k=`{selected['k']}`, "
            f"vote_threshold=`{selected['vote_threshold']}`, candidate_spacing=`{selected['candidate_spacing']}`"
        )
    lines.append("")
    lines.append("## Headline Metrics")
    for stage in ("validation", "test_primary"):
        for target in ("call", "put"):
            subset = metrics_frame[
                (metrics_frame["stage"] == stage)
                & (metrics_frame["target"] == target)
                & (metrics_frame["model"] == "lorentzian_knn")
                & (metrics_frame["metric_name"].isin(["macro_f1", "balanced_accuracy", "accuracy"]))
            ]
            if subset.empty:
                continue
            pieces = ", ".join(
                f"{row.metric_name}={row.metric_value:.6f}"
                for row in subset.itertuples()
            )
            lines.append(f"- `{stage}` / `{target}`: {pieces}")
    lines.append("")
    lines.append("## Freeze")
    lines.append(
        f"- Manifest hash: `{freeze_report['manifest_sha256'][:12]}`"
    )
    lines.append(
        f"- Thresholds: tau_call=`{freeze_report['label_thresholds']['tau_call']:.10f}`, "
        f"tau_put=`{freeze_report['label_thresholds']['tau_put']:.10f}`"
    )
    return "\n".join(lines) + "\n"


def _sanitize_filename_part(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in value)
    return cleaned.strip("_") or "default"


def _write_stage_sliced_artifacts(
    run_root: Path,
    metrics_frame: pd.DataFrame,
    predictions_frame: pd.DataFrame,
    confusion_frame: pd.DataFrame,
) -> None:
    train_metrics = metrics_frame[metrics_frame["stage"].astype(str).str.startswith("train")].copy()
    validation_metrics = metrics_frame[metrics_frame["stage"] == "validation"].copy()
    test_metrics = metrics_frame[metrics_frame["stage"].isin(["test_primary", "test_train_only"])].copy()
    train_metrics.to_csv(run_root / METRICS_TRAIN_FILENAME, index=False)
    validation_metrics.to_csv(run_root / METRICS_VALIDATION_FILENAME, index=False)
    test_metrics.to_csv(run_root / METRICS_TEST_FILENAME, index=False)

    train_predictions = predictions_frame[predictions_frame["stage"].astype(str).str.startswith("train")].copy()
    validation_predictions = predictions_frame[predictions_frame["stage"] == "validation"].copy()
    test_primary_predictions = predictions_frame[predictions_frame["stage"] == "test_primary"].copy()
    test_train_only_predictions = predictions_frame[predictions_frame["stage"] == "test_train_only"].copy()
    train_predictions.to_csv(run_root / PREDICTIONS_TRAIN_FILENAME, index=False)
    validation_predictions.to_csv(run_root / PREDICTIONS_VALIDATION_FILENAME, index=False)
    test_primary_predictions.to_csv(run_root / PREDICTIONS_TEST_PRIMARY_FILENAME, index=False)
    test_train_only_predictions.to_csv(run_root / PREDICTIONS_TEST_TRAIN_ONLY_FILENAME, index=False)

    confusion_dir = run_root / CONFUSION_MATRICES_DIRNAME
    confusion_dir.mkdir(parents=True, exist_ok=True)
    if not confusion_frame.empty:
        for (stage, target, model, feature_set), group in confusion_frame.groupby(
            ["stage", "target", "model", "feature_set"],
            sort=True,
        ):
            filename = (
                f"{_sanitize_filename_part(str(stage))}__"
                f"{_sanitize_filename_part(str(target))}__"
                f"{_sanitize_filename_part(str(model))}__"
                f"{_sanitize_filename_part(str(feature_set) or 'default')}.csv"
            )
            group.to_csv(confusion_dir / filename, index=False)


def _append_generalization_gap_metrics(metrics_frame: pd.DataFrame) -> pd.DataFrame:
    if metrics_frame.empty:
        return metrics_frame

    rows: list[dict[str, Any]] = []
    key_columns = ["target", "model", "feature_set"]
    metric_names = ["accuracy", "balanced_accuracy", "macro_f1"]
    grouped = metrics_frame.groupby(key_columns, dropna=False, sort=False)
    for key_values, group in grouped:
        key_dict = dict(zip(key_columns, key_values))
        if "train_walkforward" in set(group["stage"]):
            train_stage = "train_walkforward"
        elif "train_fit" in set(group["stage"]):
            train_stage = "train_fit"
        else:
            continue
        for eval_stage in ("validation", "test_primary", "test_train_only"):
            eval_group = group[group["stage"] == eval_stage]
            if eval_group.empty:
                continue
            evaluation_mode = str(eval_group["evaluation_mode"].iloc[0])
            for metric_name in metric_names:
                train_values = group[
                    (group["stage"] == train_stage) & (group["metric_name"] == metric_name)
                ]["metric_value"]
                eval_values = eval_group[eval_group["metric_name"] == metric_name]["metric_value"]
                if train_values.empty or eval_values.empty:
                    continue
                rows.append(
                    {
                        **key_dict,
                        "stage": eval_stage,
                        "evaluation_mode": evaluation_mode,
                        "metric_name": f"{metric_name}_gap_vs_{train_stage}",
                        "metric_value": float(train_values.iloc[0] - eval_values.iloc[0]),
                    }
                )
    if not rows:
        return metrics_frame
    gap_frame = pd.DataFrame.from_records(rows)
    return pd.concat([metrics_frame, gap_frame], ignore_index=True)


def _verify_training_run(run_root: Path) -> dict[str, Any]:
    issues: list[str] = []
    if not run_root.exists():
        return {
            "summary": {
                "run_root": str(run_root),
                "issues_count": 1,
                "metrics_rows": 0,
                "prediction_rows": 0,
            },
            "issues": [f"Run root does not exist: {run_root}"],
        }
    required_files = [
        FREEZE_REPORT_FILENAME,
        RUN_CONFIG_FILENAME,
        VALIDATION_GRID_FILENAME,
        SELECTED_MODELS_FILENAME,
        METRICS_FILENAME,
        METRICS_TRAIN_FILENAME,
        METRICS_VALIDATION_FILENAME,
        METRICS_TEST_FILENAME,
        CONFUSION_MATRIX_FILENAME,
        PREDICTIONS_FILENAME,
        PREDICTIONS_TRAIN_FILENAME,
        PREDICTIONS_VALIDATION_FILENAME,
        PREDICTIONS_TEST_PRIMARY_FILENAME,
        PREDICTIONS_TEST_TRAIN_ONLY_FILENAME,
        RETURN_DIAGNOSTICS_FILENAME,
        SEGMENT_DIAGNOSTICS_FILENAME,
        RUN_SUMMARY_FILENAME,
        MODEL_CALL_FILENAME,
        MODEL_PUT_FILENAME,
    ]
    for filename in required_files:
        if not (run_root / filename).exists():
            issues.append(f"Missing artifact: {filename}")

    metrics_frame = pd.DataFrame()
    predictions_frame = pd.DataFrame()
    validation_grid = pd.DataFrame()
    freeze_report: dict[str, Any] | None = None
    selected_models: dict[str, Any] | None = None
    if (run_root / FREEZE_REPORT_FILENAME).exists():
        freeze_report = _read_json_file(run_root / FREEZE_REPORT_FILENAME)
    if (run_root / VALIDATION_GRID_FILENAME).exists():
        validation_grid = pd.read_csv(run_root / VALIDATION_GRID_FILENAME)
    if (run_root / SELECTED_MODELS_FILENAME).exists():
        selected_models = _read_json_file(run_root / SELECTED_MODELS_FILENAME)
    if (run_root / METRICS_FILENAME).exists():
        metrics_frame = pd.read_csv(run_root / METRICS_FILENAME)
        missing = REQUIRED_METRIC_COLUMNS - set(metrics_frame.columns)
        if missing:
            issues.append(f"metrics.csv missing columns: {sorted(missing)}")
    if (run_root / PREDICTIONS_FILENAME).exists():
        predictions_frame = pd.read_csv(run_root / PREDICTIONS_FILENAME, dtype={"DateTime": "string"})
        missing = REQUIRED_PREDICTION_COLUMNS - set(predictions_frame.columns)
        if missing:
            issues.append(f"predictions.csv missing columns: {sorted(missing)}")

    if not metrics_frame.empty:
        for target in ("call", "put"):
            subset = metrics_frame[
                (metrics_frame["stage"] == "test_primary")
                & (metrics_frame["target"] == target)
                & (metrics_frame["model"] == "lorentzian_knn")
            ]
            if subset.empty:
                issues.append(f"Missing test_primary Lorentzian metrics for target {target}")
            gap_subset = metrics_frame[
                (metrics_frame["stage"] == "test_primary")
                & (metrics_frame["target"] == target)
                & (metrics_frame["metric_name"] == "macro_f1_gap_vs_train_walkforward")
            ]
            if gap_subset.empty:
                issues.append(f"Missing macro-F1 generalization gap metric for target {target}")

    if not validation_grid.empty:
        feature_sets = set(validation_grid.get("feature_set", pd.Series(dtype="string")).astype(str).unique())
        if feature_sets != {"full_v1_default"}:
            issues.append(
                f"validation_grid.csv should tune only full_v1_default, found {sorted(feature_sets)}"
            )

    if freeze_report is not None:
        if "default_model_feature_columns_sha256" not in freeze_report:
            issues.append("freeze_report.json missing default_model_feature_columns_sha256")
        root_hashes = freeze_report.get("root_artifact_hashes")
        if not isinstance(root_hashes, dict):
            issues.append("freeze_report.json missing root_artifact_hashes")
        else:
            for artifact_name in (
                FEATURE_MANIFEST_FILENAME,
                LABEL_THRESHOLDS_FILENAME,
                VERIFICATION_REPORT_FILENAME,
            ):
                if artifact_name not in root_hashes:
                    issues.append(f"freeze_report.json missing root artifact hash for {artifact_name}")

    if selected_models is not None:
        for target in ("call", "put"):
            model_payload = selected_models.get(target)
            if not isinstance(model_payload, dict):
                issues.append(f"selected_models.json missing payload for target {target}")
                continue
            if model_payload.get("feature_set") != "full_v1_default":
                issues.append(
                    f"selected_models.json target {target} feature_set={model_payload.get('feature_set')} "
                    "expected full_v1_default"
                )

    for filename in (MODEL_CALL_FILENAME, MODEL_PUT_FILENAME):
        path = run_root / filename
        if path.exists():
            try:
                payload = _load_model_artifact(path)
                if "feature_columns" not in payload or "reference_matrix" not in payload:
                    issues.append(f"{filename} missing expected keys")
            except Exception as exc:
                issues.append(f"Failed to load {filename}: {exc}")

    confusion_dir = run_root / CONFUSION_MATRICES_DIRNAME
    if not confusion_dir.exists():
        issues.append(f"Missing confusion matrix directory: {confusion_dir}")
    elif not any(confusion_dir.glob("*.csv")):
        issues.append(f"No confusion matrix csv files found under {confusion_dir}")

    report = {
        "summary": {
            "run_root": str(run_root),
            "issues_count": len(issues),
            "metrics_rows": int(len(metrics_frame.index)),
            "prediction_rows": int(len(predictions_frame.index)),
        },
        "issues": issues,
    }
    _write_json_file(run_root / TRAINING_VERIFICATION_FILENAME, report)
    return report


def train_lorentzian_suite(
    *,
    dataset_root: Path = CANONICAL_FEATURE_DATASET_ROOT,
    output_root: Path = CANONICAL_LC_V1_OUTPUT_ROOT,
    run_id: str | None = None,
    smoke: bool = False,
    smoke_days_per_split: int = 5,
    train_eval_rows: int | None = None,
    query_batch_size: int = 32,
    reference_chunk_size: int = 512,
    max_workers: int | None = None,
    distance_device: str = "cpu",
    quiet: bool = False,
) -> dict[str, Any]:
    t_total = time.perf_counter()
    _train_log(f"starting smoke={smoke}", quiet)
    t_freeze = time.perf_counter()
    freeze_report = freeze_v1_dataset(dataset_root, write_report=True)
    _train_log(f"freeze done ({time.perf_counter() - t_freeze:.2f}s)", quiet)
    _train_log("loading feature dataset...", quiet)
    bundle = load_feature_dataset(dataset_root)
    frame = bundle.frame.copy()
    _train_log(f"loaded {len(frame)} rows", quiet)
    if smoke:
        frame = _smoke_subset(frame, smoke_days_per_split)
        _train_log(f"smoke subset {len(frame)} rows", quiet)

    resolved_max_workers = (
        _default_training_workers(smoke=smoke)
        if max_workers is None
        else _resolve_max_workers(max_workers)
    )
    distance_backend = _resolve_distance_backend(distance_device)
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    _train_log(
        f"run_id={run_id} workers={resolved_max_workers} "
        f"distance_device={distance_backend.resolved_device}",
        quiet,
    )
    run_root = output_root / run_id
    run_root.mkdir(parents=True, exist_ok=True)

    feature_sets = build_feature_sets(bundle.manifest)
    tuning_feature_set_name = "full_v1_default"
    k_grid = [8, 16] if smoke else [8, 16, 32, 64, 128]
    vote_threshold_grid = [0, 1] if smoke else [0, 1, 2]
    candidate_spacing_grid = [1, 4] if smoke else [1, 2, 4]
    ablation_feature_set_names = ["local_calendar", "full_v1_default"] if smoke else list(feature_sets.keys())

    feature_columns = feature_sets[tuning_feature_set_name]
    _train_log("building validation grids...", quiet)
    t_grid = time.perf_counter()
    validation_grid = _build_validation_grids_for_targets(
        frame,
        feature_columns=feature_columns,
        targets=("call", "put"),
        feature_set_name=tuning_feature_set_name,
        k_grid=k_grid,
        vote_threshold_grid=vote_threshold_grid,
        candidate_spacing_grid=candidate_spacing_grid,
        query_batch_size=query_batch_size,
        reference_chunk_size=reference_chunk_size,
        max_workers=resolved_max_workers,
        distance_device=distance_backend.resolved_device,
        quiet=quiet,
    )
    _train_log(f"validation grid done ({time.perf_counter() - t_grid:.2f}s)", quiet)
    selected_models = {
        target: _select_best_validation_config(validation_grid, target)
        for target in ("call", "put")
    }
    for target in ("call", "put"):
        cfg = selected_models[target]
        _train_log(
            f"selected {target}: k={cfg['k']} vote_threshold={cfg['vote_threshold']} "
            f"spacing={cfg['candidate_spacing']} macro_f1={cfg['validation_macro_f1']:.4f}",
            quiet,
        )

    metrics_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    return_rows: list[dict[str, Any]] = []
    segment_rows: list[dict[str, Any]] = []

    shareable_feature_sets: set[str] = set()
    if distance_backend.resolved_device == "cuda":
        for feature_set_name in set(ablation_feature_set_names) | {
            selected_models["call"]["feature_set"],
            selected_models["put"]["feature_set"],
        }:
            feature_set_columns = feature_sets[feature_set_name]
            call_work = _prepare_target_frame(frame, feature_columns=feature_set_columns, target="call")
            put_work = _prepare_target_frame(frame, feature_columns=feature_set_columns, target="put")
            if all(
                _same_row_identity(
                    call_work.loc[call_work["split"] == split].reset_index(drop=True),
                    put_work.loc[put_work["split"] == split].reset_index(drop=True),
                )
                for split in ("train", "validation", "test")
            ):
                shareable_feature_sets.add(feature_set_name)

    shared_max_k_by_spacing: dict[tuple[str, int], int] = {}
    for feature_set_name in shareable_feature_sets:
        for selected in selected_models.values():
            key = (feature_set_name, int(selected["candidate_spacing"]))
            shared_max_k_by_spacing[key] = max(shared_max_k_by_spacing.get(key, 0), int(selected["k"]))

    static_topk_cache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]] = {}
    walkforward_topk_cache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]] = {}

    def cache_scope(feature_set_name: str, target: str) -> tuple[str, str, str | None]:
        if feature_set_name in shareable_feature_sets and distance_backend.resolved_device == "cuda":
            return ("shared", feature_set_name, None)
        return ("target", feature_set_name, target)

    def cache_k(feature_set_name: str, k: int, candidate_spacing: int) -> int:
        return max(k, shared_max_k_by_spacing.get((feature_set_name, candidate_spacing), k))

    def cached_static_distance_predictions(
        *,
        feature_set_name: str,
        target: str,
        stage_name: str,
        X_reference: np.ndarray,
        y_reference: np.ndarray,
        X_query: np.ndarray,
        k: int,
        vote_threshold: int,
        candidate_spacing: int,
        mode: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        scope = cache_scope(feature_set_name, target)
        if scope[0] != "shared":
            return _static_distance_predictions(
                X_reference,
                y_reference,
                X_query,
                k=k,
                vote_threshold=vote_threshold,
                candidate_spacing=candidate_spacing,
                mode=mode,
                query_batch_size=query_batch_size,
                reference_chunk_size=reference_chunk_size,
                max_workers=resolved_max_workers,
                distance_device=distance_backend.resolved_device,
            )

        topk_k = cache_k(feature_set_name, k, candidate_spacing)
        key = (
            "static",
            scope,
            stage_name,
            mode,
            candidate_spacing,
            topk_k,
            X_reference.shape,
            X_query.shape,
        )
        if key not in static_topk_cache:
            static_topk_cache[key] = _static_topk_neighbors(
                X_reference,
                X_query,
                k=topk_k,
                candidate_spacing=candidate_spacing,
                mode=mode,
                query_batch_size=query_batch_size,
                reference_chunk_size=reference_chunk_size,
                max_workers=resolved_max_workers,
                distance_device=distance_backend.resolved_device,
            )
        top_indices, _ = static_topk_cache[key]
        if top_indices.shape[1] == 0:
            return (
                np.full(X_query.shape[0], np.nan, dtype=np.float64),
                np.full(X_query.shape[0], np.nan, dtype=np.float64),
            )
        return _vote_from_neighbor_labels(
            y_reference[top_indices],
            k=k,
            vote_threshold=vote_threshold,
        )

    def cached_walkforward_distance_predictions(
        *,
        feature_set_name: str,
        target: str,
        X: np.ndarray,
        y: np.ndarray,
        eval_positions: np.ndarray,
        k: int,
        vote_threshold: int,
        candidate_spacing: int,
        mode: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        scope = cache_scope(feature_set_name, target)
        if scope[0] != "shared":
            return _walkforward_distance_predictions(
                X,
                y,
                eval_positions=eval_positions,
                k=k,
                vote_threshold=vote_threshold,
                candidate_spacing=candidate_spacing,
                mode=mode,
                query_batch_size=query_batch_size,
                reference_chunk_size=reference_chunk_size,
                max_workers=resolved_max_workers,
                distance_device=distance_backend.resolved_device,
                quiet=quiet,
            )

        topk_k = cache_k(feature_set_name, k, candidate_spacing)
        eval_signature = (
            int(eval_positions.shape[0]),
            int(eval_positions[0]) if eval_positions.size else -1,
            int(eval_positions[-1]) if eval_positions.size else -1,
        )
        key = (
            "walkforward",
            scope,
            mode,
            candidate_spacing,
            topk_k,
            X.shape,
            eval_signature,
        )
        if key not in walkforward_topk_cache:
            walkforward_topk_cache[key] = _walkforward_topk_neighbors_cuda(
                X,
                eval_positions=eval_positions,
                k=topk_k,
                candidate_spacing=candidate_spacing,
                mode=mode,
                query_batch_size=query_batch_size,
                reference_chunk_size=reference_chunk_size,
                quiet=quiet,
            )
        top_indices, top_distances = walkforward_topk_cache[key]
        return _vote_walkforward_neighbors(
            y,
            top_indices,
            top_distances,
            k=k,
            vote_threshold=vote_threshold,
        )

    baseline_models = ("majority_class", "persistence", "logistic_regression", "manhattan_knn")
    for target in ("call", "put"):
        _train_log(f"evaluating target={target}...", quiet)
        selected = selected_models[target]
        feature_columns = feature_sets[selected["feature_set"]]
        target_work = _prepare_target_frame(frame, feature_columns=feature_columns, target=target)
        tau = float(bundle.thresholds[TARGET_CONFIG[target]["threshold_key"]])

        train_frame = target_work.loc[target_work["split"] == "train"].reset_index(drop=True)
        validation_frame = target_work.loc[target_work["split"] == "validation"].reset_index(drop=True)
        train_validation_frame = target_work.loc[target_work["split"].isin(["train", "validation"])].reset_index(drop=True)
        test_frame = target_work.loc[target_work["split"] == "test"].reset_index(drop=True)

        X_train = train_frame[feature_columns].to_numpy(dtype=np.float32)
        y_train = train_frame["y_true"].to_numpy(dtype=np.int64)
        X_validation = validation_frame[feature_columns].to_numpy(dtype=np.float32)
        X_train_validation = train_validation_frame[feature_columns].to_numpy(dtype=np.float32)
        y_train_validation = train_validation_frame["y_true"].to_numpy(dtype=np.int64)
        X_test = test_frame[feature_columns].to_numpy(dtype=np.float32)

        lorentzian_train_positions = np.arange(X_train.shape[0], dtype=np.int64)
        if train_eval_rows is not None and train_eval_rows > 0 and train_eval_rows < lorentzian_train_positions.shape[0]:
            lorentzian_train_positions = lorentzian_train_positions[-train_eval_rows:]

        for model_name in ("lorentzian_knn", *baseline_models):
            t_model = time.perf_counter()
            _train_log(f"  {model_name} ...", quiet)
            if model_name == "lorentzian_knn":
                distance_mode = "lorentzian"
                y_pred_train, score_train = cached_walkforward_distance_predictions(
                    feature_set_name=selected["feature_set"],
                    target=target,
                    X=X_train,
                    y=y_train,
                    eval_positions=lorentzian_train_positions,
                    k=selected["k"],
                    vote_threshold=selected["vote_threshold"],
                    candidate_spacing=selected["candidate_spacing"],
                    mode=distance_mode,
                )
                train_eval_frame = train_frame.iloc[lorentzian_train_positions].reset_index(drop=True)
                prediction_frame = _prediction_frame(
                    train_eval_frame,
                    stage="train_walkforward",
                    target=target,
                    model=model_name,
                    feature_set=selected["feature_set"],
                    evaluation_mode="walkforward",
                    y_pred=y_pred_train,
                    score=score_train,
                    candidate_spacing=selected["candidate_spacing"],
                    k=selected["k"],
                    vote_threshold=selected["vote_threshold"],
                )
                prediction_frames.append(prediction_frame)
                metrics, confusion = compute_classification_metrics(
                    prediction_frame,
                    stage="train_walkforward",
                    target=target,
                    model=model_name,
                    feature_set=selected["feature_set"],
                    evaluation_mode="walkforward",
                )
                metrics_rows.extend(metrics)
                confusion_rows.extend(confusion)
                grouped_returns, grouped_segments = compute_return_diagnostics(
                    prediction_frame,
                    stage="train_walkforward",
                    target=target,
                    model=model_name,
                    feature_set=selected["feature_set"],
                    tau=tau,
                )
                return_rows.extend(grouped_returns)
                segment_rows.extend(grouped_segments)

                y_pred_validation, score_validation = cached_static_distance_predictions(
                    feature_set_name=selected["feature_set"],
                    target=target,
                    stage_name="validation",
                    X_reference=X_train,
                    y_reference=y_train,
                    X_query=X_validation,
                    k=selected["k"],
                    vote_threshold=selected["vote_threshold"],
                    candidate_spacing=selected["candidate_spacing"],
                    mode=distance_mode,
                )
                validation_prediction_frame = _prediction_frame(
                    validation_frame,
                    stage="validation",
                    target=target,
                    model=model_name,
                    feature_set=selected["feature_set"],
                    evaluation_mode="static_train_only",
                    y_pred=y_pred_validation,
                    score=score_validation,
                    candidate_spacing=selected["candidate_spacing"],
                    k=selected["k"],
                    vote_threshold=selected["vote_threshold"],
                )
                prediction_frames.append(validation_prediction_frame)
                metrics, confusion = compute_classification_metrics(
                    validation_prediction_frame,
                    stage="validation",
                    target=target,
                    model=model_name,
                    feature_set=selected["feature_set"],
                    evaluation_mode="static_train_only",
                )
                metrics_rows.extend(metrics)
                confusion_rows.extend(confusion)
                grouped_returns, grouped_segments = compute_return_diagnostics(
                    validation_prediction_frame,
                    stage="validation",
                    target=target,
                    model=model_name,
                    feature_set=selected["feature_set"],
                    tau=tau,
                )
                return_rows.extend(grouped_returns)
                segment_rows.extend(grouped_segments)

                for stage_name, reference_X, reference_y, evaluation_mode in (
                    ("test_primary", X_train_validation, y_train_validation, "static_train_plus_validation"),
                    ("test_train_only", X_train, y_train, "static_train_only"),
                ):
                    y_pred_test, score_test = cached_static_distance_predictions(
                        feature_set_name=selected["feature_set"],
                        target=target,
                        stage_name=stage_name,
                        X_reference=reference_X,
                        y_reference=reference_y,
                        X_query=X_test,
                        k=selected["k"],
                        vote_threshold=selected["vote_threshold"],
                        candidate_spacing=selected["candidate_spacing"],
                        mode=distance_mode,
                    )
                    test_prediction_frame = _prediction_frame(
                        test_frame,
                        stage=stage_name,
                        target=target,
                        model=model_name,
                        feature_set=selected["feature_set"],
                        evaluation_mode=evaluation_mode,
                        y_pred=y_pred_test,
                        score=score_test,
                        candidate_spacing=selected["candidate_spacing"],
                        k=selected["k"],
                        vote_threshold=selected["vote_threshold"],
                    )
                    prediction_frames.append(test_prediction_frame)
                    metrics, confusion = compute_classification_metrics(
                        test_prediction_frame,
                        stage=stage_name,
                        target=target,
                        model=model_name,
                        feature_set=selected["feature_set"],
                        evaluation_mode=evaluation_mode,
                    )
                    metrics_rows.extend(metrics)
                    confusion_rows.extend(confusion)
                    grouped_returns, grouped_segments = compute_return_diagnostics(
                        test_prediction_frame,
                        stage=stage_name,
                        target=target,
                        model=model_name,
                        feature_set=selected["feature_set"],
                        tau=tau,
                    )
                    return_rows.extend(grouped_returns)
                    segment_rows.extend(grouped_segments)
                _train_log(f"  {model_name} done ({time.perf_counter() - t_model:.2f}s)", quiet)
                continue

            if model_name == "majority_class":
                majority_train = _majority_class(y_train)
                majority_train_validation = _majority_class(y_train_validation)

                train_predictions = np.full(lorentzian_train_positions.shape[0], np.nan, dtype=np.float64)
                train_scores = np.full(lorentzian_train_positions.shape[0], np.nan, dtype=np.float64)
                for idx, position in enumerate(lorentzian_train_positions):
                    if position == 0:
                        continue
                    train_predictions[idx] = _majority_class(y_train[:position])
                    train_scores[idx] = train_predictions[idx]
                train_eval_frame = train_frame.iloc[lorentzian_train_positions].reset_index(drop=True)
                prediction_frame = _prediction_frame(
                    train_eval_frame,
                    stage="train_walkforward",
                    target=target,
                    model=model_name,
                    feature_set=None,
                    evaluation_mode="walkforward",
                    y_pred=train_predictions,
                    score=train_scores,
                    candidate_spacing=None,
                    k=None,
                    vote_threshold=None,
                )
                prediction_frames.append(prediction_frame)
                metrics, confusion = compute_classification_metrics(
                    prediction_frame,
                    stage="train_walkforward",
                    target=target,
                    model=model_name,
                    feature_set=None,
                    evaluation_mode="walkforward",
                )
                metrics_rows.extend(metrics)
                confusion_rows.extend(confusion)
                grouped_returns, grouped_segments = compute_return_diagnostics(
                    prediction_frame,
                    stage="train_walkforward",
                    target=target,
                    model=model_name,
                    feature_set=None,
                    tau=tau,
                )
                return_rows.extend(grouped_returns)
                segment_rows.extend(grouped_segments)

                for stage_name, stage_frame, constant_value in (
                    ("validation", validation_frame, majority_train),
                    ("test_primary", test_frame, majority_train_validation),
                    ("test_train_only", test_frame, majority_train),
                ):
                    values = np.full(len(stage_frame.index), float(constant_value), dtype=np.float64)
                    prediction_frame = _prediction_frame(
                        stage_frame,
                        stage=stage_name,
                        target=target,
                        model=model_name,
                        feature_set=None,
                        evaluation_mode="static_constant",
                        y_pred=values,
                        score=values,
                        candidate_spacing=None,
                        k=None,
                        vote_threshold=None,
                    )
                    prediction_frames.append(prediction_frame)
                    metrics, confusion = compute_classification_metrics(
                        prediction_frame,
                        stage=stage_name,
                        target=target,
                        model=model_name,
                        feature_set=None,
                        evaluation_mode="static_constant",
                    )
                    metrics_rows.extend(metrics)
                    confusion_rows.extend(confusion)
                    grouped_returns, grouped_segments = compute_return_diagnostics(
                        prediction_frame,
                        stage=stage_name,
                        target=target,
                        model=model_name,
                        feature_set=None,
                        tau=tau,
                    )
                    return_rows.extend(grouped_returns)
                    segment_rows.extend(grouped_segments)
                _train_log(f"  {model_name} done ({time.perf_counter() - t_model:.2f}s)", quiet)
                continue

            if model_name == "persistence":
                train_predictions, train_scores = _persistence_predictions(train_frame["y_true"].to_numpy(dtype=np.float64))
                if train_eval_rows is not None and train_eval_rows > 0 and train_eval_rows < train_frame.shape[0]:
                    train_frame_for_eval = train_frame.iloc[-train_eval_rows:].reset_index(drop=True)
                    train_predictions = train_predictions[-train_eval_rows:]
                    train_scores = train_scores[-train_eval_rows:]
                else:
                    train_frame_for_eval = train_frame
                prediction_frame = _prediction_frame(
                    train_frame_for_eval,
                    stage="train_walkforward",
                    target=target,
                    model=model_name,
                    feature_set=None,
                    evaluation_mode="walkforward",
                    y_pred=train_predictions,
                    score=train_scores,
                    candidate_spacing=None,
                    k=None,
                    vote_threshold=None,
                )
                prediction_frames.append(prediction_frame)
                metrics, confusion = compute_classification_metrics(
                    prediction_frame,
                    stage="train_walkforward",
                    target=target,
                    model=model_name,
                    feature_set=None,
                    evaluation_mode="walkforward",
                )
                metrics_rows.extend(metrics)
                confusion_rows.extend(confusion)
                grouped_returns, grouped_segments = compute_return_diagnostics(
                    prediction_frame,
                    stage="train_walkforward",
                    target=target,
                    model=model_name,
                    feature_set=None,
                    tau=tau,
                )
                return_rows.extend(grouped_returns)
                segment_rows.extend(grouped_segments)

                validation_predictions = np.full(validation_frame.shape[0], np.nan, dtype=np.float64)
                validation_scores = np.full(validation_frame.shape[0], np.nan, dtype=np.float64)
                if validation_frame.shape[0] > 0:
                    validation_predictions[0] = train_frame["y_true"].iloc[-1]
                    validation_scores[0] = validation_predictions[0]
                if validation_frame.shape[0] > 1:
                    validation_predictions[1:] = validation_frame["y_true"].to_numpy(dtype=np.float64)[:-1]
                    validation_scores[1:] = validation_predictions[1:]
                prediction_frame = _prediction_frame(
                    validation_frame,
                    stage="validation",
                    target=target,
                    model=model_name,
                    feature_set=None,
                    evaluation_mode="walkforward_available_label",
                    y_pred=validation_predictions,
                    score=validation_scores,
                    candidate_spacing=None,
                    k=None,
                    vote_threshold=None,
                )
                prediction_frames.append(prediction_frame)
                metrics, confusion = compute_classification_metrics(
                    prediction_frame,
                    stage="validation",
                    target=target,
                    model=model_name,
                    feature_set=None,
                    evaluation_mode="walkforward_available_label",
                )
                metrics_rows.extend(metrics)
                confusion_rows.extend(confusion)
                grouped_returns, grouped_segments = compute_return_diagnostics(
                    prediction_frame,
                    stage="validation",
                    target=target,
                    model=model_name,
                    feature_set=None,
                    tau=tau,
                )
                return_rows.extend(grouped_returns)
                segment_rows.extend(grouped_segments)

                for stage_name, prefix_frame in (
                    ("test_primary", train_validation_frame),
                    ("test_train_only", train_frame),
                ):
                    test_predictions = np.full(test_frame.shape[0], np.nan, dtype=np.float64)
                    test_scores = np.full(test_frame.shape[0], np.nan, dtype=np.float64)
                    if test_frame.shape[0] > 0:
                        test_predictions[0] = prefix_frame["y_true"].iloc[-1]
                        test_scores[0] = test_predictions[0]
                    if test_frame.shape[0] > 1:
                        test_predictions[1:] = test_frame["y_true"].to_numpy(dtype=np.float64)[:-1]
                        test_scores[1:] = test_predictions[1:]
                    prediction_frame = _prediction_frame(
                        test_frame,
                        stage=stage_name,
                        target=target,
                        model=model_name,
                        feature_set=None,
                        evaluation_mode="walkforward_available_label",
                        y_pred=test_predictions,
                        score=test_scores,
                        candidate_spacing=None,
                        k=None,
                        vote_threshold=None,
                    )
                    prediction_frames.append(prediction_frame)
                    metrics, confusion = compute_classification_metrics(
                        prediction_frame,
                        stage=stage_name,
                        target=target,
                        model=model_name,
                        feature_set=None,
                        evaluation_mode="walkforward_available_label",
                    )
                    metrics_rows.extend(metrics)
                    confusion_rows.extend(confusion)
                    grouped_returns, grouped_segments = compute_return_diagnostics(
                        prediction_frame,
                        stage=stage_name,
                        target=target,
                        model=model_name,
                        feature_set=None,
                        tau=tau,
                    )
                    return_rows.extend(grouped_returns)
                    segment_rows.extend(grouped_segments)
                _train_log(f"  {model_name} done ({time.perf_counter() - t_model:.2f}s)", quiet)
                continue

            if model_name == "logistic_regression":
                train_logistic = fit_logistic_regression_baseline(X_train, y_train)
                y_pred_train, score_train = predict_logistic_regression_baseline(train_logistic, X_train)
                prediction_frame = _prediction_frame(
                    train_frame,
                    stage="train_fit",
                    target=target,
                    model=model_name,
                    feature_set=selected["feature_set"],
                    evaluation_mode="fit_in_sample",
                    y_pred=y_pred_train.astype(np.float64),
                    score=score_train.astype(np.float64),
                    candidate_spacing=None,
                    k=None,
                    vote_threshold=None,
                )
                prediction_frames.append(prediction_frame)
                metrics, confusion = compute_classification_metrics(
                    prediction_frame,
                    stage="train_fit",
                    target=target,
                    model=model_name,
                    feature_set=selected["feature_set"],
                    evaluation_mode="fit_in_sample",
                )
                metrics_rows.extend(metrics)
                confusion_rows.extend(confusion)
                grouped_returns, grouped_segments = compute_return_diagnostics(
                    prediction_frame,
                    stage="train_fit",
                    target=target,
                    model=model_name,
                    feature_set=selected["feature_set"],
                    tau=tau,
                )
                return_rows.extend(grouped_returns)
                segment_rows.extend(grouped_segments)

                validation_predictions, validation_scores = predict_logistic_regression_baseline(
                    train_logistic,
                    X_validation,
                )
                prediction_frame = _prediction_frame(
                    validation_frame,
                    stage="validation",
                    target=target,
                    model=model_name,
                    feature_set=selected["feature_set"],
                    evaluation_mode="train_only_fit",
                    y_pred=validation_predictions.astype(np.float64),
                    score=validation_scores.astype(np.float64),
                    candidate_spacing=None,
                    k=None,
                    vote_threshold=None,
                )
                prediction_frames.append(prediction_frame)
                metrics, confusion = compute_classification_metrics(
                    prediction_frame,
                    stage="validation",
                    target=target,
                    model=model_name,
                    feature_set=selected["feature_set"],
                    evaluation_mode="train_only_fit",
                )
                metrics_rows.extend(metrics)
                confusion_rows.extend(confusion)
                grouped_returns, grouped_segments = compute_return_diagnostics(
                    prediction_frame,
                    stage="validation",
                    target=target,
                    model=model_name,
                    feature_set=selected["feature_set"],
                    tau=tau,
                )
                return_rows.extend(grouped_returns)
                segment_rows.extend(grouped_segments)

                train_validation_logistic = fit_logistic_regression_baseline(
                    X_train_validation,
                    y_train_validation,
                )
                for stage_name, model_fit, evaluation_mode in (
                    ("test_primary", train_validation_logistic, "train_plus_validation_fit"),
                    ("test_train_only", train_logistic, "train_only_fit"),
                ):
                    y_pred_test, score_test = predict_logistic_regression_baseline(model_fit, X_test)
                    prediction_frame = _prediction_frame(
                        test_frame,
                        stage=stage_name,
                        target=target,
                        model=model_name,
                        feature_set=selected["feature_set"],
                        evaluation_mode=evaluation_mode,
                        y_pred=y_pred_test.astype(np.float64),
                        score=score_test.astype(np.float64),
                        candidate_spacing=None,
                        k=None,
                        vote_threshold=None,
                    )
                    prediction_frames.append(prediction_frame)
                    metrics, confusion = compute_classification_metrics(
                        prediction_frame,
                        stage=stage_name,
                        target=target,
                        model=model_name,
                        feature_set=selected["feature_set"],
                        evaluation_mode=evaluation_mode,
                    )
                    metrics_rows.extend(metrics)
                    confusion_rows.extend(confusion)
                    grouped_returns, grouped_segments = compute_return_diagnostics(
                        prediction_frame,
                        stage=stage_name,
                        target=target,
                        model=model_name,
                        feature_set=selected["feature_set"],
                        tau=tau,
                    )
                    return_rows.extend(grouped_returns)
                    segment_rows.extend(grouped_segments)
                _train_log(f"  {model_name} done ({time.perf_counter() - t_model:.2f}s)", quiet)
                continue

            if model_name == "manhattan_knn":
                distance_mode = "manhattan"
                y_pred_train, score_train = cached_walkforward_distance_predictions(
                    feature_set_name=selected["feature_set"],
                    target=target,
                    X=X_train,
                    y=y_train,
                    eval_positions=lorentzian_train_positions,
                    k=selected["k"],
                    vote_threshold=selected["vote_threshold"],
                    candidate_spacing=selected["candidate_spacing"],
                    mode=distance_mode,
                )
                train_eval_frame = train_frame.iloc[lorentzian_train_positions].reset_index(drop=True)
                prediction_frame = _prediction_frame(
                    train_eval_frame,
                    stage="train_walkforward",
                    target=target,
                    model=model_name,
                    feature_set=selected["feature_set"],
                    evaluation_mode="walkforward",
                    y_pred=y_pred_train,
                    score=score_train,
                    candidate_spacing=selected["candidate_spacing"],
                    k=selected["k"],
                    vote_threshold=selected["vote_threshold"],
                )
                prediction_frames.append(prediction_frame)
                metrics, confusion = compute_classification_metrics(
                    prediction_frame,
                    stage="train_walkforward",
                    target=target,
                    model=model_name,
                    feature_set=selected["feature_set"],
                    evaluation_mode="walkforward",
                )
                metrics_rows.extend(metrics)
                confusion_rows.extend(confusion)
                grouped_returns, grouped_segments = compute_return_diagnostics(
                    prediction_frame,
                    stage="train_walkforward",
                    target=target,
                    model=model_name,
                    feature_set=selected["feature_set"],
                    tau=tau,
                )
                return_rows.extend(grouped_returns)
                segment_rows.extend(grouped_segments)

                y_pred_validation, score_validation = cached_static_distance_predictions(
                    feature_set_name=selected["feature_set"],
                    target=target,
                    stage_name="validation",
                    X_reference=X_train,
                    y_reference=y_train,
                    X_query=X_validation,
                    k=selected["k"],
                    vote_threshold=selected["vote_threshold"],
                    candidate_spacing=selected["candidate_spacing"],
                    mode=distance_mode,
                )
                validation_prediction_frame = _prediction_frame(
                    validation_frame,
                    stage="validation",
                    target=target,
                    model=model_name,
                    feature_set=selected["feature_set"],
                    evaluation_mode="static_train_only",
                    y_pred=y_pred_validation,
                    score=score_validation,
                    candidate_spacing=selected["candidate_spacing"],
                    k=selected["k"],
                    vote_threshold=selected["vote_threshold"],
                )
                prediction_frames.append(validation_prediction_frame)
                metrics, confusion = compute_classification_metrics(
                    validation_prediction_frame,
                    stage="validation",
                    target=target,
                    model=model_name,
                    feature_set=selected["feature_set"],
                    evaluation_mode="static_train_only",
                )
                metrics_rows.extend(metrics)
                confusion_rows.extend(confusion)
                grouped_returns, grouped_segments = compute_return_diagnostics(
                    validation_prediction_frame,
                    stage="validation",
                    target=target,
                    model=model_name,
                    feature_set=selected["feature_set"],
                    tau=tau,
                )
                return_rows.extend(grouped_returns)
                segment_rows.extend(grouped_segments)

                for stage_name, reference_X, reference_y, evaluation_mode in (
                    ("test_primary", X_train_validation, y_train_validation, "static_train_plus_validation"),
                    ("test_train_only", X_train, y_train, "static_train_only"),
                ):
                    y_pred_test, score_test = cached_static_distance_predictions(
                        feature_set_name=selected["feature_set"],
                        target=target,
                        stage_name=stage_name,
                        X_reference=reference_X,
                        y_reference=reference_y,
                        X_query=X_test,
                        k=selected["k"],
                        vote_threshold=selected["vote_threshold"],
                        candidate_spacing=selected["candidate_spacing"],
                        mode=distance_mode,
                    )
                    prediction_frame = _prediction_frame(
                        test_frame,
                        stage=stage_name,
                        target=target,
                        model=model_name,
                        feature_set=selected["feature_set"],
                        evaluation_mode=evaluation_mode,
                        y_pred=y_pred_test,
                        score=score_test,
                        candidate_spacing=selected["candidate_spacing"],
                        k=selected["k"],
                        vote_threshold=selected["vote_threshold"],
                    )
                    prediction_frames.append(prediction_frame)
                    metrics, confusion = compute_classification_metrics(
                        prediction_frame,
                        stage=stage_name,
                        target=target,
                        model=model_name,
                        feature_set=selected["feature_set"],
                        evaluation_mode=evaluation_mode,
                    )
                    metrics_rows.extend(metrics)
                    confusion_rows.extend(confusion)
                    grouped_returns, grouped_segments = compute_return_diagnostics(
                        prediction_frame,
                        stage=stage_name,
                        target=target,
                        model=model_name,
                        feature_set=selected["feature_set"],
                        tau=tau,
                    )
                    return_rows.extend(grouped_returns)
                    segment_rows.extend(grouped_segments)
                _train_log(f"  {model_name} done ({time.perf_counter() - t_model:.2f}s)", quiet)

        _train_log(f"  ablations for target={target}...", quiet)
        for ablation_feature_set_name in ablation_feature_set_names:
            if ablation_feature_set_name == selected["feature_set"]:
                continue
            ablation_columns = feature_sets[ablation_feature_set_name]
            ablation_work = _prepare_target_frame(frame, feature_columns=ablation_columns, target=target)
            ablation_train_frame = ablation_work.loc[ablation_work["split"] == "train"].reset_index(drop=True)
            ablation_validation_frame = ablation_work.loc[ablation_work["split"] == "validation"].reset_index(drop=True)
            ablation_train_validation_frame = ablation_work.loc[
                ablation_work["split"].isin(["train", "validation"])
            ].reset_index(drop=True)
            ablation_test_frame = ablation_work.loc[ablation_work["split"] == "test"].reset_index(drop=True)

            ablation_X_train = ablation_train_frame[ablation_columns].to_numpy(dtype=np.float32)
            ablation_y_train = ablation_train_frame["y_true"].to_numpy(dtype=np.int64)
            ablation_X_validation = ablation_validation_frame[ablation_columns].to_numpy(dtype=np.float32)
            ablation_X_test = ablation_test_frame[ablation_columns].to_numpy(dtype=np.float32)
            ablation_X_train_validation = ablation_train_validation_frame[ablation_columns].to_numpy(
                dtype=np.float32
            )
            ablation_y_train_validation = ablation_train_validation_frame["y_true"].to_numpy(dtype=np.int64)

            for stage_name, reference_X, reference_y, query_frame, query_X, evaluation_mode in (
                (
                    "validation",
                    ablation_X_train,
                    ablation_y_train,
                    ablation_validation_frame,
                    ablation_X_validation,
                    "static_train_only",
                ),
                (
                    "test_primary",
                    ablation_X_train_validation,
                    ablation_y_train_validation,
                    ablation_test_frame,
                    ablation_X_test,
                    "static_train_plus_validation",
                ),
                (
                    "test_train_only",
                    ablation_X_train,
                    ablation_y_train,
                    ablation_test_frame,
                    ablation_X_test,
                    "static_train_only",
                ),
            ):
                y_pred_ablation, score_ablation = cached_static_distance_predictions(
                    feature_set_name=ablation_feature_set_name,
                    target=target,
                    stage_name=f"ablation_{stage_name}",
                    X_reference=reference_X,
                    y_reference=reference_y,
                    X_query=query_X,
                    k=selected["k"],
                    vote_threshold=selected["vote_threshold"],
                    candidate_spacing=selected["candidate_spacing"],
                    mode="lorentzian",
                )
                prediction_frame = _prediction_frame(
                    query_frame,
                    stage=stage_name,
                    target=target,
                    model="lorentzian_knn_ablation",
                    feature_set=ablation_feature_set_name,
                    evaluation_mode=evaluation_mode,
                    y_pred=y_pred_ablation,
                    score=score_ablation,
                    candidate_spacing=selected["candidate_spacing"],
                    k=selected["k"],
                    vote_threshold=selected["vote_threshold"],
                )
                prediction_frames.append(prediction_frame)
                metrics, confusion = compute_classification_metrics(
                    prediction_frame,
                    stage=stage_name,
                    target=target,
                    model="lorentzian_knn_ablation",
                    feature_set=ablation_feature_set_name,
                    evaluation_mode=evaluation_mode,
                )
                metrics_rows.extend(metrics)
                confusion_rows.extend(confusion)
                grouped_returns, grouped_segments = compute_return_diagnostics(
                    prediction_frame,
                    stage=stage_name,
                    target=target,
                    model="lorentzian_knn_ablation",
                    feature_set=ablation_feature_set_name,
                    tau=tau,
                )
                return_rows.extend(grouped_returns)
                segment_rows.extend(grouped_segments)

    metrics_frame = _metrics_to_frame(metrics_rows)
    metrics_frame = _append_generalization_gap_metrics(metrics_frame)
    predictions_frame = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()
    confusion_frame = pd.DataFrame.from_records(confusion_rows)
    return_diagnostics_frame = pd.DataFrame.from_records(return_rows)
    segment_diagnostics_frame = pd.DataFrame.from_records(segment_rows)

    run_config = {
        "run_id": run_id,
        "dataset_root": str(dataset_root),
        "output_root": str(output_root),
        "smoke": smoke,
        "smoke_days_per_split": smoke_days_per_split,
        "train_eval_rows": train_eval_rows,
        "query_batch_size": query_batch_size,
        "reference_chunk_size": reference_chunk_size,
        "max_workers": resolved_max_workers,
        "tuning_feature_set": tuning_feature_set_name,
        "ablation_feature_sets": ablation_feature_set_names,
        "k_grid": k_grid,
        "vote_threshold_grid": vote_threshold_grid,
        "candidate_spacing_grid": candidate_spacing_grid,
        "default_model_feature_columns": int(len(bundle.manifest["default_model_feature_columns"])),
    }
    run_config.update(_distance_backend_to_config(distance_backend))

    _write_json_file(run_root / FREEZE_REPORT_FILENAME, freeze_report)
    _write_json_file(run_root / RUN_CONFIG_FILENAME, run_config)
    validation_grid.to_csv(run_root / VALIDATION_GRID_FILENAME, index=False)
    _write_json_file(run_root / SELECTED_MODELS_FILENAME, selected_models)
    metrics_frame.to_csv(run_root / METRICS_FILENAME, index=False)
    confusion_frame.to_csv(run_root / CONFUSION_MATRIX_FILENAME, index=False)
    predictions_frame.to_csv(run_root / PREDICTIONS_FILENAME, index=False)
    return_diagnostics_frame.to_csv(run_root / RETURN_DIAGNOSTICS_FILENAME, index=False)
    segment_diagnostics_frame.to_csv(run_root / SEGMENT_DIAGNOSTICS_FILENAME, index=False)
    _write_stage_sliced_artifacts(run_root, metrics_frame, predictions_frame, confusion_frame)
    _train_log(f"wrote artifacts to {run_root}", quiet)

    call_columns = feature_sets[selected_models["call"]["feature_set"]]
    put_columns = feature_sets[selected_models["put"]["feature_set"]]
    call_reference = _prepare_target_frame(frame, feature_columns=call_columns, target="call")
    call_reference = call_reference.loc[call_reference["split"].isin(["train", "validation"])].reset_index(drop=True)
    put_reference = _prepare_target_frame(frame, feature_columns=put_columns, target="put")
    put_reference = put_reference.loc[put_reference["split"].isin(["train", "validation"])].reset_index(drop=True)
    _dump_model_artifact(
        run_root / MODEL_CALL_FILENAME,
        _model_artifact(
            selected_config=selected_models["call"],
            feature_columns=call_columns,
            reference_frame=call_reference,
        ),
    )
    _dump_model_artifact(
        run_root / MODEL_PUT_FILENAME,
        _model_artifact(
            selected_config=selected_models["put"],
            feature_columns=put_columns,
            reference_frame=put_reference,
        ),
    )

    summary_markdown = _run_summary_markdown(
        run_id=run_id,
        freeze_report=freeze_report,
        selected_models=selected_models,
        metrics_frame=metrics_frame,
    )
    (run_root / RUN_SUMMARY_FILENAME).write_text(summary_markdown, encoding="utf-8")

    _train_log("verifying run...", quiet)
    verification_report = _verify_training_run(run_root)
    if verification_report["issues"]:
        raise RuntimeError(f"Training run verification failed: {verification_report['summary']}")

    _train_log(f"run complete ({time.perf_counter() - t_total:.2f}s)", quiet)
    return {
        "run_root": run_root,
        "freeze_report": freeze_report,
        "run_config": run_config,
        "selected_models": selected_models,
        "verification_report": verification_report,
        "metrics": metrics_frame,
    }


def verify_training_run(run_root: Path) -> dict[str, Any]:
    return _verify_training_run(run_root)

from __future__ import annotations

import json
import math
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from feature_dataset import CANONICAL_FEATURE_DATASET_ROOT
from lorentzian_v1 import (
    build_feature_sets,
    compute_classification_metrics,
    fit_softmax_linear,
    freeze_v1_dataset,
    load_feature_dataset,
    predict_softmax_linear,
    train_lorentzian_suite,
    validate_feature_columns,
    verify_training_run,
    _batched_topk_neighbors,
    _build_validation_grid_for_target,
    _build_validation_grids_for_targets,
    _prepare_target_frame,
    _resolve_distance_backend,
    _select_best_validation_config,
    _static_distance_predictions,
    _walkforward_distance_predictions,
)


class LorentzianV1UnitTests(unittest.TestCase):

    def test_validate_feature_columns_rejects_forbidden_columns(self) -> None:
        bundle = load_feature_dataset(CANONICAL_FEATURE_DATASET_ROOT)
        with self.assertRaises(ValueError):
            validate_feature_columns(["call_label"], bundle.manifest)
        with self.assertRaises(ValueError):
            validate_feature_columns(["idx_Open"], bundle.manifest)

    def test_build_feature_sets_are_non_empty_and_default_safe(self) -> None:
        bundle = load_feature_dataset(CANONICAL_FEATURE_DATASET_ROOT)
        feature_sets = build_feature_sets(bundle.manifest)
        self.assertIn("full_v1_default", feature_sets)
        self.assertIn("local_calendar", feature_sets)
        self.assertGreater(len(feature_sets["full_v1_default"]), len(feature_sets["local_calendar"]))
        for columns in feature_sets.values():
            self.assertTrue(columns)
            self.assertNotIn("call_label", columns)
            self.assertNotIn("put_label", columns)

    def test_softmax_linear_fits_easy_problem(self) -> None:
        X = np.array(
            [
                [-2.0, -2.0],
                [-1.5, -1.0],
                [0.0, 0.0],
                [0.2, -0.1],
                [1.5, 1.2],
                [2.0, 2.1],
            ],
            dtype=np.float32,
        )
        y = np.array([-1, -1, 0, 0, 1, 1], dtype=np.int64)
        model = fit_softmax_linear(X, y, epochs=250, learning_rate=0.2)
        pred, _ = predict_softmax_linear(model, X)
        self.assertTrue(np.array_equal(pred.astype(np.int64), y))

    def test_static_distance_predictions_lorentzian_prefers_nearest(self) -> None:
        X_reference = np.array(
            [
                [0.0, 0.0],
                [0.1, 0.1],
                [2.0, 2.0],
            ],
            dtype=np.float32,
        )
        y_reference = np.array([-1, 1, 1], dtype=np.int64)
        X_query = np.array([[0.12, 0.09]], dtype=np.float32)
        pred, score = _static_distance_predictions(
            X_reference,
            y_reference,
            X_query,
            k=1,
            vote_threshold=0,
            candidate_spacing=1,
            mode="lorentzian",
            query_batch_size=1,
            reference_chunk_size=2,
        )
        self.assertEqual(int(pred[0]), 1)
        self.assertEqual(float(score[0]), 1.0)

    def test_topk_ties_choose_lowest_reference_indices(self) -> None:
        X_reference = np.array(
            [
                [1.0],
                [-1.0],
                [1.0],
                [-1.0],
            ],
            dtype=np.float32,
        )
        X_query = np.array([[0.0]], dtype=np.float32)
        top_indices, _ = _batched_topk_neighbors(
            X_query,
            X_reference,
            np.array([0, 1, 2, 3], dtype=np.int64),
            max_k=2,
            mode="lorentzian",
            query_batch_size=1,
            reference_chunk_size=2,
            max_workers=1,
        )
        self.assertEqual(top_indices[0].tolist(), [0, 1])

    def test_static_distance_predictions_parallel_match_serial(self) -> None:
        X_reference = np.array(
            [
                [0.0, 0.0],
                [0.1, 0.0],
                [0.2, 0.1],
                [1.0, 1.0],
                [1.1, 1.0],
                [2.0, 2.0],
            ],
            dtype=np.float32,
        )
        y_reference = np.array([-1, -1, 1, 1, 1, -1], dtype=np.int64)
        X_query = np.array(
            [
                [0.15, 0.05],
                [1.05, 1.02],
                [1.9, 1.8],
            ],
            dtype=np.float32,
        )
        serial_pred, serial_score = _static_distance_predictions(
            X_reference,
            y_reference,
            X_query,
            k=2,
            vote_threshold=0,
            candidate_spacing=1,
            mode="lorentzian",
            query_batch_size=1,
            reference_chunk_size=2,
            max_workers=1,
        )
        parallel_pred, parallel_score = _static_distance_predictions(
            X_reference,
            y_reference,
            X_query,
            k=2,
            vote_threshold=0,
            candidate_spacing=1,
            mode="lorentzian",
            query_batch_size=1,
            reference_chunk_size=2,
            max_workers=2,
        )
        np.testing.assert_array_equal(parallel_pred, serial_pred)
        np.testing.assert_allclose(parallel_score, serial_score)

    def test_walkforward_predictions_use_only_past_rows(self) -> None:
        X = np.array(
            [
                [0.0],
                [0.2],
                [10.0],
            ],
            dtype=np.float32,
        )
        y = np.array([-1, 1, -1], dtype=np.int64)
        eval_positions = np.array([1, 2], dtype=np.int64)
        pred, score = _walkforward_distance_predictions(
            X,
            y,
            eval_positions=eval_positions,
            k=1,
            vote_threshold=0,
            candidate_spacing=1,
            mode="lorentzian",
            reference_chunk_size=4,
            quiet=True,
        )
        self.assertEqual(int(pred[0]), -1)
        self.assertEqual(float(score[0]), -1.0)
        self.assertEqual(int(pred[1]), 1)
        self.assertEqual(float(score[1]), 1.0)

    def test_walkforward_predictions_parallel_match_serial(self) -> None:
        X = np.array(
            [
                [0.0],
                [0.2],
                [0.25],
                [2.0],
                [2.1],
                [2.2],
            ],
            dtype=np.float32,
        )
        y = np.array([-1, -1, 1, 1, 1, -1], dtype=np.int64)
        eval_positions = np.array([1, 2, 3, 4, 5], dtype=np.int64)
        serial_pred, serial_score = _walkforward_distance_predictions(
            X,
            y,
            eval_positions=eval_positions,
            k=2,
            vote_threshold=0,
            candidate_spacing=1,
            mode="lorentzian",
            reference_chunk_size=3,
            max_workers=1,
            quiet=True,
        )
        parallel_pred, parallel_score = _walkforward_distance_predictions(
            X,
            y,
            eval_positions=eval_positions,
            k=2,
            vote_threshold=0,
            candidate_spacing=1,
            mode="lorentzian",
            reference_chunk_size=3,
            max_workers=2,
            quiet=True,
        )
        np.testing.assert_array_equal(parallel_pred, serial_pred)
        np.testing.assert_allclose(parallel_score, serial_score)

    def test_compute_classification_metrics_reports_coverage(self) -> None:
        frame = pd.DataFrame(
            {
                "DateTime": ["2024-01-01 09:30", "2024-01-01 09:31", "2024-01-01 09:32"],
                "trade_date": ["2024-01-01"] * 3,
                "minute_index": [0, 1, 2],
                "split": ["train"] * 3,
                "dte_numeric": [1, 1, 1],
                "weekday_numeric": [1, 1, 1],
                "next_ret": [0.01, -0.02, 0.0],
                "y_true": [1, -1, 0],
                "y_pred": [1.0, np.nan, 0.0],
                "score": [1.0, np.nan, 0.0],
            }
        )
        metrics, confusion = compute_classification_metrics(
            frame,
            stage="validation",
            target="call",
            model="lorentzian_knn",
            feature_set="full_v1_default",
            evaluation_mode="static_train_only",
        )
        metrics_frame = pd.DataFrame.from_records(metrics)
        coverage = float(
            metrics_frame.loc[metrics_frame["metric_name"] == "prediction_coverage", "metric_value"].iloc[0]
        )
        self.assertTrue(math.isclose(coverage, 2.0 / 3.0, rel_tol=0.0, abs_tol=1e-12))
        self.assertEqual(len(confusion), 9)

    def test_prepare_target_frame_drops_only_missing_label_rows(self) -> None:
        frame = pd.DataFrame(
            {
                "DateTime": [
                    "2024-01-01 09:30",
                    "2024-01-01 09:31",
                    "2024-01-02 09:30",
                    "2024-01-03 09:30",
                ],
                "trade_date": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-03"],
                "minute_index": [0, 1, 0, 0],
                "split": ["train", "train", "validation", "test"],
                "dte_numeric": [1, 1, 0, 2],
                "weekday_numeric": [1, 1, 2, 3],
                "call_next_ret": [0.02, np.nan, -0.01, 0.03],
                "call_label": [1.0, np.nan, -1.0, 1.0],
                "z_idx_bb9_pos": [0.1, 0.2, 0.3, 0.4],
                "is_expiry_day": [0, 0, 1, 0],
            }
        )
        prepared = _prepare_target_frame(
            frame,
            feature_columns=["z_idx_bb9_pos", "is_expiry_day"],
            target="call",
        )
        self.assertEqual(len(prepared.index), 3)
        self.assertEqual(prepared["split"].tolist(), ["train", "validation", "test"])
        self.assertEqual(prepared["y_true"].tolist(), [1, -1, 1])

    def test_validation_prediction_isolated_from_test_rows(self) -> None:
        frame_a = pd.DataFrame(
            {
                "DateTime": [
                    "2024-01-01 09:30",
                    "2024-01-01 09:31",
                    "2024-01-02 09:30",
                    "2024-01-03 09:30",
                ],
                "trade_date": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-03"],
                "minute_index": [0, 1, 0, 0],
                "split": ["train", "train", "validation", "test"],
                "dte_numeric": [1, 1, 0, 2],
                "weekday_numeric": [1, 1, 2, 3],
                "call_next_ret": [-0.02, 0.02, 0.01, -0.03],
                "call_label": [-1.0, 1.0, 1.0, -1.0],
                "z_idx_bb9_pos": [0.0, 1.0, 0.9, 5.0],
                "is_expiry_day": [0, 0, 1, 0],
            }
        )
        frame_b = frame_a.copy()
        frame_b.loc[3, "z_idx_bb9_pos"] = 1000.0
        prepared_a = _prepare_target_frame(
            frame_a,
            feature_columns=["z_idx_bb9_pos", "is_expiry_day"],
            target="call",
        )
        prepared_b = _prepare_target_frame(
            frame_b,
            feature_columns=["z_idx_bb9_pos", "is_expiry_day"],
            target="call",
        )
        train_a = prepared_a.loc[prepared_a["split"] == "train"]
        train_b = prepared_b.loc[prepared_b["split"] == "train"]
        validation_a = prepared_a.loc[prepared_a["split"] == "validation"]
        validation_b = prepared_b.loc[prepared_b["split"] == "validation"]
        pred_a, _ = _static_distance_predictions(
            train_a[["z_idx_bb9_pos", "is_expiry_day"]].to_numpy(dtype=np.float32),
            train_a["y_true"].to_numpy(dtype=np.int64),
            validation_a[["z_idx_bb9_pos", "is_expiry_day"]].to_numpy(dtype=np.float32),
            k=1,
            vote_threshold=0,
            candidate_spacing=1,
            mode="lorentzian",
            query_batch_size=1,
            reference_chunk_size=2,
        )
        pred_b, _ = _static_distance_predictions(
            train_b[["z_idx_bb9_pos", "is_expiry_day"]].to_numpy(dtype=np.float32),
            train_b["y_true"].to_numpy(dtype=np.int64),
            validation_b[["z_idx_bb9_pos", "is_expiry_day"]].to_numpy(dtype=np.float32),
            k=1,
            vote_threshold=0,
            candidate_spacing=1,
            mode="lorentzian",
            query_batch_size=1,
            reference_chunk_size=2,
        )
        self.assertEqual(int(pred_a[0]), int(pred_b[0]))

    def test_validation_grid_is_target_specific_when_label_rows_differ(self) -> None:
        frame = pd.DataFrame(
            {
                "DateTime": [
                    "2024-01-01 09:30",
                    "2024-01-01 09:31",
                    "2024-01-01 09:32",
                    "2024-01-02 09:30",
                ],
                "trade_date": [
                    "2024-01-01",
                    "2024-01-01",
                    "2024-01-01",
                    "2024-01-02",
                ],
                "minute_index": [0, 1, 2, 0],
                "split": ["train", "train", "train", "validation"],
                "dte_numeric": [1, 1, 1, 0],
                "weekday_numeric": [1, 1, 1, 2],
                "call_next_ret": [-0.02, 0.02, -0.01, 0.03],
                "put_next_ret": [-0.02, 0.02, -0.01, 0.03],
                "call_label": [-1.0, 1.0, -1.0, 1.0],
                "put_label": [-1.0, np.nan, -1.0, 1.0],
                "z_feature": [0.0, 1.0, 100.0, 1.1],
            }
        )

        call_grid = _build_validation_grid_for_target(
            frame,
            feature_columns=["z_feature"],
            target="call",
            feature_set_name="full_v1_default",
            k_grid=[1],
            vote_threshold_grid=[0],
            candidate_spacing_grid=[1],
            query_batch_size=1,
            reference_chunk_size=2,
        )
        put_grid = _build_validation_grid_for_target(
            frame,
            feature_columns=["z_feature"],
            target="put",
            feature_set_name="full_v1_default",
            k_grid=[1],
            vote_threshold_grid=[0],
            candidate_spacing_grid=[1],
            query_batch_size=1,
            reference_chunk_size=2,
        )

        self.assertGreater(float(call_grid["macro_f1"].iloc[0]), float(put_grid["macro_f1"].iloc[0]))

    def test_combined_validation_grid_matches_target_specific_outputs(self) -> None:
        frame = pd.DataFrame(
            {
                "DateTime": [
                    "2024-01-01 09:30",
                    "2024-01-01 09:31",
                    "2024-01-01 09:32",
                    "2024-01-02 09:30",
                ],
                "trade_date": [
                    "2024-01-01",
                    "2024-01-01",
                    "2024-01-01",
                    "2024-01-02",
                ],
                "minute_index": [0, 1, 2, 0],
                "split": ["train", "train", "train", "validation"],
                "dte_numeric": [1, 1, 1, 0],
                "weekday_numeric": [1, 1, 1, 2],
                "call_next_ret": [-0.02, 0.02, -0.01, 0.03],
                "put_next_ret": [-0.02, 0.02, -0.01, 0.03],
                "call_label": [-1.0, 1.0, -1.0, 1.0],
                "put_label": [-1.0, np.nan, -1.0, 1.0],
                "z_feature": [0.0, 10.0, 0.2, 9.9],
            }
        )
        combined = _build_validation_grids_for_targets(
            frame,
            feature_columns=["z_feature"],
            targets=("call", "put"),
            feature_set_name="full_v1_default",
            k_grid=[1],
            vote_threshold_grid=[0],
            candidate_spacing_grid=[1],
            query_batch_size=1,
            reference_chunk_size=2,
            quiet=True,
        ).sort_values(["target", "k", "vote_threshold"]).reset_index(drop=True)
        expected = pd.concat(
            [
                _build_validation_grid_for_target(
                    frame,
                    feature_columns=["z_feature"],
                    target=target,
                    feature_set_name="full_v1_default",
                    k_grid=[1],
                    vote_threshold_grid=[0],
                    candidate_spacing_grid=[1],
                    query_batch_size=1,
                    reference_chunk_size=2,
                )
                for target in ("call", "put")
            ],
            ignore_index=True,
        ).sort_values(["target", "k", "vote_threshold"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(combined, expected)

    def test_combined_validation_grid_reuses_neighbors_when_row_identity_matches(self) -> None:
        frame = pd.DataFrame(
            {
                "DateTime": [
                    "2024-01-01 09:30",
                    "2024-01-01 09:31",
                    "2024-01-01 09:32",
                    "2024-01-02 09:30",
                    "2024-01-02 09:31",
                ],
                "trade_date": [
                    "2024-01-01",
                    "2024-01-01",
                    "2024-01-01",
                    "2024-01-02",
                    "2024-01-02",
                ],
                "minute_index": [0, 1, 2, 0, 1],
                "split": ["train", "train", "train", "validation", "validation"],
                "dte_numeric": [1, 1, 1, 0, 0],
                "weekday_numeric": [1, 1, 1, 2, 2],
                "call_next_ret": [-0.02, 0.02, -0.01, 0.03, -0.04],
                "put_next_ret": [0.02, -0.02, 0.01, -0.03, 0.04],
                "call_label": [-1.0, 1.0, -1.0, 1.0, -1.0],
                "put_label": [1.0, -1.0, 1.0, -1.0, 1.0],
                "z_feature": [0.0, 10.0, 0.2, 9.9, 0.1],
            }
        )
        expected = pd.concat(
            [
                _build_validation_grid_for_target(
                    frame,
                    feature_columns=["z_feature"],
                    target=target,
                    feature_set_name="full_v1_default",
                    k_grid=[1, 2],
                    vote_threshold_grid=[0, 1],
                    candidate_spacing_grid=[1, 2],
                    query_batch_size=1,
                    reference_chunk_size=2,
                )
                for target in ("call", "put")
            ],
            ignore_index=True,
        ).sort_values(["target", "candidate_spacing", "k", "vote_threshold"]).reset_index(drop=True)

        with patch(
            "lorentzian_v1._build_validation_grid_for_target",
            side_effect=AssertionError("fallback branch should not run"),
        ):
            combined = _build_validation_grids_for_targets(
                frame,
                feature_columns=["z_feature"],
                targets=("call", "put"),
                feature_set_name="full_v1_default",
                k_grid=[1, 2],
                vote_threshold_grid=[0, 1],
                candidate_spacing_grid=[1, 2],
                query_batch_size=1,
                reference_chunk_size=2,
                quiet=True,
            )
        combined = combined.sort_values(
            ["target", "candidate_spacing", "k", "vote_threshold"]
        ).reset_index(drop=True)
        pd.testing.assert_frame_equal(combined, expected)

    def test_select_best_validation_config_uses_deterministic_tiebreakers(self) -> None:
        grid = pd.DataFrame(
            {
                "target": ["call", "call", "call"],
                "feature_set": ["full_v1_default"] * 3,
                "distance_mode": ["lorentzian"] * 3,
                "candidate_spacing": [4, 2, 1],
                "k": [16, 8, 32],
                "vote_threshold": [0, 1, 0],
                "macro_f1": [0.4, 0.4, 0.39],
                "balanced_accuracy": [0.5, 0.5, 0.8],
            }
        )
        selected = _select_best_validation_config(grid, "call")
        self.assertEqual(selected["k"], 8)
        self.assertEqual(selected["candidate_spacing"], 2)

    def test_distance_backend_cpu_and_auto_resolve(self) -> None:
        cpu_backend = _resolve_distance_backend("cpu")
        self.assertEqual(cpu_backend.resolved_device, "cpu")
        self.assertEqual(cpu_backend.backend, "numpy")
        auto_backend = _resolve_distance_backend("auto")
        self.assertIn(auto_backend.resolved_device, {"cpu", "cuda"})

    def test_distance_backend_rejects_invalid_device(self) -> None:
        with self.assertRaises(ValueError):
            _resolve_distance_backend("gpu")

    def test_cuda_distance_backend_fails_clearly_when_unavailable(self) -> None:
        if _resolve_distance_backend("auto").resolved_device == "cuda":
            self.skipTest("CUDA backend is available")
        with self.assertRaisesRegex(RuntimeError, "requires CuPy"):
            _resolve_distance_backend("cuda")

    def test_cuda_batched_topk_matches_cpu_when_available(self) -> None:
        if _resolve_distance_backend("auto").resolved_device != "cuda":
            self.skipTest("CUDA backend is unavailable")
        reference = np.array(
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [1.0, 1.0],
                [2.0, 2.0],
            ],
            dtype=np.float32,
        )
        query = np.array([[0.0, 0.0], [1.1, 0.9]], dtype=np.float32)
        reference_indices = np.arange(reference.shape[0], dtype=np.int64)
        cpu_indices, cpu_distances = _batched_topk_neighbors(
            query,
            reference,
            reference_indices,
            max_k=3,
            mode="lorentzian",
            query_batch_size=1,
            reference_chunk_size=2,
            max_workers=1,
            distance_device="cpu",
        )
        cuda_indices, cuda_distances = _batched_topk_neighbors(
            query,
            reference,
            reference_indices,
            max_k=3,
            mode="lorentzian",
            query_batch_size=1,
            reference_chunk_size=2,
            max_workers=1,
            distance_device="cuda",
        )
        np.testing.assert_array_equal(cuda_indices, cpu_indices)
        np.testing.assert_allclose(cuda_distances, cpu_distances, rtol=1e-6, atol=1e-6)

    def test_cuda_static_predictions_match_cpu_when_available(self) -> None:
        if _resolve_distance_backend("auto").resolved_device != "cuda":
            self.skipTest("CUDA backend is unavailable")
        X_reference = np.array(
            [[0.0, 0.0], [0.2, 0.1], [2.0, 2.0], [3.0, 3.0]],
            dtype=np.float32,
        )
        y_reference = np.array([-1, -1, 1, 1], dtype=np.int64)
        X_query = np.array([[0.1, 0.0], [2.5, 2.4]], dtype=np.float32)
        cpu_pred, cpu_score = _static_distance_predictions(
            X_reference,
            y_reference,
            X_query,
            k=2,
            vote_threshold=0,
            candidate_spacing=1,
            mode="manhattan",
            query_batch_size=1,
            reference_chunk_size=2,
            distance_device="cpu",
        )
        cuda_pred, cuda_score = _static_distance_predictions(
            X_reference,
            y_reference,
            X_query,
            k=2,
            vote_threshold=0,
            candidate_spacing=1,
            mode="manhattan",
            query_batch_size=1,
            reference_chunk_size=2,
            distance_device="cuda",
        )
        np.testing.assert_array_equal(cuda_pred, cpu_pred)
        np.testing.assert_allclose(cuda_score, cpu_score, rtol=1e-6, atol=1e-6)

    def test_cuda_validation_grid_matches_cpu_for_multiple_spacings_when_available(self) -> None:
        if _resolve_distance_backend("auto").resolved_device != "cuda":
            self.skipTest("CUDA backend is unavailable")
        frame = pd.DataFrame(
            {
                "DateTime": [
                    "2024-01-01 09:30",
                    "2024-01-01 09:31",
                    "2024-01-01 09:32",
                    "2024-01-01 09:33",
                    "2024-01-01 09:34",
                    "2024-01-01 09:35",
                    "2024-01-02 09:30",
                    "2024-01-02 09:31",
                    "2024-01-02 09:32",
                ],
                "trade_date": [
                    "2024-01-01",
                    "2024-01-01",
                    "2024-01-01",
                    "2024-01-01",
                    "2024-01-01",
                    "2024-01-01",
                    "2024-01-02",
                    "2024-01-02",
                    "2024-01-02",
                ],
                "minute_index": [0, 1, 2, 3, 4, 5, 0, 1, 2],
                "split": [
                    "train",
                    "train",
                    "train",
                    "train",
                    "train",
                    "train",
                    "validation",
                    "validation",
                    "validation",
                ],
                "dte_numeric": [1, 1, 1, 1, 1, 1, 0, 0, 0],
                "weekday_numeric": [1, 1, 1, 1, 1, 1, 2, 2, 2],
                "call_next_ret": [-0.02, 0.02, -0.01, 0.03, 0.01, -0.04, 0.03, -0.02, 0.04],
                "put_next_ret": [0.02, -0.02, 0.01, -0.03, -0.01, 0.04, -0.03, 0.02, -0.04],
                "call_label": [-1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0],
                "put_label": [1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0],
                "z_feature": [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 1.9, 7.9, 9.8],
            }
        )
        common_kwargs = {
            "feature_columns": ["z_feature"],
            "targets": ("call", "put"),
            "feature_set_name": "full_v1_default",
            "k_grid": [1, 2],
            "vote_threshold_grid": [0, 1],
            "candidate_spacing_grid": [1, 2, 4],
            "query_batch_size": 2,
            "reference_chunk_size": 3,
            "quiet": True,
        }
        cpu_grid = _build_validation_grids_for_targets(
            frame,
            **common_kwargs,
            distance_device="cpu",
        ).sort_values(["target", "candidate_spacing", "k", "vote_threshold"]).reset_index(drop=True)
        cuda_grid = _build_validation_grids_for_targets(
            frame,
            **common_kwargs,
            distance_device="cuda",
        ).sort_values(["target", "candidate_spacing", "k", "vote_threshold"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(cuda_grid, cpu_grid)

    def test_cuda_walkforward_predictions_match_cpu_when_available(self) -> None:
        if _resolve_distance_backend("auto").resolved_device != "cuda":
            self.skipTest("CUDA backend is unavailable")
        X = np.array(
            [
                [0.0, 0.0],
                [0.2, 0.1],
                [1.0, 1.0],
                [1.1, 1.2],
                [2.0, 2.0],
            ],
            dtype=np.float32,
        )
        y = np.array([-1, -1, 0, 1, 1], dtype=np.int64)
        eval_positions = np.array([0, 2, 4], dtype=np.int64)
        cpu_pred, cpu_score = _walkforward_distance_predictions(
            X,
            y,
            eval_positions=eval_positions,
            k=2,
            vote_threshold=0,
            candidate_spacing=2,
            mode="lorentzian",
            query_batch_size=2,
            reference_chunk_size=2,
            max_workers=1,
            distance_device="cpu",
            quiet=True,
        )
        cuda_pred, cuda_score = _walkforward_distance_predictions(
            X,
            y,
            eval_positions=eval_positions,
            k=2,
            vote_threshold=0,
            candidate_spacing=2,
            mode="lorentzian",
            query_batch_size=2,
            reference_chunk_size=2,
            max_workers=1,
            distance_device="cuda",
            quiet=True,
        )
        np.testing.assert_array_equal(cuda_pred, cpu_pred)
        np.testing.assert_allclose(cuda_score, cpu_score, rtol=1e-6, atol=1e-6, equal_nan=True)


class LorentzianV1IntegrationTests(unittest.TestCase):

    def test_freeze_report_on_real_v1_dataset(self) -> None:
        report = freeze_v1_dataset(CANONICAL_FEATURE_DATASET_ROOT, write_report=False)
        self.assertEqual(report["summary"]["days"], 488)
        self.assertEqual(report["summary"]["rows"], 488 * 301)
        self.assertIn("tau_call", report["label_thresholds"])
        self.assertIn("tau_put", report["label_thresholds"])
        self.assertIn("default_model_feature_columns_sha256", report)
        self.assertEqual(len(report["default_model_feature_columns_sha256"]), 64)
        self.assertIn("root_artifact_hashes", report)
        self.assertIn("_feature_manifest.json", report["root_artifact_hashes"])
        self.assertIn("_label_thresholds.json", report["root_artifact_hashes"])
        self.assertIn("_verification_report.json", report["root_artifact_hashes"])

    def test_train_suite_smoke_run_and_verify(self) -> None:
        output_root = Path(".test_tmp_lorentzian_v1").resolve()
        shutil.rmtree(output_root, ignore_errors=True)
        try:
            result = train_lorentzian_suite(
                dataset_root=CANONICAL_FEATURE_DATASET_ROOT,
                output_root=output_root,
                run_id="smoke-test",
                smoke=True,
                smoke_days_per_split=1,
                train_eval_rows=10,
                query_batch_size=4,
                reference_chunk_size=128,
                quiet=True,
            )
            run_root = result["run_root"]
            self.assertTrue((run_root / "metrics.csv").exists())
            self.assertTrue((run_root / "metrics_train.csv").exists())
            self.assertTrue((run_root / "metrics_validation.csv").exists())
            self.assertTrue((run_root / "metrics_test.csv").exists())
            self.assertTrue((run_root / "predictions.csv").exists())
            self.assertTrue((run_root / "predictions_validation.csv").exists())
            self.assertTrue((run_root / "selected_models.json").exists())
            self.assertTrue((run_root / "freeze_report.json").exists())
            self.assertTrue((run_root / "model_call.joblib").exists())
            self.assertTrue((run_root / "model_put.joblib").exists())

            report = verify_training_run(run_root)
            self.assertEqual(report["summary"]["issues_count"], 0)
            metrics = pd.read_csv(run_root / "metrics.csv")
            validation_grid = pd.read_csv(run_root / "validation_grid.csv")
            required_stage_rows = metrics[
                (metrics["model"] == "lorentzian_knn")
                & (metrics["stage"].isin(["validation", "test_primary"]))
            ]
            self.assertFalse(required_stage_rows.empty)
            self.assertEqual(set(validation_grid["feature_set"].unique()), {"full_v1_default"})
            selected_models = json.loads((run_root / "selected_models.json").read_text(encoding="utf-8"))
            run_config = json.loads((run_root / "run_config.json").read_text(encoding="utf-8"))
            self.assertEqual(selected_models["call"]["feature_set"], "full_v1_default")
            self.assertEqual(selected_models["put"]["feature_set"], "full_v1_default")
            self.assertEqual(run_config["requested_distance_device"], "cpu")
            self.assertEqual(run_config["resolved_distance_device"], "cpu")
            self.assertEqual(run_config["distance_backend"], "numpy")
            self.assertTrue(
                (
                    metrics["metric_name"]
                    == "macro_f1_gap_vs_train_walkforward"
                ).any()
            )
        finally:
            shutil.rmtree(output_root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

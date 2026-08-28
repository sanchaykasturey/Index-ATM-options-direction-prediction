from __future__ import annotations

import json
import shutil
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from feature_dataset import FEATURE_MANIFEST_FILENAME, LABEL_THRESHOLDS_FILENAME, VERIFICATION_REPORT_FILENAME
from feature_dataset_v2 import (
    CANONICAL_FEATURE_V2_DATASET_ROOT,
    CANONICAL_FEATURE_V3_CONTRACT_AWARE_DATASET_ROOT,
    REGIME_THRESHOLDS_FILENAME,
)
from lorentzian_v1 import (
    CONFUSION_MATRIX_FILENAME,
    METRICS_FILENAME,
    METRICS_TEST_FILENAME,
    METRICS_TRAIN_FILENAME,
    METRICS_VALIDATION_FILENAME,
    MODEL_CALL_FILENAME,
    MODEL_PUT_FILENAME,
    PREDICTIONS_FILENAME,
    PREDICTIONS_TEST_PRIMARY_FILENAME,
    PREDICTIONS_TEST_TRAIN_ONLY_FILENAME,
    PREDICTIONS_TRAIN_FILENAME,
    PREDICTIONS_VALIDATION_FILENAME,
    REQUIRED_METRIC_COLUMNS,
    REQUIRED_PREDICTION_COLUMNS,
    RETURN_DIAGNOSTICS_FILENAME,
    RUN_CONFIG_FILENAME,
    RUN_SUMMARY_FILENAME,
    SEGMENT_DIAGNOSTICS_FILENAME,
    SELECTED_MODELS_FILENAME,
    TRAINING_VERIFICATION_FILENAME,
    VALIDATION_GRID_FILENAME,
    _static_distance_predictions,
    _distance_chunk,
    _vote_from_neighbor_labels,
    load_feature_dataset,
)
from lorentzian_v2 import (
    CANONICAL_LC_V2_OUTPUT_ROOT,
    DEFAULT_V1_BENCHMARK_RUN_ROOT,
    FEATURE_ABLATION_SUMMARY_FILENAME,
    REGIME_COLUMNS,
    REGIME_FILTER_DIAGNOSTICS_FILENAME,
    V2_TEST_ANALYSIS_FILENAME,
    V2_VS_V1_COMPARISON_FILENAME,
    _default_ablation_feature_set_names_v2,
    _benchmark_comparison_scope,
    _regime_lambda_grid_for_stage,
    _resolve_experiment_stage_v2,
    build_feature_sets_v2,
    freeze_v2_dataset,
    train_lorentzian_suite_v2,
    verify_training_run_v2,
)


class LorentzianV2UnitTests(unittest.TestCase):

    def test_same_contract_dataset_disables_rolling_atm_benchmark_comparison(self) -> None:
        manifest = json.loads(
            (CANONICAL_FEATURE_V3_CONTRACT_AWARE_DATASET_ROOT / FEATURE_MANIFEST_FILENAME).read_text(
                encoding="utf-8"
            )
        )
        scope = _benchmark_comparison_scope(manifest)
        self.assertFalse(scope["eligible"])
        self.assertEqual(scope["option_contract_handling"], "same_contract")

    def test_group_weighted_distance_math(self) -> None:
        query = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
        reference = np.array([[1.0, 3.0, 7.0]], dtype=np.float32)
        weights = np.array([0.5, 0.5, 1.0], dtype=np.float32)
        actual = _distance_chunk(query, reference, mode="lorentzian", feature_weights=weights)
        expected = 0.5 * np.log1p(1.0) + 0.5 * np.log1p(3.0) + np.log1p(7.0)
        self.assertAlmostEqual(float(actual[0, 0]), float(expected), places=7)

    def test_inverse_distance_voting_prefers_closer_neighbor(self) -> None:
        labels = np.array([[-1, 1]], dtype=np.int64)
        distances = np.array([[10.0, 1.0]], dtype=np.float64)
        pred, score = _vote_from_neighbor_labels(
            labels,
            k=2,
            vote_threshold=0,
            neighbor_distances=distances,
            vote_weighting="inverse_distance",
        )
        self.assertEqual(int(pred[0]), 1)
        self.assertGreater(float(score[0]), 0.0)

    def test_class_vote_can_differ_from_legacy_signed_sum(self) -> None:
        labels = np.array([[1, 1, -1, -1, 0]], dtype=np.int64)
        legacy_pred, legacy_score = _vote_from_neighbor_labels(
            labels,
            k=5,
            vote_threshold=0,
            vote_weighting="uniform",
            vote_rule="legacy_signed_sum",
        )
        class_pred, class_score = _vote_from_neighbor_labels(
            labels,
            k=5,
            vote_threshold=0,
            vote_weighting="uniform",
            vote_rule="class_vote",
        )
        self.assertEqual(int(legacy_pred[0]), 0)
        self.assertEqual(int(class_pred[0]), -1)
        self.assertEqual(float(legacy_score[0]), 0.0)
        self.assertEqual(float(class_score[0]), 0.0)

    def test_native_manhattan_class_vote_matches_sklearn_knn(self) -> None:
        from sklearn.neighbors import KNeighborsClassifier  # type: ignore

        X_reference = np.array([[0.0], [2.0], [3.0]], dtype=np.float32)
        y_reference = np.array([-1, 1, 1], dtype=np.int64)
        X_query = np.array([[2.1], [2.9]], dtype=np.float32)
        native_pred, _ = _static_distance_predictions(
            X_reference,
            y_reference,
            X_query,
            k=3,
            vote_threshold=0,
            candidate_spacing=1,
            mode="manhattan",
            query_batch_size=2,
            reference_chunk_size=8,
            distance_device="cpu",
            vote_rule="class_vote",
        )
        sklearn_model = KNeighborsClassifier(metric="manhattan", n_neighbors=3, weights="uniform")
        sklearn_model.fit(X_reference, y_reference)
        sklearn_pred = sklearn_model.predict(X_query)
        np.testing.assert_array_equal(native_pred.astype(np.int64), sklearn_pred.astype(np.int64))

    def test_build_feature_sets_v2_are_non_empty_and_default_safe(self) -> None:
        bundle = load_feature_dataset(CANONICAL_FEATURE_V2_DATASET_ROOT)
        feature_sets = build_feature_sets_v2(bundle.manifest)
        self.assertIn("full_v2_default", feature_sets)
        self.assertIn("v2_full_gated_default", feature_sets)
        self.assertIn("v2_compact_base", feature_sets)
        self.assertIn("v2_base_plus_multiscale_rv", feature_sets)
        self.assertIn("v2_base_plus_acf_clustering", feature_sets)
        self.assertIn("v2_base_plus_cross_relational", feature_sets)
        self.assertIn("v2_base_plus_formal_fractal", feature_sets)
        self.assertIn("v2_base_plus_repaired_roughness", feature_sets)
        self.assertIn("v2_plus_formal_fractal", feature_sets)
        self.assertIn("v2_plus_repaired_roughness", feature_sets)
        self.assertIn("v2_no_relational_clustering", feature_sets)
        self.assertIn("v2_v1_compatible_features", feature_sets)
        self.assertIn("compact_cross_rel_v1", feature_sets)
        self.assertIn("compact_fractal_v1", feature_sets)
        self.assertIn("compact_hybrid_v1", feature_sets)
        self.assertIn("stacked_hybrid_v1", feature_sets)
        self.assertGreaterEqual(len(feature_sets["v2_plus_formal_fractal"]), len(feature_sets["full_v2_default"]))
        self.assertLessEqual(len(feature_sets["compact_hybrid_v1"]), 35)
        for columns in feature_sets.values():
            self.assertTrue(columns)
            self.assertNotIn("call_label", columns)
            self.assertNotIn("put_label", columns)
            self.assertNotIn("call_next_ret", columns)
            self.assertNotIn("put_next_ret", columns)

    def test_default_ablation_feature_sets_exist_and_exclude_primary(self) -> None:
        bundle = load_feature_dataset(CANONICAL_FEATURE_V2_DATASET_ROOT)
        feature_sets = build_feature_sets_v2(bundle.manifest)
        ablations = _default_ablation_feature_set_names_v2(feature_sets)
        self.assertEqual(
            ablations,
            [
                "v2_v1_compatible_features",
                "v2_base_plus_multiscale_rv",
                "v2_base_plus_acf_clustering",
                "v2_base_plus_cross_relational",
                "v2_base_plus_formal_fractal",
                "v2_base_plus_repaired_roughness",
            ],
        )
        self.assertNotIn("full_v2_default", ablations)

    def test_resolve_experiment_stage_matches_plan(self) -> None:
        self.assertEqual(
            _resolve_experiment_stage_v2(label_mode="fixed", requested_stage="auto"),
            "v2a",
        )
        self.assertEqual(
            _resolve_experiment_stage_v2(label_mode="combined_dynamic", requested_stage="auto"),
            "v2c",
        )
        self.assertEqual(_regime_lambda_grid_for_stage(smoke=False, experiment_stage="v2a"), [0.0])
        self.assertEqual(_regime_lambda_grid_for_stage(smoke=False, experiment_stage="v2b"), [0.0])
        self.assertGreater(len(_regime_lambda_grid_for_stage(smoke=False, experiment_stage="v2c")), 1)
        with self.assertRaises(ValueError):
            _resolve_experiment_stage_v2(label_mode="fixed", requested_stage="v2c")
        with self.assertRaises(ValueError):
            _resolve_experiment_stage_v2(label_mode="combined_dynamic", requested_stage="v2a")

    def test_lambda_zero_matches_plain_lorentzian(self) -> None:
        X_reference = np.array(
            [
                [0.0, 0.0],
                [0.2, 0.2],
                [2.0, 2.0],
            ],
            dtype=np.float32,
        )
        y_reference = np.array([-1, 1, 1], dtype=np.int64)
        X_query = np.array([[0.1, 0.1], [1.8, 1.9]], dtype=np.float32)
        reference_regime = np.array([[0.0, 0.0, 0.0], [2.0, 2.0, 2.0], [1.0, 1.0, 1.0]], dtype=np.float32)
        query_regime = np.array([[2.0, 2.0, 2.0], [0.0, 0.0, 0.0]], dtype=np.float32)

        plain_pred, plain_score = _static_distance_predictions(
            X_reference,
            y_reference,
            X_query,
            k=1,
            vote_threshold=0,
            candidate_spacing=1,
            mode="lorentzian",
            query_batch_size=1,
            reference_chunk_size=2,
            distance_device="cpu",
        )
        regime_pred, regime_score = _static_distance_predictions(
            X_reference,
            y_reference,
            X_query,
            k=1,
            vote_threshold=0,
            candidate_spacing=1,
            mode="lorentzian",
            query_batch_size=1,
            reference_chunk_size=2,
            distance_device="cpu",
            reference_regime_matrix=reference_regime,
            query_regime_matrix=query_regime,
            regime_lambda=0.0,
        )
        np.testing.assert_array_equal(regime_pred, plain_pred)
        np.testing.assert_allclose(regime_score, plain_score, atol=1e-12)

    def test_regime_penalty_can_change_neighbor_choice(self) -> None:
        X_reference = np.array(
            [
                [0.00, 0.00],
                [0.04, 0.00],
            ],
            dtype=np.float32,
        )
        y_reference = np.array([-1, 1], dtype=np.int64)
        X_query = np.array([[0.015, 0.00]], dtype=np.float32)
        reference_regime = np.array(
            [
                [0.0, 0.0, 0.0],
                [2.0, 2.0, 2.0],
            ],
            dtype=np.float32,
        )
        query_regime = np.array([[2.0, 2.0, 2.0]], dtype=np.float32)

        plain_pred, _ = _static_distance_predictions(
            X_reference,
            y_reference,
            X_query,
            k=1,
            vote_threshold=0,
            candidate_spacing=1,
            mode="lorentzian",
            query_batch_size=1,
            reference_chunk_size=2,
            distance_device="cpu",
        )
        regime_pred, _ = _static_distance_predictions(
            X_reference,
            y_reference,
            X_query,
            k=1,
            vote_threshold=0,
            candidate_spacing=1,
            mode="lorentzian",
            query_batch_size=1,
            reference_chunk_size=2,
            distance_device="cpu",
            reference_regime_matrix=reference_regime,
            query_regime_matrix=query_regime,
            regime_lambda=8.0,
        )
        self.assertEqual(int(plain_pred[0]), -1)
        self.assertEqual(int(regime_pred[0]), 1)

    def test_freeze_v2_dataset_includes_regime_threshold_hash(self) -> None:
        report = freeze_v2_dataset(CANONICAL_FEATURE_V2_DATASET_ROOT, write_report=False)
        self.assertEqual(report["summary"]["days"], 488)
        self.assertIn("regime_thresholds_sha256", report)
        self.assertEqual(len(report["regime_thresholds_sha256"]), 64)
        self.assertIn("root_artifact_hashes", report)
        self.assertIn(REGIME_THRESHOLDS_FILENAME, report["root_artifact_hashes"])
        self.assertIn(FEATURE_MANIFEST_FILENAME, report["root_artifact_hashes"])
        self.assertIn(LABEL_THRESHOLDS_FILENAME, report["root_artifact_hashes"])
        self.assertIn(VERIFICATION_REPORT_FILENAME, report["root_artifact_hashes"])

    def test_verify_training_run_v2_handles_missing_root(self) -> None:
        missing_root = Path(".definitely_missing_v2_run").resolve()
        report = verify_training_run_v2(missing_root)
        self.assertEqual(report["summary"]["issues_count"], 1)
        self.assertIn("Run root does not exist", report["issues"][0])

    def test_verify_training_run_v2_flags_missing_regime_lambda(self) -> None:
        run_root = Path(".test_tmp_v2_verify_missing_lambda").resolve()
        shutil.rmtree(run_root, ignore_errors=True)
        run_root.mkdir(parents=True, exist_ok=True)
        try:
            (run_root / "confusion_matrices").mkdir(parents=True, exist_ok=True)
            (run_root / "confusion_matrices" / "placeholder.csv").write_text("a\n", encoding="utf-8")

            freeze_report = {
                "root_artifact_hashes": {
                    FEATURE_MANIFEST_FILENAME: "0" * 64,
                    LABEL_THRESHOLDS_FILENAME: "1" * 64,
                    VERIFICATION_REPORT_FILENAME: "2" * 64,
                    REGIME_THRESHOLDS_FILENAME: "3" * 64,
                }
            }
            (run_root / "freeze_report.json").write_text(json.dumps(freeze_report), encoding="utf-8")
            (run_root / RUN_CONFIG_FILENAME).write_text(
                json.dumps(
                    {
                        "dataset_root": str(CANONICAL_FEATURE_V2_DATASET_ROOT),
                        "regime_lambda_grid": [0.0, 4.0],
                    }
                ),
                encoding="utf-8",
            )
            pd.DataFrame(
                [
                    {
                        "target": "call",
                        "feature_set": "full_v2_default",
                        "distance_mode": "lorentzian",
                        "candidate_spacing": 1,
                        "regime_lambda": 0.0,
                        "k": 8,
                        "vote_threshold": 0,
                        "macro_f1": 0.1,
                        "balanced_accuracy": 0.1,
                    }
                ]
            ).to_csv(run_root / VALIDATION_GRID_FILENAME, index=False)
            (run_root / SELECTED_MODELS_FILENAME).write_text(
                json.dumps(
                    {
                        "call": {
                            "target": "call",
                            "model": "lorentzian_knn",
                            "feature_set": "full_v2_default",
                        },
                        "put": {
                            "target": "put",
                            "model": "lorentzian_knn",
                            "feature_set": "full_v2_default",
                        },
                    }
                ),
                encoding="utf-8",
            )
            pd.DataFrame(columns=sorted(REQUIRED_METRIC_COLUMNS)).to_csv(run_root / METRICS_FILENAME, index=False)
            pd.DataFrame(columns=sorted(REQUIRED_METRIC_COLUMNS)).to_csv(run_root / METRICS_TRAIN_FILENAME, index=False)
            pd.DataFrame(columns=sorted(REQUIRED_METRIC_COLUMNS)).to_csv(run_root / METRICS_VALIDATION_FILENAME, index=False)
            pd.DataFrame(columns=sorted(REQUIRED_METRIC_COLUMNS)).to_csv(run_root / METRICS_TEST_FILENAME, index=False)
            pd.DataFrame(columns=sorted(REQUIRED_PREDICTION_COLUMNS)).to_csv(run_root / PREDICTIONS_FILENAME, index=False)
            pd.DataFrame(columns=sorted(REQUIRED_PREDICTION_COLUMNS)).to_csv(run_root / PREDICTIONS_TRAIN_FILENAME, index=False)
            pd.DataFrame(columns=sorted(REQUIRED_PREDICTION_COLUMNS)).to_csv(run_root / PREDICTIONS_VALIDATION_FILENAME, index=False)
            pd.DataFrame(columns=sorted(REQUIRED_PREDICTION_COLUMNS)).to_csv(run_root / PREDICTIONS_TEST_PRIMARY_FILENAME, index=False)
            pd.DataFrame(columns=sorted(REQUIRED_PREDICTION_COLUMNS)).to_csv(run_root / PREDICTIONS_TEST_TRAIN_ONLY_FILENAME, index=False)
            pd.DataFrame().to_csv(run_root / CONFUSION_MATRIX_FILENAME, index=False)
            pd.DataFrame().to_csv(run_root / RETURN_DIAGNOSTICS_FILENAME, index=False)
            pd.DataFrame().to_csv(run_root / SEGMENT_DIAGNOSTICS_FILENAME, index=False)
            pd.DataFrame(
                columns=["target", "metric_name", "v1_value", "v2_value", "delta_v2_minus_v1"]
            ).to_csv(run_root / V2_VS_V1_COMPARISON_FILENAME, index=False)
            pd.DataFrame().to_csv(run_root / REGIME_FILTER_DIAGNOSTICS_FILENAME, index=False)
            pd.DataFrame().to_csv(run_root / FEATURE_ABLATION_SUMMARY_FILENAME, index=False)
            (run_root / RUN_SUMMARY_FILENAME).write_text("summary", encoding="utf-8")
            (run_root / V2_TEST_ANALYSIS_FILENAME).write_text("analysis", encoding="utf-8")

            report = verify_training_run_v2(run_root)
            self.assertTrue(
                any("missing regime_lambda" in issue for issue in report["issues"]),
                msg=report["issues"],
            )
            self.assertTrue((run_root / TRAINING_VERIFICATION_FILENAME).exists())
        finally:
            shutil.rmtree(run_root, ignore_errors=True)


class LorentzianV2IntegrationTests(unittest.TestCase):

    def test_train_suite_v2_smoke_run_and_verify(self) -> None:
        if not DEFAULT_V1_BENCHMARK_RUN_ROOT.exists():
            self.skipTest("Frozen V1 benchmark run is unavailable")

        output_root = Path(".test_tmp_lorentzian_v2").resolve()
        shutil.rmtree(output_root, ignore_errors=True)
        try:
            result = train_lorentzian_suite_v2(
                dataset_root=CANONICAL_FEATURE_V2_DATASET_ROOT,
                output_root=output_root,
                benchmark_run_root=DEFAULT_V1_BENCHMARK_RUN_ROOT,
                run_id="smoke-test",
                smoke=True,
                smoke_days_per_split=1,
                train_eval_rows=10,
                query_batch_size=4,
                reference_chunk_size=128,
                distance_device="cpu",
                quiet=True,
            )
            run_root = result["run_root"]
            self.assertEqual(run_root, output_root / "smoke-test")
            for artifact_name in (
                METRICS_FILENAME,
                METRICS_TRAIN_FILENAME,
                METRICS_VALIDATION_FILENAME,
                METRICS_TEST_FILENAME,
                PREDICTIONS_FILENAME,
                PREDICTIONS_VALIDATION_FILENAME,
                VALIDATION_GRID_FILENAME,
                SELECTED_MODELS_FILENAME,
                MODEL_CALL_FILENAME,
                MODEL_PUT_FILENAME,
                V2_VS_V1_COMPARISON_FILENAME,
                REGIME_FILTER_DIAGNOSTICS_FILENAME,
                FEATURE_ABLATION_SUMMARY_FILENAME,
                V2_TEST_ANALYSIS_FILENAME,
            ):
                self.assertTrue((run_root / artifact_name).exists(), artifact_name)

            report = verify_training_run_v2(run_root)
            self.assertEqual(report["summary"]["issues_count"], 0, msg=report["issues"])

            validation_grid = pd.read_csv(run_root / VALIDATION_GRID_FILENAME)
            self.assertEqual(set(validation_grid["feature_set"].astype(str).unique()), {"full_v2_default"})
            self.assertIn("regime_lambda", validation_grid.columns)

            selected_models = json.loads((run_root / SELECTED_MODELS_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(selected_models["call"]["feature_set"], "full_v2_default")
            self.assertEqual(selected_models["put"]["feature_set"], "full_v2_default")
            self.assertIn("regime_lambda", selected_models["call"])
            self.assertIn("regime_lambda", selected_models["put"])

            run_config = json.loads((run_root / RUN_CONFIG_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(run_config["requested_distance_device"], "cpu")
            self.assertEqual(run_config["resolved_distance_device"], "cpu")
            self.assertEqual(run_config["distance_backend"], "numpy")
            self.assertEqual(run_config["experiment_stage"], "V2a")
            self.assertEqual(run_config["regime_lambda_grid"], [0.0])
            self.assertEqual(run_config["pipeline_mode"], "legacy")

            comparison = pd.read_csv(run_root / V2_VS_V1_COMPARISON_FILENAME)
            self.assertFalse(comparison.empty)
            self.assertTrue(((comparison["target"] == "aggregate_avg") & (comparison["metric_name"] == "macro_f1")).any())

            call_payload = json.loads((run_root / SELECTED_MODELS_FILENAME).read_text(encoding="utf-8"))["call"]
            self.assertIn(call_payload["distance_mode"], {"lorentzian", "manhattan"})

            model_call = pd.read_csv(run_root / PREDICTIONS_TEST_PRIMARY_FILENAME)
            self.assertIn("lorentzian_knn", set(model_call["model"].astype(str).unique()))
        finally:
            shutil.rmtree(output_root, ignore_errors=True)

    def test_train_suite_v2_recovery_smoke_run_and_verify(self) -> None:
        if not DEFAULT_V1_BENCHMARK_RUN_ROOT.exists():
            self.skipTest("Frozen V1 benchmark run is unavailable")

        output_root = Path(".test_tmp_lorentzian_v2_recovery").resolve()
        shutil.rmtree(output_root, ignore_errors=True)
        try:
            result = train_lorentzian_suite_v2(
                dataset_root=CANONICAL_FEATURE_V2_DATASET_ROOT,
                output_root=output_root,
                benchmark_run_root=DEFAULT_V1_BENCHMARK_RUN_ROOT,
                run_id="smoke-recovery-test",
                smoke=True,
                smoke_days_per_split=1,
                train_eval_rows=10,
                query_batch_size=4,
                reference_chunk_size=128,
                distance_device="cpu",
                pipeline_mode="recovery",
                model_families=("rf", "sklearn_knn_manhattan"),
                feature_bundles=("compact_cross_rel_v1", "stacked_hybrid_v1"),
                vote_rule="class_vote",
                use_idx_stack=True,
                quiet=True,
            )
            run_root = result["run_root"]
            report = verify_training_run_v2(run_root)
            self.assertEqual(report["summary"]["issues_count"], 0, msg=report["issues"])

            run_config = json.loads((run_root / RUN_CONFIG_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(run_config["pipeline_mode"], "recovery")
            self.assertEqual(run_config["vote_rule"], "class_vote")
            self.assertTrue(run_config["use_idx_stack"])

            validation_grid = pd.read_csv(run_root / VALIDATION_GRID_FILENAME)
            self.assertIn("model_family", validation_grid.columns)
            self.assertIn("feature_bundle", validation_grid.columns)
            self.assertIn("vote_rule", validation_grid.columns)
            self.assertTrue(
                set(validation_grid["feature_bundle"].astype(str).unique()).issubset({"compact_cross_rel_v1", "stacked_hybrid_v1"})
            )

            selected_models = json.loads((run_root / SELECTED_MODELS_FILENAME).read_text(encoding="utf-8"))
            self.assertIn(selected_models["call"]["model_family"], {"rf", "sklearn_knn_manhattan"})
            self.assertIn(selected_models["put"]["model_family"], {"rf", "sklearn_knn_manhattan"})

            predictions = pd.read_csv(run_root / PREDICTIONS_FILENAME)
            self.assertIn("model_family", predictions.columns)
            self.assertIn("feature_bundle", predictions.columns)
            self.assertIn("confidence_score", predictions.columns)
        finally:
            shutil.rmtree(output_root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

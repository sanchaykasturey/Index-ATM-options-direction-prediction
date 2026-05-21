from __future__ import annotations

import shutil
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from feature_dataset_v2 import (
    CANONICAL_V2_SOURCE_DATASET_ROOT,
    _add_regime_features,
    _apply_dynamic_tau,
    _build_train_clip_thresholds,
    _deterministic_prune_correlated_columns,
    build_feature_dataset_v2,
    load_repaired_feature_dataset,
    verify_feature_dataset_v2,
)


class FeatureDatasetV2UnitTests(unittest.TestCase):
    def test_dynamic_tau_uses_train_only(self) -> None:
        frame_a = pd.DataFrame(
            {
                "split": ["train"] * 6 + ["validation"] * 2 + ["test"] * 2,
                "dte_bucket": ["0", "0", "1", "1", "2+", "2+", "0", "1", "2+", "2+"],
                "time_bucket": ["open", "open", "mid", "mid", "late", "late", "open", "mid", "late", "late"],
                "call_next_ret": [0.01, -0.02, 0.03, -0.04, 0.05, -0.06, 0.02, -0.02, 0.5, -0.5],
            }
        )
        frame_b = frame_a.copy()
        frame_b.loc[8:, "call_next_ret"] = [10.0, -10.0]

        out_a, meta_a = _apply_dynamic_tau(
            frame_a,
            target="call",
            mode_name="dynamic_dte_time",
            grouping=["dte_bucket", "time_bucket"],
            fallback_groupings=[["time_bucket"]],
            next_ret_column="call_next_ret",
            min_rows=2,
        )
        out_b, meta_b = _apply_dynamic_tau(
            frame_b,
            target="call",
            mode_name="dynamic_dte_time",
            grouping=["dte_bucket", "time_bucket"],
            fallback_groupings=[["time_bucket"]],
            next_ret_column="call_next_ret",
            min_rows=2,
        )

        self.assertEqual(meta_a["global_tau"], meta_b["global_tau"])
        pd.testing.assert_series_equal(
            out_a["call_tau_dynamic_dte_time"],
            out_b["call_tau_dynamic_dte_time"],
            check_names=False,
        )
        pd.testing.assert_series_equal(
            out_a["call_label_dynamic_dte_time"],
            out_b["call_label_dynamic_dte_time"],
            check_names=False,
        )

    def test_feature_pruning_is_deterministic(self) -> None:
        train_frame = pd.DataFrame(
            {
                "a": [0.0, 1.0, 2.0, 3.0],
                "b": [0.0, 1.0, 2.0, 3.0],
                "c": [3.0, 2.0, 1.0, 0.0],
            }
        )
        result_one = _deterministic_prune_correlated_columns(train_frame, ["a", "b", "c"], threshold=0.98)
        result_two = _deterministic_prune_correlated_columns(train_frame, ["a", "b", "c"], threshold=0.98)
        self.assertEqual(result_one["pruned_columns"], ["a"])
        self.assertEqual(result_one, result_two)

    def test_train_only_clip_thresholds_skip_discrete_columns(self) -> None:
        train_frame = pd.DataFrame(
            {
                "continuous": [0.0, 1.0, 2.0, 100.0],
                "weekday_1": [0, 1, 0, 1],
                "call_regime_cluster_bucket": [-1, 0, 1, 1],
            }
        )
        thresholds = _build_train_clip_thresholds(train_frame, list(train_frame.columns))
        self.assertIn("continuous", thresholds)
        self.assertNotIn("weekday_1", thresholds)
        self.assertNotIn("call_regime_cluster_bucket", thresholds)

    def test_regime_thresholds_are_per_instrument(self) -> None:
        frame = pd.DataFrame(
            {
                "split": ["train"] * 6 + ["validation"] * 2,
                "idx_absret_mean3_roughness_bounded_24": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.1, 0.6],
                "call_absret_mean3_roughness_bounded_24": [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.1, 1.5],
                "put_absret_mean3_roughness_bounded_24": [2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 2.1, 2.9],
                "idx_absret_acf_mean_1_8": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.2, 0.5],
                "call_absret_acf_mean_1_8": [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.2, 1.5],
                "put_absret_acf_mean_1_8": [2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.2, 2.5],
                "idx_rv_scale_slope_3_8_24": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.02, 0.05],
                "call_rv_scale_slope_3_8_24": [0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.12, 0.18],
                "put_rv_scale_slope_3_8_24": [0.30, 0.32, 0.34, 0.36, 0.38, 0.40, 0.32, 0.38],
            }
        )
        out, thresholds = _add_regime_features(frame)
        idx_q33 = thresholds["signals"]["roughness"]["idx"]["q33"]
        call_q33 = thresholds["signals"]["roughness"]["call"]["q33"]
        put_q33 = thresholds["signals"]["roughness"]["put"]["q33"]
        self.assertNotEqual(idx_q33, call_q33)
        self.assertNotEqual(call_q33, put_q33)
        self.assertIn("idx_regime_score", out.columns)
        self.assertIn("option_avg_regime_score_minus_idx", out.columns)


class FeatureDatasetV2IntegrationTests(unittest.TestCase):
    def test_build_and_verify_real_repaired_v2_dataset(self) -> None:
        output_root = Path(".test_tmp_features_v2").resolve()
        shutil.rmtree(output_root, ignore_errors=True)
        try:
            result = build_feature_dataset_v2(
                source_root=CANONICAL_V2_SOURCE_DATASET_ROOT,
                output_root=output_root,
            )
            self.assertEqual(result["summary"]["days"], 488)
            self.assertEqual(result["summary"]["split_counts"]["train"], 102641)
            self.assertGreater(
                result["summary"]["default_model_feature_columns"],
                0,
            )
            report = verify_feature_dataset_v2(output_root)
            self.assertEqual(report["summary"]["issues_count"], 0)
            bundle = load_repaired_feature_dataset(output_root)
            self.assertIn("full_gated_default", bundle.manifest["feature_set_columns"])
            self.assertIn("call_label_dynamic_combined", bundle.frame.columns)
            self.assertIn("idx_regime_score", bundle.frame.columns)
        finally:
            shutil.rmtree(output_root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import shutil
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from feature_dataset_v2 import (
    CANONICAL_V2_SOURCE_DATASET_ROOT,
    build_feature_dataset_v2,
)
from lorentzian_v2 import (
    _apply_clip_thresholds,
    _distance_chunk_v2,
    _feature_family_indices,
    _resolved_family_weights,
    _walkforward_distance_predictions_v2,
    train_lorentzian_suite_v2,
    verify_training_run_v2,
)


class LorentzianV2UnitTests(unittest.TestCase):
    def test_group_weighted_distance_math(self) -> None:
        query = np.array([[1.0, 10.0]], dtype=np.float32)
        reference = np.array([[0.0, 0.0]], dtype=np.float32)
        feature_groups = {
            "local_state": np.array([0], dtype=np.int64),
            "formal_fractal": np.array([1], dtype=np.int64),
        }
        family_weights = {"local_state": 1.0, "formal_fractal": 2.0}
        distances = _distance_chunk_v2(
            query,
            reference,
            distance_mode="manhattan",
            distance_variant="group_weighted",
            feature_groups=feature_groups,
            family_weights=family_weights,
            query_regime_chunk=None,
            reference_regime_chunk=None,
            regime_lambda=0.0,
        )
        self.assertEqual(distances.shape, (1, 1))
        self.assertAlmostEqual(float(distances[0, 0]), 21.0, places=10)

    def test_walkforward_predictions_use_only_past_rows(self) -> None:
        X = np.array([[0.0], [0.2], [10.0]], dtype=np.float32)
        y = np.array([-1, 1, -1], dtype=np.int64)
        feature_groups = {"local_state": np.array([0], dtype=np.int64)}
        family_weights = {"local_state": 1.0}
        pred, score = _walkforward_distance_predictions_v2(
            X,
            y,
            eval_positions=np.array([1, 2], dtype=np.int64),
            k=1,
            vote_threshold=0.0,
            vote_mode="uniform",
            candidate_spacing=1,
            distance_mode="lorentzian",
            distance_variant="plain",
            feature_groups=feature_groups,
            family_weights=family_weights,
            reference_chunk_size=4,
            regime_matrix=None,
            regime_lambda=0.0,
            max_workers=1,
        )
        self.assertEqual(int(pred[0]), -1)
        self.assertEqual(float(score[0]), -1.0)
        self.assertEqual(int(pred[1]), 1)
        self.assertEqual(float(score[1]), 1.0)

    def test_clip_thresholds_use_train_bounds(self) -> None:
        frame = pd.DataFrame({"feature": [0.0, 1.0, 100.0]})
        clipped = _apply_clip_thresholds(
            frame,
            {
                "feature": {
                    "lower": 0.0,
                    "upper": 2.0,
                    "lower_quantile": 0.001,
                    "upper_quantile": 0.999,
                }
            },
        )
        self.assertEqual(float(clipped.loc[2, "feature"]), 2.0)

    def test_feature_family_indices_and_weights(self) -> None:
        feature_columns = ["z_idx_bb9_pos", "z_idx_rv_3_to_24", "idx_regime_score"]
        family_map = {
            "z_idx_bb9_pos": "local_state",
            "z_idx_rv_3_to_24": "multiscale",
            "idx_regime_score": "regime",
        }
        groups = _feature_family_indices(feature_columns, family_map)
        self.assertEqual(groups["local_state"].tolist(), [0])
        self.assertEqual(groups["multiscale"].tolist(), [1])
        weights = _resolved_family_weights(groups, "multiscale_focus")
        self.assertGreater(weights["multiscale"], weights["local_state"])


class LorentzianV2IntegrationTests(unittest.TestCase):
    def test_smoke_train_suite_and_verify(self) -> None:
        dataset_root = Path(".test_tmp_v2_dataset").resolve()
        output_root = Path(".test_tmp_lorentzian_v2").resolve()
        shutil.rmtree(dataset_root, ignore_errors=True)
        shutil.rmtree(output_root, ignore_errors=True)
        try:
            build_feature_dataset_v2(
                source_root=CANONICAL_V2_SOURCE_DATASET_ROOT,
                output_root=dataset_root,
            )
            result = train_lorentzian_suite_v2(
                dataset_root=dataset_root,
                output_root=output_root,
                run_id="smoke-test",
                smoke=True,
                smoke_days_per_split=1,
                train_eval_rows=10,
                query_batch_size=4,
                reference_chunk_size=128,
                max_workers=1,
            )
            run_root = result["run_root"]
            self.assertTrue((run_root / "metrics.csv").exists())
            self.assertTrue((run_root / "validation_grid.csv").exists())
            self.assertTrue((run_root / "selected_models.json").exists())
            self.assertTrue((run_root / "model_call.joblib").exists())
            self.assertTrue((run_root / "model_put.joblib").exists())
            report = verify_training_run_v2(run_root)
            self.assertEqual(report["summary"]["issues_count"], 0)
        finally:
            shutil.rmtree(dataset_root, ignore_errors=True)
            shutil.rmtree(output_root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

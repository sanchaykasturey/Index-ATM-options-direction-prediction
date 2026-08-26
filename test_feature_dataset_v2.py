from __future__ import annotations

import json
import math
import shutil
import unittest
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from feature_dataset import (
    FEATURE_MANIFEST_FILENAME,
    FEATURES_FILENAME,
    LABEL_THRESHOLDS_FILENAME,
    assign_splits,
    compute_calendar_expiry_features,
    compute_cross_relation_features,
    compute_labels,
    compute_local_state_features,
)
from feature_dataset_v2 import (
    REGIME_THRESHOLDS_FILENAME,
    SPLIT_EXPORTS_DIRNAME,
    _mean_autocorr_raw,
    _prune_correlated_default_features,
    _rolling_generalized_hurst_full_window,
    _rolling_high_change_run_length,
    _rolling_high_change_share_full_window,
    _rolling_mean_autocorr_full_window,
    build_feature_dataset_v2,
    build_feature_manifest_v2,
    apply_train_only_clipping_v2,
    compute_labels_v2,
    compute_market_texture_features_v2,
    compute_regime_features,
    compute_zscore_features_v2,
    verify_feature_dataset_v2,
)
from nifty_atm_pipeline import EXPECTED_MINUTES_PER_DAY
from test_feature_dataset import (
    _make_instrument_columns,
    _make_synthetic_minutes,
    make_synthetic_frame,
)


def _make_v2_feature_frame(
    days: int = 2,
    rows_per_day: int = 150,
    trade_dates: list[date] | None = None,
) -> pd.DataFrame:
    effective_days = days if trade_dates is None else len(trade_dates)
    df = make_synthetic_frame(days=effective_days, rows_per_day=rows_per_day)
    if trade_dates is not None:
        rebuilt_frames: list[pd.DataFrame] = []
        for day_index, trade_date in enumerate(trade_dates):
            start = day_index * rows_per_day
            end = start + rows_per_day
            day_frame = df.iloc[start:end].copy()
            day_frame["DateTime"] = _make_synthetic_minutes(trade_date, n=rows_per_day)
            day_frame["trade_date"] = trade_date.isoformat()
            day_frame["minute_index"] = np.arange(rows_per_day, dtype=np.int64)
            rebuilt_frames.append(day_frame)
        df = pd.concat(rebuilt_frames, ignore_index=True)
    df = compute_local_state_features(df)
    df = compute_cross_relation_features(df)
    df = compute_market_texture_features_v2(df)
    df = compute_calendar_expiry_features(df)
    df = assign_splits(df)
    df, _ = compute_labels(df)
    df, _ = compute_regime_features(df)
    df = compute_zscore_features_v2(df)
    return df


def _write_indicator_day(
    root: Path,
    trade_date: date,
    *,
    idx_base: float,
    call_base: float,
    put_base: float,
    dte: int,
    weekday: int,
) -> None:
    day_dir = root / trade_date.isoformat()
    day_dir.mkdir(parents=True, exist_ok=True)

    minutes = _make_synthetic_minutes(trade_date, n=EXPECTED_MINUTES_PER_DAY)

    def build_instrument_frame(prefix: str, base_price: float) -> pd.DataFrame:
        prefixed = _make_instrument_columns(prefix, EXPECTED_MINUTES_PER_DAY, base_price)
        renamed = {
            column: column.removeprefix(f"{prefix}_")
            for column in prefixed
        }
        frame = pd.DataFrame({"DateTime": minutes, **prefixed})
        return frame.rename(columns=renamed)

    nifty = build_instrument_frame("idx", idx_base)
    call = build_instrument_frame("call", call_base)
    put = build_instrument_frame("put", put_base)

    call["Strike"] = 22000
    call["DTE"] = dte
    call["weekday"] = weekday
    put["Strike"] = 22000
    put["DTE"] = dte
    put["weekday"] = weekday

    nifty.to_csv(day_dir / "NIFTY.csv", index=False)
    call.to_csv(day_dir / "ATM_CALL.csv", index=False)
    put.to_csv(day_dir / "ATM_PUT.csv", index=False)


class FeatureDatasetV2Tests(unittest.TestCase):
    def test_contract_aware_fractals_follow_the_selected_contract_history(self) -> None:
        trade_date = date(2024, 3, 26)
        minutes = _make_synthetic_minutes(trade_date, n=60)
        minute_index = np.arange(60, dtype=np.int64)
        first_contract = 100.0 + np.cumsum(0.4 + 0.03 * np.sin(minute_index))
        second_contract = 250.0 + np.cumsum(0.6 + 0.05 * np.cos(minute_index))
        strikes = np.where(minute_index < 30, 22000, 22050)
        selected_close = np.where(minute_index < 30, first_contract, second_contract)

        def selected_previous() -> np.ndarray:
            result = np.full(60, np.nan, dtype=np.float64)
            for index in range(1, 60):
                result[index] = (
                    first_contract[index - 1]
                    if strikes[index] == 22000
                    else second_contract[index - 1]
                )
            return result

        frame = make_synthetic_frame(days=1, rows_per_day=60)
        frame["DateTime"] = minutes
        frame["trade_date"] = trade_date.isoformat()
        frame["minute_index"] = minute_index
        frame["idx_Close"] = 22000.0 + minute_index
        frame["call_Close"] = selected_close
        frame["put_Close"] = selected_close * 0.7
        frame["call_Strike"] = strikes
        frame["put_Strike"] = strikes
        frame["call_same_contract_prev_close"] = selected_previous()
        frame["put_same_contract_prev_close"] = selected_previous() * 0.7
        history_frames: list[pd.DataFrame] = []
        for side, multiplier in (("call", 1.0), ("put", 0.7)):
            for strike, close in ((22000, first_contract), (22050, second_contract)):
                history_frames.append(
                    pd.DataFrame(
                        {
                            "trade_date": trade_date.isoformat(),
                            "DateTime": minutes,
                            "side": side,
                            "Strike": strike,
                            "Close": close * multiplier,
                        }
                    )
                )
        history = pd.concat(history_frames, ignore_index=True)

        frame = compute_local_state_features(frame)
        frame = compute_cross_relation_features(frame)
        result = compute_market_texture_features_v2(frame, contract_history=history)
        expected, _ = _rolling_generalized_hurst_full_window(np.log(second_contract), q=2)
        stitched, _ = _rolling_generalized_hurst_full_window(np.log(selected_close), q=2)
        self.assertAlmostEqual(result.loc[59, "call_hurst_q2_1m_30"], expected[59])
        self.assertGreater(abs(result.loc[59, "call_hurst_q2_1m_30"] - stitched[59]), 1e-6)

    def test_v2_new_feature_formulas_exist(self) -> None:
        df = make_synthetic_frame(days=1, rows_per_day=80)
        df = compute_local_state_features(df)
        df = compute_cross_relation_features(df)
        df = compute_market_texture_features_v2(df)

        row = 40
        rv3 = df["idx_sqret_1"].iloc[row - 2 : row + 1].sum()
        rv8 = df["idx_sqret_1"].iloc[row - 7 : row + 1].sum()
        rv24 = df["idx_sqret_1"].iloc[row - 23 : row + 1].sum()
        self.assertAlmostEqual(df.loc[row, "idx_log_rv_24"], math.log1p(rv24), places=10)
        self.assertAlmostEqual(df.loc[row, "idx_rv_8_to_24"], rv8 / max(rv24, 1e-12), places=10)
        self.assertAlmostEqual(df.loc[row, "idx_rv_3_to_24"], rv3 / max(rv24, 1e-12), places=10)
        self.assertAlmostEqual(
            df.loc[row, "call_minus_idx_rv_scale_slope"],
            df.loc[row, "call_rv_scale_slope_3_8_24"] - df.loc[row, "idx_rv_scale_slope_3_8_24"],
            places=10,
        )
        idx_window = df.iloc[row - 19 : row + 1]["idx_logret_1"].to_numpy(dtype=np.float64)
        call_window = df.iloc[row - 19 : row + 1]["call_logret_1"].to_numpy(dtype=np.float64)
        put_window = df.iloc[row - 19 : row + 1]["put_logret_1"].to_numpy(dtype=np.float64)
        idx_centered = idx_window - idx_window.mean()
        denom = float(np.sum(idx_centered ** 2))
        expected_call_beta = 0.0 if denom <= 1.0e-12 else float(np.sum(idx_centered * (call_window - call_window.mean())) / denom)
        expected_put_beta = 0.0 if denom <= 1.0e-12 else float(np.sum(idx_centered * (put_window - put_window.mean())) / denom)
        self.assertAlmostEqual(df.loc[row, "call_idx_beta_20"], expected_call_beta, places=10)
        self.assertAlmostEqual(df.loc[row, "put_idx_beta_20"], expected_put_beta, places=10)
        self.assertAlmostEqual(
            df.loc[row, "call_resid_vs_idx_1"],
            df.loc[row, "call_logret_1"] - df.loc[row, "call_idx_beta_20"] * df.loc[row, "idx_logret_1"],
            places=10,
        )
        self.assertAlmostEqual(
            df.loc[row, "put_resid_vs_idx_1"],
            df.loc[row, "put_logret_1"] - df.loc[row, "put_idx_beta_20"] * df.loc[row, "idx_logret_1"],
            places=10,
        )
        self.assertAlmostEqual(
            df.loc[row, "option_common_shock_1"],
            0.5 * (df.loc[row, "call_logret_1"] + df.loc[row, "put_logret_1"]),
            places=10,
        )
        self.assertAlmostEqual(
            df.loc[row, "option_directional_spread_1"],
            df.loc[row, "call_logret_1"] - df.loc[row, "put_logret_1"],
            places=10,
        )
        self.assertIn("idx_hurst_q2_1m_30", df.columns)
        self.assertIn("idx_minus_call_bb9_pos_abs_delta_acf_mean_1_20", df.columns)

    def test_v2_features_are_causal_with_future_perturbation(self) -> None:
        df1 = make_synthetic_frame(days=2, rows_per_day=160)
        df1 = compute_local_state_features(df1)
        df1 = compute_cross_relation_features(df1)
        df1 = compute_market_texture_features_v2(df1)

        df2 = make_synthetic_frame(days=2, rows_per_day=160)
        df2.loc[250, "idx_Close"] += 500.0
        df2.loc[250, "call_Close"] += 50.0
        df2 = compute_local_state_features(df2)
        df2 = compute_cross_relation_features(df2)
        df2 = compute_market_texture_features_v2(df2)

        compare_until = 250
        check_columns = [
            "idx_rv_scale_slope_3_8_24",
            "call_absret_acf_mean_1_8",
            "put_log_rv3_roughness_20",
            "idx_hurst_q2_1m_30",
            "call_mfdfa_width_1m_30",
            "idx_minus_call_bb9_pos_abs_delta_acf_mean_1_20",
            "call_idx_beta_20",
            "put_idx_beta_20",
            "call_resid_vs_idx_1",
            "put_resid_vs_idx_1",
            "option_common_shock_1",
            "option_directional_spread_1",
        ]
        for column in check_columns:
            pd.testing.assert_series_equal(
                df1.loc[: compare_until - 1, column].reset_index(drop=True),
                df2.loc[: compare_until - 1, column].reset_index(drop=True),
                check_names=False,
            )

    def test_v2_warmup_rows_use_zero_fallbacks(self) -> None:
        df = make_synthetic_frame(days=1, rows_per_day=80)
        df = compute_local_state_features(df)
        df = compute_cross_relation_features(df)
        df = compute_market_texture_features_v2(df)

        zero_ranges = {
            "idx_log_rv_24": 22,
            "idx_rv_3_to_24": 22,
            "idx_rv_8_to_24": 22,
            "idx_rv_scale_slope_3_8_24": 22,
            "idx_absret_acf_mean_1_8": 28,
            "idx_log_rv3_roughness_8": 8,
            "idx_log_rv3_roughness_20": 20,
            "idx_absret_mean3_roughness_24": 24,
            "idx_hurst_q2_1m_30": 28,
            "idx_dfa_alpha_1m_30": 28,
            "call_minus_idx_rv_scale_slope": 22,
            "call_minus_idx_hurst_q2_1m_30": 28,
            "call_idx_beta_20": 18,
            "put_idx_beta_20": 18,
            "call_resid_vs_idx_1": 18,
            "put_resid_vs_idx_1": 18,
            "idx_minus_call_bb9_pos_abs_delta_acf_mean_1_20": 28,
            "idx_minus_call_bb9_pos_high_change_share_20": 48,
            "idx_minus_call_bb9_pos_high_change_run_length_20": 29,
        }
        for column, last_zero_index in zero_ranges.items():
            self.assertTrue(
                np.allclose(df.loc[:last_zero_index, column], 0.0),
                f"{column} should be zero through row {last_zero_index}",
            )
        self.assertEqual(df.loc[0, "option_common_shock_1"], 0.0)
        self.assertEqual(df.loc[0, "option_directional_spread_1"], 0.0)

    def test_v2_economic_coupling_warmup_resets_per_day(self) -> None:
        df = _make_v2_feature_frame(days=2, rows_per_day=80)
        warmup_rows = df.loc[df["minute_index"] <= 18]
        for column in (
            "call_idx_beta_20",
            "put_idx_beta_20",
            "call_resid_vs_idx_1",
            "put_resid_vs_idx_1",
        ):
            self.assertTrue((pd.to_numeric(warmup_rows[column], errors="coerce") == 0.0).all(), column)

    def test_high_change_features_use_prior_history_thresholds(self) -> None:
        values = np.asarray([1.0, 2.0, 3.0, 4.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0], dtype=np.float64)
        share = _rolling_high_change_share_full_window(
            values,
            history_window=4,
            share_window=3,
        )
        run_length = _rolling_high_change_run_length(
            values,
            history_window=4,
            cap=3,
        )

        np.testing.assert_allclose(
            share,
            np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0 / 3.0, 1.0 / 3.0, 0.0, 0.0]),
        )
        np.testing.assert_allclose(
            run_length,
            np.asarray([0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0]),
        )

    def test_vectorized_autocorr_matches_scalar_for_low_variance_window(self) -> None:
        values = np.asarray(
            [1.0e-8, 4.0e-8, 1.5e-8, 5.0e-8, 2.0e-8, 6.0e-8],
            dtype=np.float64,
        )
        expected = _mean_autocorr_raw(values, max_lag=2)
        actual = _rolling_mean_autocorr_full_window(values, max_lag=2, window=6)[5]
        self.assertNotEqual(expected, 0.0)
        self.assertAlmostEqual(actual, expected, places=12)

    def test_v2_regime_rows_are_neutral_until_full_history(self) -> None:
        trade_dates = [date(2024, 3, 26), date(2025, 8, 14), date(2025, 12, 3)]
        df = _make_v2_feature_frame(rows_per_day=120, trade_dates=trade_dates)
        warmup = df.loc[df["minute_index"] <= 28]
        for column in (
            "regime_roughness_bucket",
            "regime_cluster_bucket",
            "regime_multiscale_bucket",
            "regime_code",
        ):
            self.assertTrue((warmup[column] == 0).all(), f"{column} should be neutral in warmup rows")

    def test_dynamic_labels_ignore_validation_and_test_thresholds(self) -> None:
        trade_dates = [date(2024, 3, 26), date(2025, 8, 14), date(2025, 12, 3)]
        df1 = _make_v2_feature_frame(rows_per_day=120, trade_dates=trade_dates)
        df2 = df1.copy()
        df2.loc[df2["split"] != "train", "call_Close"] *= 10.0
        _, thresholds1 = compute_labels_v2(df1.copy(), label_mode="combined_dynamic")
        _, thresholds2 = compute_labels_v2(df2.copy(), label_mode="combined_dynamic")
        self.assertEqual(thresholds1["group_thresholds"], thresholds2["group_thresholds"])

    def test_train_only_clipping_records_metadata(self) -> None:
        df = pd.DataFrame(
            {
                "split": ["train", "train", "validation", "test"],
                "z_demo": [0.0, 100.0, 200.0, -200.0],
            }
        )
        clipped, metadata = apply_train_only_clipping_v2(df.copy())
        self.assertIn("z_demo", metadata["columns"])
        self.assertLessEqual(float(clipped.loc[2, "z_demo"]), metadata["columns"]["z_demo"]["upper"])

    def test_v2_regime_thresholds_are_train_only(self) -> None:
        trade_dates = [date(2024, 3, 26), date(2025, 8, 14), date(2025, 12, 3)]
        df1 = _make_v2_feature_frame(rows_per_day=120, trade_dates=trade_dates)
        df1.loc[df1["split"] == "validation", "idx_rv_scale_slope_3_8_24"] += 100.0
        df1.loc[df1["split"] == "test", "idx_rv_scale_slope_3_8_24"] -= 100.0
        _, thresholds1 = compute_regime_features(df1.copy())

        df2 = _make_v2_feature_frame(rows_per_day=120, trade_dates=trade_dates)
        _, thresholds2 = compute_regime_features(df2.copy())

        self.assertEqual(thresholds1["bucket_method"], thresholds2["bucket_method"])
        for signal_name in ("roughness", "cluster", "multiscale"):
            for instrument in ("idx", "call", "put"):
                key = f"{instrument}_{signal_name}"
                self.assertAlmostEqual(
                    thresholds1["signals"][key]["q33"],
                    thresholds2["signals"][key]["q33"],
                    places=10,
                )
                self.assertAlmostEqual(
                    thresholds1["signals"][key]["q66"],
                    thresholds2["signals"][key]["q66"],
                    places=10,
                )

    def test_v2_regime_thresholds_ignore_train_warmup_rows(self) -> None:
        trade_dates = [date(2024, 3, 26), date(2025, 8, 14), date(2025, 12, 3)]
        base = make_synthetic_frame(days=len(trade_dates), rows_per_day=120)
        rebuilt_frames: list[pd.DataFrame] = []
        for day_index, trade_date in enumerate(trade_dates):
            start = day_index * 120
            end = start + 120
            day_frame = base.iloc[start:end].copy()
            day_frame["DateTime"] = _make_synthetic_minutes(trade_date, n=120)
            day_frame["trade_date"] = trade_date.isoformat()
            day_frame["minute_index"] = np.arange(120, dtype=np.int64)
            rebuilt_frames.append(day_frame)
        df = pd.concat(rebuilt_frames, ignore_index=True)
        df = compute_local_state_features(df)
        df = compute_cross_relation_features(df)
        df = compute_market_texture_features_v2(df)
        df = compute_calendar_expiry_features(df)
        df = assign_splits(df)
        df, _ = compute_labels(df)

        df_with_corruption = df.copy()
        warmup_mask = (df_with_corruption["split"] == "train") & (df_with_corruption["minute_index"] < 29)
        for column in (
            "idx_log_rv3_roughness_20",
            "call_log_rv3_roughness_20",
            "put_log_rv3_roughness_20",
            "idx_absret_acf_mean_1_8",
            "call_absret_acf_mean_1_8",
            "put_absret_acf_mean_1_8",
            "idx_rv_scale_slope_3_8_24",
            "call_rv_scale_slope_3_8_24",
            "put_rv_scale_slope_3_8_24",
        ):
            df_with_corruption.loc[warmup_mask, column] = 999999.0

        _, corrupted_thresholds = compute_regime_features(df_with_corruption.copy())
        _, baseline_thresholds = compute_regime_features(df.copy())
        for signal_name in ("roughness", "cluster", "multiscale"):
            for instrument in ("idx", "call", "put"):
                key = f"{instrument}_{signal_name}"
                self.assertAlmostEqual(
                    corrupted_thresholds["signals"][key]["q33"],
                    baseline_thresholds["signals"][key]["q33"],
                    places=10,
                )
                self.assertAlmostEqual(
                    corrupted_thresholds["signals"][key]["q66"],
                    baseline_thresholds["signals"][key]["q66"],
                    places=10,
                )

    def test_v2_manifest_keeps_regime_features_out_of_default_columns(self) -> None:
        df = _make_v2_feature_frame(days=1, rows_per_day=120)
        manifest = build_feature_manifest_v2(df)
        default_columns = set(manifest["default_model_feature_columns"])
        market_texture_columns = set(manifest["feature_groups"]["market_texture_features"])
        zscore_columns = set(manifest["feature_groups"]["zscore_features"])
        self.assertIn("regime_features", manifest["feature_groups"])
        for column in manifest["feature_groups"]["regime_features"]:
            self.assertNotIn(column, default_columns)
        for column in (
            "call_idx_beta_20",
            "put_idx_beta_20",
            "call_resid_vs_idx_1",
            "put_resid_vs_idx_1",
            "option_common_shock_1",
            "option_directional_spread_1",
        ):
            self.assertIn(column, market_texture_columns)
            self.assertIn(f"z_{column}", zscore_columns)
            self.assertNotIn(f"z_{column}", default_columns)
        self.assertNotIn("z_idx_hurst_q2_1m_30", default_columns)
        self.assertNotIn("z_idx_log_rv3_roughness_20", default_columns)
        self.assertNotIn("z_idx_absret_acf_mean_1_8", default_columns)
        self.assertNotIn("z_idx_minus_call_bb9_pos_high_change_share_20", default_columns)
        self.assertIn("correlation_pruning", manifest)
        self.assertIn("z_idx_rv_scale_slope_3_8_24", set(manifest["unpruned_default_model_feature_columns"]))
        self.assertIn("weekday_3", default_columns)

    def test_correlation_pruning_prefers_v1_subset_feature(self) -> None:
        df = pd.DataFrame(
            {
                "split": ["train", "train", "train", "train"],
                "z_idx_logret_1": [0.1, 0.2, 0.3, 0.4],
                "z_call_minus_idx_rv_scale_slope": [0.1, 0.2, 0.3, 0.4],
            }
        )
        kept, metadata = _prune_correlated_default_features(
            df,
            ["z_idx_logret_1", "z_call_minus_idx_rv_scale_slope"],
        )
        self.assertEqual(kept, ["z_idx_logret_1"])
        self.assertEqual(metadata["selection_policy"], "prefer_v1_then_lower_complexity")
        self.assertEqual(metadata["dropped_features"][0]["kept_feature"], "z_idx_logret_1")


class FeatureDatasetV2IntegrationTests(unittest.TestCase):
    def test_build_and_verify_v2_on_synthetic_split_dataset(self) -> None:
        input_root = Path(".test_tmp_v2_input").resolve()
        output_root = Path(".test_tmp_v2_output").resolve()
        shutil.rmtree(input_root, ignore_errors=True)
        shutil.rmtree(output_root, ignore_errors=True)
        try:
            split_days = [
                (date(2024, 3, 26), 22000.0, 150.0, 80.0, 2, 2),
                (date(2025, 8, 14), 22100.0, 160.0, 85.0, 1, 4),
                (date(2025, 12, 3), 22200.0, 170.0, 90.0, 0, 3),
            ]
            for trade_date, idx_base, call_base, put_base, dte, weekday in split_days:
                _write_indicator_day(
                    input_root,
                    trade_date,
                    idx_base=idx_base,
                    call_base=call_base,
                    put_base=put_base,
                    dte=dte,
                    weekday=weekday,
                )

            result = build_feature_dataset_v2(
                input_root=input_root,
                output_root=output_root,
                expected_day_count=3,
            )
            self.assertEqual(result["summary"]["days"], 3)
            self.assertEqual(result["summary"]["total_rows"], 3 * EXPECTED_MINUTES_PER_DAY)
            self.assertEqual(result["verification_report"]["summary"]["issues_count"], 0)

            report = verify_feature_dataset_v2(output_root=output_root, expected_day_count=3)
            self.assertEqual(report["summary"]["issues_count"], 0)

            manifest = json.loads((output_root / FEATURE_MANIFEST_FILENAME).read_text(encoding="utf-8"))
            self.assertIn("regime_features", manifest["feature_groups"])

            thresholds = json.loads((output_root / LABEL_THRESHOLDS_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(thresholds["train_rows"], EXPECTED_MINUTES_PER_DAY)

            regime_thresholds = json.loads((output_root / REGIME_THRESHOLDS_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(regime_thresholds["bucket_method"], "train_quantiles_33_66")

            for split_name, expected_rows in (
                ("train", EXPECTED_MINUTES_PER_DAY),
                ("validation", EXPECTED_MINUTES_PER_DAY),
                ("test", EXPECTED_MINUTES_PER_DAY),
            ):
                split_dir = output_root / SPLIT_EXPORTS_DIRNAME / split_name
                split_frame = pd.read_csv(split_dir / FEATURES_FILENAME, dtype={"DateTime": "string"})
                self.assertEqual(len(split_frame.index), expected_rows)
                self.assertEqual(split_frame["split"].nunique(), 1)
                self.assertEqual(split_frame["split"].iloc[0], split_name)
                self.assertTrue((split_dir / FEATURE_MANIFEST_FILENAME).exists())
                self.assertTrue((split_dir / LABEL_THRESHOLDS_FILENAME).exists())
                self.assertTrue((split_dir / REGIME_THRESHOLDS_FILENAME).exists())

            first_day = output_root / "2024-03-26" / FEATURES_FILENAME
            corrupted = pd.read_csv(first_day, dtype={"DateTime": "string"})
            corrupted.loc[5, "idx_rv_3_to_24"] = 1.0
            corrupted.to_csv(first_day, index=False)
            corrupted_report = verify_feature_dataset_v2(output_root=output_root, expected_day_count=3)
            self.assertTrue(
                any("idx_rv_3_to_24 warmup rows 0..22 are not all zero" in issue for issue in corrupted_report["issues"])
            )

            for day_dir in output_root.iterdir():
                if not day_dir.is_dir() or not day_dir.name[:4].isdigit():
                    continue
                feature_path = day_dir / FEATURES_FILENAME
                day_frame = pd.read_csv(feature_path, dtype={"DateTime": "string"})
                day_frame.loc[
                    day_frame["minute_index"] >= 49,
                    "idx_minus_call_bb9_pos_high_change_share_20",
                ] = 0.25
                day_frame.to_csv(feature_path, index=False)
            degenerate_report = verify_feature_dataset_v2(output_root=output_root, expected_day_count=3)
            self.assertTrue(
                any(
                    "idx_minus_call_bb9_pos_high_change_share_20: post-warmup values are stuck at 0.25, indicating same-window thresholding"
                    in issue
                    for issue in degenerate_report["issues"]
                )
            )
        finally:
            shutil.rmtree(input_root, ignore_errors=True)
            shutil.rmtree(output_root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

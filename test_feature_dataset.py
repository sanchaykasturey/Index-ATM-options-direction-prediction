from __future__ import annotations

import json
import math
import shutil
import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from feature_dataset import (
    EPS,
    CANONICAL_FEATURE_DATASET_ROOT,
    FEATURES_FILENAME,
    _apply_trinary_labels,
    _get_all_engineered_numeric_cols,
    _get_default_model_feature_columns,
    _grouped_opposite_sign_share,
    attach_contract_aware_option_data,
    assign_splits,
    build_feature_dataset,
    build_feature_manifest,
    compute_calendar_expiry_features,
    compute_cross_relation_features,
    compute_causal_zscore,
    compute_labels,
    compute_local_state_features,
    compute_market_texture_features,
    compute_zscore_features,
    load_merged_chronological_frame,
    verify_feature_dataset,
)

from nifty_atm_pipeline import CANONICAL_INDICATOR_DATASET_ROOT


def _make_synthetic_minutes(trade_date: date, n: int = 150, start_min: int = 0) -> list[str]:
    base = datetime.combine(trade_date, datetime.min.time()) + timedelta(hours=9, minutes=30)
    return [(base + timedelta(minutes=start_min + i)).strftime("%Y-%m-%d %H:%M") for i in range(n)]


def _make_instrument_columns(prefix: str, n: int, base_price: float) -> dict[str, list]:
    # Simple linear price, with indicators derived from it for testability
    close = [base_price + i * 0.5 for i in range(n)]
    tp = [c + 0.1 for c in close]  # typical price slightly above close
    ema9 = [c + 0.05 for c in close]
    ema20 = [c - 0.05 for c in close]
    bb9_mid = [c for c in close]
    bb9_upper = [c + 2.0 for c in close]
    bb9_lower = [c - 2.0 for c in close]
    bb20_mid = [c for c in close]
    bb20_upper = [c + 4.0 for c in close]
    bb20_lower = [c - 4.0 for c in close]
    rsi9 = [50.0 + (i % 20) for i in range(n)]
    cci9 = [0.0 + (i % 40) - 20.0 for i in range(n)]
    return {
        f"{prefix}_Open": [c - 0.2 for c in close],
        f"{prefix}_High": [c + 0.3 for c in close],
        f"{prefix}_Low": [c - 0.3 for c in close],
        f"{prefix}_Close": close,
        f"{prefix}_TP_HLC3": tp,
        f"{prefix}_EMA_9": ema9,
        f"{prefix}_EMA_20": ema20,
        f"{prefix}_BB_9_MID": bb9_mid,
        f"{prefix}_BB_9_UPPER": bb9_upper,
        f"{prefix}_BB_9_LOWER": bb9_lower,
        f"{prefix}_BB_20_MID": bb20_mid,
        f"{prefix}_BB_20_UPPER": bb20_upper,
        f"{prefix}_BB_20_LOWER": bb20_lower,
        f"{prefix}_RSI_9": rsi9,
        f"{prefix}_CCI_9": cci9,
    }


def make_synthetic_frame(
    *,
    days: int = 2,
    rows_per_day: int = 150,
) -> pd.DataFrame:
    all_frames: list[pd.DataFrame] = []
    base = date(2024, 3, 26)
    for d in range(days):
        td = base + timedelta(days=d)
        minutes = _make_synthetic_minutes(td, n=rows_per_day)
        n = len(minutes)
        data: dict[str, list] = {"DateTime": minutes}
        data.update(_make_instrument_columns("idx", n, 22000.0 + d * 10))
        data.update(_make_instrument_columns("call", n, 150.0 + d))
        data.update(_make_instrument_columns("put", n, 80.0 + d))
        data["call_Strike"] = [22000] * n
        data["call_DTE"] = [2] * n
        data["call_weekday"] = [2] * n
        data["put_Strike"] = [22000] * n
        data["put_DTE"] = [2] * n
        data["put_weekday"] = [2] * n
        df = pd.DataFrame(data)
        df["trade_date"] = td.isoformat()
        df["minute_index"] = range(n)
        all_frames.append(df)
    return pd.concat(all_frames, ignore_index=True)


class FeatureDatasetTests(unittest.TestCase):

    def test_contract_aware_returns_and_labels_ignore_atm_strike_switches(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_root = root / "indicators"
            contract_root = root / "contracts"
            trade_date = "2024-03-26"
            times = [
                "2024-03-26 09:30",
                "2024-03-26 09:31",
                "2024-03-26 09:32",
            ]
            day_dir = input_root / trade_date
            day_dir.mkdir(parents=True)
            pd.DataFrame({"DateTime": times, "Close": [22000.0, 22001.0, 22002.0]}).to_csv(
                day_dir / "NIFTY.csv",
                index=False,
            )
            for side, closes in (("CALL", [10.0, 5.0, 6.0]), ("PUT", [20.0, 10.0, 11.0])):
                pd.DataFrame(
                    {
                        "DateTime": times,
                        "Close": closes,
                        "Strike": [100, 200, 200],
                    }
                ).to_csv(day_dir / f"ATM_{side}.csv", index=False)

            manifest_dir = contract_root / trade_date
            manifest_dir.mkdir(parents=True)
            (manifest_dir / "switch_manifest.json").write_text(
                json.dumps({"expiry": "2024-03-28"}),
                encoding="utf-8",
            )
            source_prices = {
                "call": {100: [10.0, 11.0, 12.0], 200: [4.0, 5.0, 6.0]},
                "put": {100: [20.0, 21.0, 22.0], 200: [9.0, 10.0, 11.0]},
            }
            for side, by_strike in source_prices.items():
                for strike, closes in by_strike.items():
                    path = manifest_dir / side / "2024-03-28" / f"{strike}.csv"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    pd.DataFrame({"DateTime": times, "Close": closes}).to_csv(path, index=False)

            frame = load_merged_chronological_frame(input_root)
            frame, history = attach_contract_aware_option_data(
                frame,
                input_root=input_root,
                contract_bar_root=contract_root,
            )
            self.assertEqual(len(history.index), 12)
            self.assertAlmostEqual(frame.loc[0, "call_same_contract_next_close"], 11.0)
            self.assertAlmostEqual(frame.loc[1, "call_same_contract_prev_close"], 4.0)

            frame = compute_market_texture_features(frame)
            self.assertAlmostEqual(frame.loc[1, "call_logret_1"], math.log(5.0 / 4.0))

            frame["split"] = "train"
            frame, _ = compute_labels(frame)
            self.assertAlmostEqual(frame.loc[0, "call_next_ret"], 0.1)
            self.assertAlmostEqual(frame.loc[0, "put_next_ret"], 0.05)
            self.assertNotAlmostEqual(frame.loc[0, "call_next_ret"], 5.0 / 10.0 - 1.0)

    def test_local_state_bb9_pos_formula(self) -> None:
        df = make_synthetic_frame(days=1, rows_per_day=20)
        df = compute_local_state_features(df)
        close = df["idx_Close"].iloc[0]
        lower = df["idx_BB_9_LOWER"].iloc[0]
        upper = df["idx_BB_9_UPPER"].iloc[0]
        bw9 = upper - lower
        expected = (close - lower) / max(abs(bw9), EPS)
        actual = df["idx_bb9_pos"].iloc[0]
        self.assertAlmostEqual(actual, expected, places=10)

    def test_local_state_rsi9_pos_formula(self) -> None:
        df = make_synthetic_frame(days=1, rows_per_day=20)
        df = compute_local_state_features(df)
        rsi = df["idx_RSI_9"].iloc[5]
        expected = (rsi - 50.0) / 50.0
        self.assertAlmostEqual(df["idx_rsi9_pos"].iloc[5], expected, places=10)

    def test_local_state_cci9_scaled_clip(self) -> None:
        df = make_synthetic_frame(days=1, rows_per_day=20)
        df = compute_local_state_features(df)
        cci = df["idx_CCI_9"].iloc[5]
        expected = np.clip(cci / 200.0, -3.0, 3.0)
        self.assertAlmostEqual(df["idx_cci9_scaled_clip"].iloc[5], expected, places=10)

    def test_signed_lor_uses_eps_when_scale_zero(self) -> None:
        from feature_dataset import _signed_lor
        x = pd.Series([1.0, -2.0])
        scale = pd.Series([0.0, 0.0])
        result = _signed_lor(x, scale)
        expected_0 = math.copysign(math.log1p(1.0 / EPS), 1.0)
        self.assertAlmostEqual(result.iloc[0], expected_0, places=10)

    def test_cross_relation_exact_differences(self) -> None:
        df = make_synthetic_frame(days=1, rows_per_day=20)
        df = compute_local_state_features(df)
        df = compute_cross_relation_features(df)
        for a, b, p in [
            ("idx", "call", "idx_minus_call"),
            ("idx", "put", "idx_minus_put"),
            ("put", "call", "put_minus_call"),
        ]:
            for name in ["bb9_pos", "rsi9_pos", "cci9_scaled_clip", "ema9_ema20_lor_price", "ema9_ema20_bw20"]:
                col = f"{p}_{name}"
                expected = df[f"{a}_{name}"] - df[f"{b}_{name}"]
                pd.testing.assert_series_equal(df[col], expected, check_names=False)

    def test_texture_first_row_zero_returns(self) -> None:
        df = make_synthetic_frame(days=2, rows_per_day=50)
        df = compute_market_texture_features(df)
        for s in ("idx", "call", "put"):
            for trade_date, group in df.groupby("trade_date"):
                self.assertEqual(group[f"{s}_logret_1"].iloc[0], 0.0)
                self.assertEqual(group[f"{s}_absret_1"].iloc[0], 0.0)
                self.assertEqual(group[f"{s}_sqret_1"].iloc[0], 0.0)

    def test_texture_rolling_corr_undefined_is_zero(self) -> None:
        # Constant logret => zero variance => corr undefined => should be 0
        df = make_synthetic_frame(days=1, rows_per_day=20)
        # Force constant close so logret is 0 for all rows after first
        df["idx_Close"] = 100.0
        df["call_Close"] = 50.0
        df = compute_market_texture_features(df)
        # After first row, logret is 0, so corr windows have zero variance
        # min_periods=8 means first 7 rows are also 0
        self.assertTrue((df["idx_call_corr_20"] == 0.0).all())
        self.assertTrue((df["idx_put_corr_20"] == 0.0).all())
        self.assertTrue((df["call_put_corr_20"] == 0.0).all())

    def test_texture_rolling_corr_requires_eight_rows(self) -> None:
        df = make_synthetic_frame(days=1, rows_per_day=20)
        df = compute_market_texture_features(df)
        # First 7 rows should be 0 because min_periods=8
        for col in ("idx_call_corr_20", "idx_put_corr_20", "call_put_corr_20"):
            self.assertTrue((df[col].iloc[:7] == 0.0).all())

    def test_sign_agreement_shares_between_zero_and_one(self) -> None:
        df = make_synthetic_frame(days=1, rows_per_day=50)
        df = compute_market_texture_features(df)
        for col in ("idx_call_same_sign_share_20", "idx_put_opposite_sign_share_20", "call_put_opposite_sign_share_20"):
            self.assertTrue((df[col] >= 0.0).all())
            self.assertTrue((df[col] <= 1.0).all())

    def test_opposite_sign_share_uses_literal_opposite_sign(self) -> None:
        df = pd.DataFrame(
            {
                "trade_date": ["2024-03-26"] * 4,
                "a": [0.0, 1.0, 0.0, -1.0],
                "b": [0.0, -1.0, 1.0, -1.0],
            }
        )
        result = _grouped_opposite_sign_share(df, "a", "b", window=4)
        expected = pd.Series([1.0, 1.0, 2.0 / 3.0, 0.5])
        pd.testing.assert_series_equal(result.reset_index(drop=True), expected, check_names=False)

    def test_relational_instability_resets_at_day_boundary(self) -> None:
        df = make_synthetic_frame(days=2, rows_per_day=50)
        df = compute_local_state_features(df)
        df = compute_cross_relation_features(df)
        df = compute_market_texture_features(df)
        for rel in [
            "idx_minus_call_bb9_pos",
            "idx_minus_put_bb9_pos",
            "put_minus_call_bb9_pos",
            "idx_minus_call_rsi9_pos",
            "idx_minus_put_rsi9_pos",
            "put_minus_call_rsi9_pos",
        ]:
            col = f"{rel}_abs_delta"
            for _trade_date, group in df.groupby("trade_date"):
                self.assertEqual(group[col].iloc[0], 0.0)

    def test_calendar_weekday_one_hot_sums_to_one(self) -> None:
        df = make_synthetic_frame(days=1, rows_per_day=20)
        # vary weekday for coverage
        df["call_weekday"] = 3
        df["put_weekday"] = 3
        df = compute_calendar_expiry_features(df)
        one_hot = df[[f"weekday_{wd}" for wd in range(1, 6)]].sum(axis=1)
        self.assertTrue((one_hot == 1).all())

    def test_z_score_is_causal(self) -> None:
        # Two days, 150 rows each. Perturb row 250 (day 2, row 100).
        # Day 1 z-scores (rows 0-149) should be unaffected because
        # causal window is at most 100 rows.
        df1 = make_synthetic_frame(days=2, rows_per_day=150)
        df1 = compute_local_state_features(df1)
        df1 = compute_cross_relation_features(df1)
        df1 = compute_market_texture_features(df1)
        df1 = compute_calendar_expiry_features(df1)
        df1 = compute_zscore_features(df1)

        df2 = make_synthetic_frame(days=2, rows_per_day=150)
        # Perturb a value deep in day 2
        df2.loc[250, "idx_Close"] += 1000.0
        df2 = compute_local_state_features(df2)
        df2 = compute_cross_relation_features(df2)
        df2 = compute_market_texture_features(df2)
        df2 = compute_calendar_expiry_features(df2)
        df2 = compute_zscore_features(df2)

        z_cols = [c for c in df1.columns if c.startswith("z_")]
        day1_mask = df1["trade_date"] == "2024-03-26"
        for col in z_cols:
            pd.testing.assert_series_equal(
                df1.loc[day1_mask, col].reset_index(drop=True),
                df2.loc[day1_mask, col].reset_index(drop=True),
                check_names=False,
            )

    def test_labels_are_causal(self) -> None:
        df1 = make_synthetic_frame(days=2, rows_per_day=50)
        df1 = assign_splits(df1)
        df1, _ = compute_labels(df1)

        df2 = make_synthetic_frame(days=2, rows_per_day=50)
        df2.loc[75, "call_Close"] += 1000.0
        df2 = assign_splits(df2)
        df2, _ = compute_labels(df2)

        day1_mask = df1["trade_date"] == "2024-03-26"
        for col in ("call_next_ret", "put_next_ret", "call_label", "put_label"):
            pd.testing.assert_series_equal(
                df1.loc[day1_mask, col].reset_index(drop=True),
                df2.loc[day1_mask, col].reset_index(drop=True),
                check_names=False,
            )

    def test_tau_computed_from_train_only(self) -> None:
        df = make_synthetic_frame(days=3, rows_per_day=20)
        df["trade_date"] = ["2024-03-26"] * 20 + ["2024-03-27"] * 20 + ["2024-03-28"] * 20
        df["split"] = ["train"] * 20 + ["validation"] * 20 + ["test"] * 20
        df, thresholds = compute_labels(df)
        train_abs_call = df.loc[df["split"] == "train", "call_next_ret"].abs().dropna()
        expected_tau = float(np.percentile(train_abs_call, 33.0))
        self.assertAlmostEqual(thresholds["tau_call"], expected_tau, places=10)
        self.assertEqual(thresholds["percentile"], 33.0)
        self.assertEqual(thresholds["train_rows"], 20)

    def test_trinary_labels_correct(self) -> None:
        next_ret = pd.Series([0.05, 0.01, -0.01, -0.05, np.nan])
        labels = _apply_trinary_labels(next_ret, tau=0.02)
        self.assertEqual(labels.iloc[0], 1.0)
        self.assertEqual(labels.iloc[1], 0.0)
        self.assertEqual(labels.iloc[2], 0.0)
        self.assertEqual(labels.iloc[3], -1.0)
        self.assertTrue(math.isnan(labels.iloc[4]))

    def test_manifest_no_duplicate_default_columns(self) -> None:
        df = make_synthetic_frame(days=1, rows_per_day=20)
        df = compute_local_state_features(df)
        df = compute_cross_relation_features(df)
        df = compute_market_texture_features(df)
        df = compute_calendar_expiry_features(df)
        df = compute_zscore_features(df)
        manifest = build_feature_manifest(df)
        default = manifest["default_model_feature_columns"]
        self.assertEqual(len(default), len(set(default)))

    def test_manifest_default_columns_in_some_group(self) -> None:
        df = make_synthetic_frame(days=1, rows_per_day=20)
        df = compute_local_state_features(df)
        df = compute_cross_relation_features(df)
        df = compute_market_texture_features(df)
        df = compute_calendar_expiry_features(df)
        df = compute_zscore_features(df)
        manifest = build_feature_manifest(df)
        all_grouped = set()
        for group_name, cols in manifest["feature_groups"].items():
            if group_name == "audit_columns":
                continue
            for c in cols:
                all_grouped.add(c)
        for c in manifest["default_model_feature_columns"]:
            self.assertIn(c, all_grouped, f"{c} not in any feature group")

    def test_default_model_columns_exclude_weekday_numeric_zscore(self) -> None:
        default = _get_default_model_feature_columns()
        self.assertNotIn("z_weekday_numeric", default)
        for col in ("weekday_1", "weekday_2", "weekday_3", "weekday_4", "weekday_5"):
            self.assertIn(col, default)

    def test_roughness_zero_when_fewer_than_five_rows(self) -> None:
        df = make_synthetic_frame(days=1, rows_per_day=20)
        df = compute_market_texture_features(df)
        for s in ("idx", "call", "put"):
            col = f"{s}_absret_roughness_20"
            # First 4 rows (indices 0-3) must be 0
            self.assertTrue((df[col].iloc[:4] == 0.0).all())

    def test_causal_zscore_window_expands(self) -> None:
        series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        z = compute_causal_zscore(series, window=3)
        # Row 0: window [1], mean=1, std=0 -> z=0
        self.assertEqual(z.iloc[0], 0.0)
        # Row 1: window [1,2], mean=1.5, std=0.5 -> z=(2-1.5)/0.5=1
        self.assertAlmostEqual(z.iloc[1], 1.0, places=10)

    def test_highvol_run_length_capped_at_20(self) -> None:
        df = make_synthetic_frame(days=1, rows_per_day=50)
        df = compute_market_texture_features(df)
        for s in ("idx", "call", "put"):
            col = f"{s}_highvol_run_length_20"
            self.assertTrue((df[col] <= 20.0).all())
            self.assertTrue((df[col] >= 0.0).all())


class FeatureDatasetIntegrationTests(unittest.TestCase):
    def test_build_and_verify_on_real_data(self) -> None:
        output_root = Path(".test_tmp_features").resolve()
        shutil.rmtree(output_root, ignore_errors=True)
        try:
            result = build_feature_dataset(
                input_root=CANONICAL_INDICATOR_DATASET_ROOT,
                output_root=output_root,
            )
            self.assertEqual(result["summary"]["days"], 488)
            self.assertEqual(result["summary"]["total_rows"], 488 * 301)

            # Verify thresholds are positive and reasonable
            self.assertGreater(result["thresholds"]["tau_call"], 0.0)
            self.assertLess(result["thresholds"]["tau_call"], 1.0)
            self.assertGreater(result["thresholds"]["tau_put"], 0.0)
            self.assertLess(result["thresholds"]["tau_put"], 1.0)

            report = verify_feature_dataset(output_root=output_root)
            self.assertEqual(report["summary"]["days"], 488)
            self.assertEqual(report["summary"]["total_rows"], 488 * 301)
            self.assertEqual(report["summary"]["issues_count"], 0)
            self.assertEqual(report["issues"], [])

            first_day = output_root / "2024-03-26" / FEATURES_FILENAME
            first_frame = pd.read_csv(first_day, nrows=1)
            self.assertIn("trade_date", first_frame.columns)
            self.assertEqual(first_frame.loc[0, "trade_date"], "2024-03-26")

            second_day = output_root / "2024-03-27" / FEATURES_FILENAME
            second_frame = pd.read_csv(second_day)
            second_frame.loc[0, "idx_minus_call_bb9_pos"] += 1.0
            second_frame.to_csv(second_day, index=False)
            corrupted_report = verify_feature_dataset(output_root=output_root)
            self.assertTrue(
                any(
                    issue == "cross_exactness_fail: idx_minus_call_bb9_pos on 2024-03-27"
                    for issue in corrupted_report["issues"]
                )
            )
        finally:
            shutil.rmtree(output_root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

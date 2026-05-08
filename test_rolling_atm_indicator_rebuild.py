from __future__ import annotations

import json
import shutil
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from indicator_dataset import INDICATOR_COLUMNS, compute_indicator_frame
from rolling_atm_indicator_rebuild import (
    BUFFER_INDEX_FILENAME,
    REMOVED_NON_TRADING_DAYS_FILENAME,
    REMOVED_UNRESOLVED_DAYS_FILENAME,
    TRADE_CALENDAR_FILENAME,
    TradeDayContext,
    build_processed_index_frame,
    build_processed_option_frame,
    canonical_output_minutes,
    day_sidecar_root,
    detect_atm_switches,
    fetch_index_buffer_frame,
    load_expiries_for_raw_root,
    load_holiday_dates,
    load_removed_trade_dates,
    resolve_previous_valid_trade_date,
    resolve_nifty_expiry_file,
    write_sidecar_frame,
)


def make_buffer_frame(
    trade_date: date,
    *,
    start_previous: datetime,
    previous_rows: int,
    current_start: datetime,
    current_rows: int,
    base_price: float,
    strike: int | None = None,
) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    current = start_previous
    for index in range(previous_rows):
        price = base_price + index
        record = {
            "DateTime": current.strftime("%Y-%m-%d %H:%M"),
            "Open": price,
            "High": price + 1.0,
            "Low": price - 1.0,
            "Close": price + 0.5,
        }
        if strike is not None:
            record["Strike"] = strike
        records.append(record)
        current += timedelta(minutes=1)

    current = current_start
    for index in range(current_rows):
        price = base_price + previous_rows + index
        record = {
            "DateTime": current.strftime("%Y-%m-%d %H:%M"),
            "Open": price,
            "High": price + 1.0,
            "Low": price - 1.0,
            "Close": price + 0.5,
        }
        if strike is not None:
            record["Strike"] = strike
        records.append(record)
        current += timedelta(minutes=1)

    return pd.DataFrame.from_records(records)


class RollingAtmIndicatorRebuildTests(unittest.TestCase):
    def test_previous_trade_date_resolution_skips_holidays_weekends_and_removed_days(self) -> None:
        holidays = {date(2024, 3, 25), date(2024, 11, 1)}
        removed = {date(2024, 12, 19)}
        self.assertEqual(resolve_previous_valid_trade_date(date(2024, 3, 26), holidays, set()), date(2024, 3, 22))
        self.assertEqual(resolve_previous_valid_trade_date(date(2024, 11, 4), holidays, set()), date(2024, 10, 31))
        self.assertEqual(resolve_previous_valid_trade_date(date(2024, 12, 20), set(), removed), date(2024, 12, 18))

    def test_detect_atm_switches_records_all_strike_changes(self) -> None:
        frame = pd.DataFrame(
            {
                "DateTime": [
                    "2024-03-26 09:30",
                    "2024-03-26 09:31",
                    "2024-03-26 09:32",
                    "2024-03-26 09:33",
                ],
                "Strike": [22050, 22050, 22000, 22050],
            }
        )
        switches, strikes = detect_atm_switches(frame, side="call", expiry="2024-03-28")
        self.assertEqual(strikes, [22000, 22050])
        self.assertEqual(len(switches), 2)
        self.assertEqual(switches[0].timestamp, "2024-03-26 09:32")
        self.assertEqual(switches[0].previous_strike, 22050)
        self.assertEqual(switches[0].new_strike, 22000)
        self.assertEqual(switches[1].timestamp, "2024-03-26 09:33")
        self.assertEqual(switches[1].previous_strike, 22000)
        self.assertEqual(switches[1].new_strike, 22050)

    def test_buffered_index_indicators_exist_at_open(self) -> None:
        trade_date = date(2024, 3, 26)
        previous_start = datetime(2024, 3, 22, 15, 25)
        current_start = datetime(2024, 3, 26, 9, 15)
        buffered = make_buffer_frame(
            trade_date,
            start_previous=previous_start,
            previous_rows=6,
            current_start=current_start,
            current_rows=316,
            base_price=100.0,
        )
        raw_index = buffered.loc[buffered["DateTime"].isin(canonical_output_minutes(trade_date)), ["DateTime", "Open", "High", "Low", "Close"]].reset_index(drop=True)

        processed = build_processed_index_frame(raw_index, buffered, trade_date)
        self.assertEqual(len(processed.index), 301)
        self.assertFalse(processed.loc[0, INDICATOR_COLUMNS].isna().any())

    def test_buffered_option_indicators_follow_contract_switches_without_open_nas(self) -> None:
        trade_date = date(2024, 3, 26)
        previous_start = datetime(2024, 3, 22, 15, 25)
        current_start = datetime(2024, 3, 26, 9, 15)
        strike_a = 22050
        strike_b = 22000
        contract_a = make_buffer_frame(
            trade_date,
            start_previous=previous_start,
            previous_rows=6,
            current_start=current_start,
            current_rows=316,
            base_price=200.0,
            strike=strike_a,
        )
        contract_b = make_buffer_frame(
            trade_date,
            start_previous=previous_start,
            previous_rows=6,
            current_start=current_start,
            current_rows=316,
            base_price=300.0,
            strike=strike_b,
        )

        canonical_minutes = canonical_output_minutes(trade_date)
        current_a = contract_a.loc[contract_a["DateTime"].isin(canonical_minutes)].reset_index(drop=True)
        current_b = contract_b.loc[contract_b["DateTime"].isin(canonical_minutes)].reset_index(drop=True)

        raw_rows: list[dict[str, object]] = []
        for index, minute in enumerate(canonical_minutes):
            source = current_a if index < 10 else current_b
            source_row = source.loc[source["DateTime"] == minute].iloc[0]
            raw_rows.append(
                {
                    "DateTime": minute,
                    "Open": source_row["Open"],
                    "High": source_row["High"],
                    "Low": source_row["Low"],
                    "Close": source_row["Close"],
                    "Strike": int(source_row["Strike"]),
                    "DTE": 2,
                    "weekday": 2,
                }
            )
        raw_option = pd.DataFrame.from_records(raw_rows)

        processed = build_processed_option_frame(raw_option, [contract_a, contract_b], trade_date)
        self.assertEqual(len(processed.index), 301)
        self.assertEqual(processed.loc[0, "Strike"], strike_a)
        self.assertEqual(processed.loc[20, "Strike"], strike_b)
        self.assertFalse(processed.loc[0, INDICATOR_COLUMNS].isna().any())
        self.assertFalse(processed.loc[20, INDICATOR_COLUMNS].isna().any())

    def test_cci_handles_flat_price_windows_without_zero_division(self) -> None:
        frame = pd.DataFrame(
            {
                "DateTime": [f"2024-03-26 09:{15 + idx:02d}" for idx in range(20)],
                "Open": [100.0] * 20,
                "High": [100.0] * 20,
                "Low": [100.0] * 20,
                "Close": [100.0] * 20,
            }
        )
        enriched = compute_indicator_frame(frame)
        self.assertEqual(float(enriched.loc[19, "CCI_9"]), 0.0)

    def test_cached_index_sidecar_must_match_expected_buffer_minutes(self) -> None:
        trade_date = date(2024, 3, 26)
        context = TradeDayContext(
            trade_date=trade_date,
            previous_trade_date=date(2024, 3, 22),
            expiry="2024-03-28",
            raw_frames={},
            call_strikes=[],
            put_strikes=[],
            call_switches=[],
            put_switches=[],
        )
        stale_frame = pd.DataFrame(
            [
                {
                    "DateTime": "2024-03-26 09:30",
                    "Open": 1.0,
                    "High": 1.0,
                    "Low": 1.0,
                    "Close": 1.0,
                }
            ]
        )
        sidecar_root = Path(".test_tmp_sidecar").resolve()
        shutil.rmtree(sidecar_root, ignore_errors=True)
        try:
            cache_path = day_sidecar_root(sidecar_root, trade_date) / "index" / BUFFER_INDEX_FILENAME
            write_sidecar_frame(cache_path, stale_frame)
            with self.assertRaisesRegex(ValueError, "Invalid buffered sidecar file"):
                fetch_index_buffer_frame(
                    client=None,
                    context=context,
                    raw_root=Path.cwd(),
                    sidecar_root=sidecar_root,
                    config=None,
                    sleep_fn=lambda *_: None,
                    fetch_missing=False,
                )
        finally:
            shutil.rmtree(sidecar_root, ignore_errors=True)

    def test_metadata_is_resolved_from_supplied_raw_root(self) -> None:
        temp_root = Path(".test_tmp_metadata").resolve()
        shutil.rmtree(temp_root, ignore_errors=True)
        try:
            raw_root = temp_root / "atm-options-data"
            manifest_root = raw_root / "_repair" / "manifests"
            manifest_root.mkdir(parents=True)
            expiry_file = raw_root.parent / "nifty-2-year-historical-expiries.md"
            expiry_file.write_text("Date\n2024-03-28\n", encoding="utf-8")
            (manifest_root / TRADE_CALENDAR_FILENAME).write_text(
                json.dumps({"days": {"2099-01-01": {"description": "test"}}}),
                encoding="utf-8",
            )
            (manifest_root / REMOVED_NON_TRADING_DAYS_FILENAME).write_text(
                json.dumps([{"trade_date": "2099-01-02"}]),
                encoding="utf-8",
            )
            (manifest_root / REMOVED_UNRESOLVED_DAYS_FILENAME).write_text(
                json.dumps({"trade_date": "2099-01-03"}),
                encoding="utf-8",
            )

            self.assertEqual(resolve_nifty_expiry_file(raw_root), expiry_file)
            self.assertEqual(load_expiries_for_raw_root(raw_root), [date(2024, 3, 28)])
            self.assertEqual(load_holiday_dates(raw_root), {date(2099, 1, 1)})
            self.assertEqual(load_removed_trade_dates(raw_root), {date(2099, 1, 2), date(2099, 1, 3)})
        finally:
            shutil.rmtree(temp_root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

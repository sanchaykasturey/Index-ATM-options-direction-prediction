# Index ATM Options Direction Prediction

This repository documents a comparative, chronology-safe study of next-minute trinary direction prediction for NIFTY ATM weekly options. The project begins with a Lorentzian kNN baseline, expands into a larger fractal/regime feature surface, repairs the expanded pipeline, and then evaluates a broader recovery search that ultimately selects a different final winner.

The empirical progression is:

- `V1`: Lorentzian kNN baseline on compact state and cross-relational features
- `V2`: expanded fractal, roughness, and regime feature surface
- `V2a`: repaired V2 pipeline with stabilized retrieval and pruned defaults
- `V2b`: recovery benchmark using dynamic labels and multi-family model search

The strongest reported final configuration in the archived outputs is `V2b = HGB + compact_cross_rel_v1 + combined_dynamic`.

## Study Objective

The project predicts 1-minute-ahead trinary direction for ATM options:

- `-1`: down
- `0`: neutral
- `+1`: up

Separate targets are modeled for:

- ATM CALL direction
- ATM PUT direction

## Dataset and Engineering Method

### Source and scale

- Underlying market: NIFTY index plus synchronized ATM CALL and ATM PUT 1-minute bars
- Trading days in the archived study window: `488`
- Rows per trading day: `301` (see [`nifty_atm_pipeline.py`](nifty_atm_pipeline.py))
- Total synchronized rows: `146,888`

### Fixed chronological split

The main split is fixed across the comparative versions:

- Train: `2024-03-26` to `2025-08-13`
- Validation: `2025-08-14` to `2025-12-02`
- Test: `2025-12-03` to `2026-03-20`

These boundaries are defined in [`feature_dataset.py`](feature_dataset.py).

### Engineering pipeline

1. Collect and harmonize raw NIFTY and ATM option minute bars.
2. Rebuild ATM indicator continuity so option state is aligned across contract rolls.
3. Build feature datasets and run dataset verification checks.
4. Write freeze reports with dataset metadata and integrity hashes for reproducibility review.
5. Train candidate models and select winners on validation evidence.
6. Benchmark on the saved test window, apply a fairness overlay, and run extended diagnostics.

## Comparative Versions

| Version | Label mode | Default feature count | Selected model (CALL / PUT) | Main idea |
| --- | --- | ---: | --- | --- |
| V1 (`v1-full-l4`) | Fixed threshold | 217 | Lorentzian kNN / Lorentzian kNN | Compact state and cross-relational baseline |
| V2 (`v2-full-l4-cloud`) | Fixed threshold | 316 | Lorentzian kNN / Lorentzian kNN | Larger fractal, roughness, and regime feature surface |
| V2a (`v2a-full-l4-20260521-172503`) | Fixed threshold | 189 | kNN (Manhattan) / Lorentzian kNN | Repaired V2 pipeline with gated and pruned defaults |
| V2b (`v2b-full-l4-20260522`) | Combined dynamic | 189 | HGB / HGB on `compact_cross_rel_v1` | Recovery search across model families and compact cross-relational bundle |

The feature counts above come from the saved `freeze_report.json` artifacts in the local `output_results/` archive.

## Reported Results

The tables below are transcribed from the archived local comparison outputs under `output_results/`. That directory is ignored by default because the saved artifacts are large and environment-specific, so a fresh clone may not include them.

### Exact 3-class accuracy

| Run | CALL accuracy | PUT accuracy | Combined accuracy |
| --- | ---: | ---: | ---: |
| V1 (`v1-full-l4`) | 38.545% | 38.401% | 38.473% |
| V2 (`v2-full-l4-cloud`) | 38.104% | 38.117% | 38.110% |
| V2a (`v2a-full-l4-20260521-172503`) | 38.982% | 38.752% | 38.867% |
| V2b (`v2b-full-l4-20260522`) | 42.176% | 42.743% | 42.459% |

### Directional quality under native labels

Definitions:

- Directional hit rate: hit rate on actual non-neutral rows
- Move precision: precision when the model predicts a non-neutral move

| Run | Directional hit rate | Move precision | Predicted non-neutral rate |
| --- | ---: | ---: | ---: |
| V1 | 40.937% | 39.740% | 67.291% |
| V2 | 40.148% | 39.434% | 66.505% |
| V2a | 41.768% | 40.255% | 67.777% |
| V2b | 42.998% | 43.378% | 65.187% |

### Common fixed-threshold fairness overlay

Because V2b uses `combined_dynamic` labels, cross-version fairness is also reported with all versions re-scored under the same V1 fixed-threshold target definition.

| Run | Common fixed 3-class accuracy | Common fixed directional hit | Common fixed move precision |
| --- | ---: | ---: | ---: |
| V1 | 38.473% | 40.937% | 39.739% |
| V2 | 38.110% | 40.144% | 39.430% |
| V2a | 38.867% | 41.771% | 40.255% |
| V2b | 44.342% | 43.952% | 44.061% |

## Interpretation

- V2 feature expansion alone did not improve benchmark accuracy over V1.
- V2a repairs improved stability but only modestly changed headline benchmark accuracy.
- The largest reported step-change appears in V2b, where dynamic labels, compact cross-relational features, and HistGradientBoosting outperform the earlier kNN-centered setups.

## Important Evaluation Note

The saved V2b run explicitly marks `test_primary` as an exposed continuity benchmark rather than a pristine untouched final holdout. In the archived local outputs, this appears as:

- `evaluation_protocol = "test_primary_exposed_continuity_benchmark"` in `output_results/v2b-full-l4-20260522/run_config.json`
- an accompanying continuity note in `output_results/v2b-full-l4-20260522/run_summary.md`

To strengthen robustness beyond that exposed benchmark, the project also includes rolling day-block validation on the official validation span. The archived extended V2b recovery analysis reports combined rolling accuracy `0.4110` and macro-F1 `0.4097` for the selected dynamic compact HGB benchmark.

## Repository Layout

- [`nifty_atm_pipeline.py`](nifty_atm_pipeline.py): raw ATM and NIFTY ingestion, credential resolution, and collection helpers
- [`rolling_atm_indicator_rebuild.py`](rolling_atm_indicator_rebuild.py): continuity-safe ATM indicator reconstruction
- [`feature_dataset.py`](feature_dataset.py): V1 dataset construction and split logic
- [`feature_dataset_v2.py`](feature_dataset_v2.py): V2, V2a, and V2b feature engineering pipeline
- [`lorentzian_v1.py`](lorentzian_v1.py): V1 training, selection, and evaluation logic
- [`lorentzian_v2.py`](lorentzian_v2.py): V2-family training, recovery search, and diagnostics
- `verify_*.py` and `test_*.py`: verification and regression checks
- `data/`: local raw and processed datasets
- `output_results/`: local archived run outputs and comparison tables

## Credentials and Public Release Safety

This project is designed to use Breeze credentials at runtime rather than embedding them in source files.

- Environment variable support is built around `BREEZE_API_KEY`, `BREEZE_API_SECRET`, and `BREEZE_SESSION_TOKEN`.
- Command-line overrides are also supported in the data collection scripts.
- Local credential files should remain untracked and should never contain live secrets in a public repository.

If you use this repository publicly, keep credentials local and rotate any secret that was previously stored in a plaintext notes file.

## Quick Start

```powershell
# 1) Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2) Install dependencies
pip install -r requirements.txt

# 3) Example verification commands
python verify_feature_dataset.py --output-root data\processed\atm-options-state-features-v1
python verify_feature_dataset_v2.py --output-root data\processed\atm-options-state-features-v2-fractal --expected-day-count 488
```

## Reuse Note

If you reuse this methodology or cite the project, state clearly whether your comparison uses the native run labels or the common fixed-threshold overlay used for cross-version fairness.

# Index ATM Options Direction Prediction

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Time%20Series-0F766E)
![Research](https://img.shields.io/badge/Status-Research%20Prototype-6B7280)

> A chronology-safe research pipeline for predicting the next-minute direction of NIFTY weekly ATM CALL and PUT options with trinary classification, contract-aware feature engineering, Lorentzian kNN, and model-recovery experiments.

This project studies whether short-horizon option direction contains a repeatable signal after controlling for time ordering, changing ATM strikes, feature redundancy, label definitions, and evaluation protocol. It evolved from a compact Lorentzian kNN baseline into a broader feature-research pipeline, a model-recovery benchmark, and finally a contract-aware dataset correction.

## Start here: latest evaluation

The [V3 same-contract test results](docs/v3-test-results.md) are the latest evaluation of next-minute option direction for the specific contract selected at forecast time. The co-authored capstone paper below evaluates the earlier rolling-ATM target; its results are not directly comparable with V3. Both are historical research results, not evidence of executable trading returns.

## At A Glance

| Item | Details |
| --- | --- |
| Market | NIFTY index with weekly ATM CALL and PUT options |
| Input frequency | 1-minute synchronized bars |
| Forecast horizon | One minute ahead |
| Prediction task | `-1` down, `0` neutral, `+1` up |
| Modeling scope | CALL and PUT targets evaluated separately |
| Archived study window | 488 trading days and 146,888 synchronized minute rows |
| Validation design | Fixed chronological train, validation, and test periods |
| Latest data semantics | V3 same-contract option returns and labels |
| Execution scope | Research and paper evaluation only; no live order execution |

## Capstone Paper — Earlier Rolling-ATM Study

**Cross-Instrument Relational Features for Next-Minute ATM Nifty Option Direction: An Empirical Re-Evaluation of Lorentzian kNN with Mandelbrotian Priors**

[Read the MScFE capstone paper (PDF)](docs/Group-14066_MScFE_690_Capstone_Project_Final_Paper.pdf)

The PDF includes its WorldQuant University reproduction notice and remains all rights reserved. It is not covered by any source-code license associated with this repository.

## Why This Project Is Interesting

The central engineering lesson is that financial time series can be numerically tidy but economically mis-specified.

Earlier rolling-ATM files selected the nearest strike at every minute. When that strike changed, the next row could belong to a different option contract. Treating adjacent rows as a return therefore produced a valid-looking number with the wrong economic meaning for a held option position.

V3 resolves the selected option by exact `side`, `expiry`, `strike`, and `timestamp` identity. Prior, current, and next prices are then sourced from the same contract. The full reconstruction used the existing per-contract sidecars and was verified across all 488 processed days without refetching the dataset.

This makes the project more than a model leaderboard: it demonstrates data-semantic auditing, chronology-safe experimentation, and the discipline to withhold an invalid comparison when the target definition changes.

## Research Highlights

- Built a reproducible NIFTY ATM options feature pipeline from synchronized index and option bars.
- Enforced chronological train/validation/test boundaries rather than random row splits.
- Engineered local state, cross-relational, market-texture, volatility, fractal, roughness, regime, calendar, and z-score features.
- Compared Lorentzian kNN, Manhattan kNN, HistGradientBoosting, logistic regression, persistence, and majority-class baselines.
- Used feature pruning, ablations, rolling day-block validation, confusion matrices, segment diagnostics, return diagnostics, and bootstrap confidence intervals.
- Added a full-dataset contract-identity audit and a same-contract V3 dataset builder.
- Prepared a verified Linux/CUDA cloud workflow for Lightning AI, including dataset verification, smoke training, full evaluation, and archive checksums.

## Versioned Research Path

| Version | What changed | Selected approach | Role in the study |
| --- | --- | --- | --- |
| V1 | Compact state and cross-relational baseline | Lorentzian kNN | Establishes the initial benchmark |
| V2 | Expanded fractal, roughness, volatility, and regime feature surface | Lorentzian kNN | Tests whether broader representation improves the baseline |
| V2a | Repaired retrieval behavior, gated feature policy, and pruned defaults | Manhattan/Lorentzian kNN | Stabilizes the expanded pipeline |
| V2b | Dynamic labels, compact cross-relational features, and model-family recovery search | HGB + `compact_cross_rel_v1` | Strongest directly comparable predictive benchmark |
| V3 | Same-contract option returns, labels, and intraday contract histories | Contract-aware Lorentzian suite | Correctness milestone; not directly comparable with rolling-ATM V1/V2 targets |

## Archived Results

The following values are transcribed from the archived local evaluation outputs. The output archive is intentionally excluded from Git because it contains large, environment-specific datasets, models, and run artifacts.

### Native Run Metrics

These are each run's saved labels and therefore are useful for understanding the individual experiments, but V2b uses `combined_dynamic` labels while V1, V2, and V2a use fixed thresholds.

| Run | Selected model | Combined 3-class accuracy | Directional hit rate | Precision when predicting a move |
| --- | --- | ---: | ---: | ---: |
| V1 | Lorentzian kNN | 38.473% | 40.937% | 39.740% |
| V2 | Lorentzian kNN | 38.110% | 40.148% | 39.434% |
| V2a | Manhattan/Lorentzian kNN | 38.867% | 41.768% | 40.255% |
| V2b | HGB + `compact_cross_rel_v1` | **42.459%** | **42.998%** | **43.378%** |

### Common Fixed-Threshold Overlay

To reduce the label-definition confound, all V1 through V2b predictions were re-scored against the same V1 fixed thresholds. V2b remained the leader with **44.342% common fixed 3-class accuracy** and a day-bootstrap 95% confidence interval of **43.284% to 45.415%**.

The V2b `test_primary` artifact is explicitly documented as an exposed continuity benchmark rather than a pristine untouched final holdout. An additional five-fold rolling day-block validation on the official validation span reported **41.10% accuracy** and **40.97% macro-F1** across 43,800 rows for the selected V2b configuration.

### How To Read V3

V3 is deliberately not ranked in the table above. Its same-contract targets answer a different question from the rolling-ATM V1/V2 targets. Reporting a V3-versus-V2 accuracy win or loss would mix different economic targets and would not be a valid apples-to-apples comparison.

The V3 dataset audit covered 488 days and found zero verification issues, including complete same-contract current/prior/next coverage, complete required intraday histories, no duplicate timestamps, and no source-price mismatches.

The later full V3 evaluation scored 22,200 forecasts per side across 74 test sessions. Logistic regression achieved 42.55% accuracy for calls and 41.08% for puts, ahead of persistence and the selected kNN on both sides. The [archived V3 test metrics](docs/v3-test-metrics.csv) and [evaluation notes](docs/v3-test-results.md) document the sample, baselines, class recall, and provenance.

## Dataset Semantics

For a selected strike K_t at time t, the contract-aware option return is based on that same contract at the next minute:

```text
return(t -> t+1) = price(K_t, t+1) / price(K_t, t) - 1
```

The pipeline also preserves the contract's intraday history for rolling feature calculations. It does not repair the rolling file by grouping only on trade date and strike, because a strike can disappear and later reappear; exact timestamp lookup is required.

## Chronological Evaluation

The principal split is fixed across the archived V1 through V2b comparisons:

| Split | Dates |
| --- | --- |
| Train | `2024-03-26` to `2025-08-13` |
| Validation | `2025-08-14` to `2025-12-02` |
| Test | `2025-12-03` to `2026-03-20` |

The pipeline writes dataset manifests, freeze reports, verification reports, predictions, metrics, confusion matrices, segment diagnostics, and return diagnostics. These artifacts support reproducibility review without treating a single accuracy number as sufficient evidence.

## Reproducibility

The public repository contains source code and verification tooling. Raw market data, processed feature files, trained models, and large experiment outputs are excluded from version control.

### Local Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If the corresponding local datasets are available, the verification entry points are:

```bash
python verify_feature_dataset.py --output-root data/processed/atm-options-state-features-v1
python verify_feature_dataset_v2.py \
  --output-root data/processed/atm-options-state-features-v2-fractal \
  --expected-day-count 488
python verify_feature_dataset_v3.py
```

### Linux and Lightning AI

The V3 cloud workflow is documented in [`CLOUD_TRAINING_V3.md`](CLOUD_TRAINING_V3.md). It covers:

1. Installing pinned CUDA 13 dependencies.
2. Verifying the frozen V3 dataset before training.
3. Running a bounded GPU smoke test.
4. Running the full V3 evaluation.
5. Verifying the resulting run and archive checksums.

The bundle packager is [`package_v3_cloud_bundle.py`](package_v3_cloud_bundle.py), and the V3 training entry point is [`train_lorentzian_v3.py`](train_lorentzian_v3.py).

## Repository Map

| Area | Files |
| --- | --- |
| Data ingestion and continuity | [`nifty_atm_pipeline.py`](nifty_atm_pipeline.py), [`rolling_atm_indicator_rebuild.py`](rolling_atm_indicator_rebuild.py) |
| Feature construction | [`feature_dataset.py`](feature_dataset.py), [`feature_dataset_v2.py`](feature_dataset_v2.py), [`build_contract_aware_feature_dataset.py`](build_contract_aware_feature_dataset.py) |
| Training and evaluation | [`lorentzian_v1.py`](lorentzian_v1.py), [`lorentzian_v2.py`](lorentzian_v2.py), [`train_lorentzian_v1.py`](train_lorentzian_v1.py), [`train_lorentzian_v2.py`](train_lorentzian_v2.py), [`train_lorentzian_v3.py`](train_lorentzian_v3.py) |
| Verification and regression tests | `verify_*.py`, `test_*.py` |
| Cloud packaging | [`CLOUD_TRAINING_V3.md`](CLOUD_TRAINING_V3.md), [`package_v3_cloud_bundle.py`](package_v3_cloud_bundle.py), [`requirements-v3-cloud.txt`](requirements-v3-cloud.txt) |
| Research paper | [`Group-14066_MScFE_690_Capstone_Project_Final_Paper.pdf`](docs/Group-14066_MScFE_690_Capstone_Project_Final_Paper.pdf) |

## Credentials and Safety

Data collection uses Breeze credentials supplied at runtime. No live credentials belong in source control.

Supported environment variables are:

```text
BREEZE_API_KEY
BREEZE_API_SECRET
BREEZE_SESSION_TOKEN
```

The tracked credential template contains placeholders only. Keep real credential files untracked, never paste session tokens into commits, and rotate any secret that may previously have been stored in plaintext.

## Limitations

- This is a short-horizon classification study, not a claim of guaranteed profitability.
- Accuracy is only one view of usefulness; transaction costs, slippage, liquidity, execution timing, and position sizing require separate research.
- V2b's primary test artifact is an exposed continuity benchmark, so the rolling validation evidence is important context.
- V3 improves target semantics and data correctness, but its same-contract targets cannot be directly ranked against the rolling-ATM V1/V2 targets.
- A fresh clone does not contain the ignored data and output archives needed to reproduce the archived numeric tables immediately.

## Responsible Reuse

This repository is intended for research, education, and reproducible experimentation. If you reuse the results, state whether you are using native labels or the common fixed-threshold overlay, and distinguish rolling-ATM synthetic targets from same-contract option returns.

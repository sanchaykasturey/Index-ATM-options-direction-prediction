# V3 same-contract test results

This evaluation followed the specific NIFTY weekly option selected at forecast time into the next minute. The three labels were down, neutral, and up, with fixed neutral bands estimated from the training split. The test covered 74 sessions from 3 December 2025 through 20 March 2026. The four methods used identical timestamps, underlying returns, and labels within each side, with 22,200 scored forecasts for calls and 22,200 for puts.

| Method | Call accuracy | Call balanced accuracy | Put accuracy | Put balanced accuracy |
| --- | ---: | ---: | ---: | ---: |
| Most frequent class in the fitting period | 33.33% | 33.33% | 33.07% | 33.33% |
| Persistence | 38.25% | 37.98% | 36.83% | 36.77% |
| Selected kNN | 33.84% | 33.76% | 34.39% | 34.31% |
| Logistic regression | 42.55% | 41.38% | 41.08% | 40.74% |

Logistic regression correctly identified 73.5% of actual neutral call outcomes and 70.9% of actual neutral put outcomes. Up-class recall was about 21% on both sides. These are historical classification results for the V3 same-contract target. The co-authored paper evaluated the earlier rolling-ATM target. Trading performance after costs and performance on fresh dates remain open questions.

## Methods and metrics

- The most-frequent-class baseline predicts the modal class from training and validation, separately for calls and puts. Persistence repeats the preceding available outcome in chronological order, starting with the final validation outcome.
- Logistic regression and selected kNN used the same feature set and the same training-plus-validation history for fitting and neighbor retrieval, respectively. The selected kNN used Lorentzian distance for calls and Manhattan distance for puts.
- Accuracy is correct classifications divided by all forecasts. Class recall is correct classifications within an actual class divided by that class's support. Balanced accuracy averages the three recalls. Macro-F1 averages the three per-class F1 scores.
- The [aggregate CSV](v3-test-metrics.csv) records rates as fractions, with class support and correctly classified counts alongside the rates.

## Provenance

The aggregate was recalculated from `predictions_test_primary.csv` in the archived run `v3-contract-aware-full-l4-repaired` and checked against its `metrics_test.csv`. The prediction artifact's SHA-256 is `48cd5d54d1a81a1ef5f0eafba01ec4597d7b062bfc2f4d1d3fd6d4eff1dbae7b`. The archive's freeze record has no Git commit recorded. The public repository documents the V3 workflow and provides this aggregate export for inspection.

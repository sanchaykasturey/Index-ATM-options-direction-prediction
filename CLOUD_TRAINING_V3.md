# V3 Contract-Aware Cloud Training

This bundle contains the frozen V3 same-contract dataset, not the earlier rolling-ATM V1 or V2 datasets.

## Setup

Use a Linux CUDA 13 GPU machine on Lightning AI. Python 3.11 through 3.14 is supported by the included dependency versions.

```bash
unzip atm-options-v3-contract-aware-training.zip
cd atm-options-v3-contract-aware-training
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-v3-cloud.txt
```

## Verify The Dataset

```bash
python verify_feature_dataset_v3.py
```

Expected result: 488 days, 146888 rows, and zero issues.

## GPU Smoke Run

Run this once after setup. It writes only under `output_results/`.

```bash
python train_lorentzian_v3.py \
  --smoke \
  --run-id v3-smoke-cloud \
  --gpu-profile l4 \
  --smoke-days-per-split 1 \
  --train-eval-rows 10 \
  --query-batch-size 4 \
  --reference-chunk-size 128

python verify_lorentzian_v3.py output_results/v3-smoke-cloud
```

## Full V3 Evaluation

```bash
python train_lorentzian_v3.py \
  --full \
  --run-id v3-contract-aware-full-l4 \
  --gpu-profile l4 \
  --train-eval-rows 10000 \
  --with-baselines \
  --with-ablations

python verify_lorentzian_v3.py output_results/v3-contract-aware-full-l4
```

The run evaluates fixed-label CALL and PUT targets on the frozen chronological test split. It writes metrics, predictions, return diagnostics, segment diagnostics, models, and a reproducibility report.

V3 uses same-contract option returns and labels. The old V1/V2 rolling-ATM targets are therefore not comparable, and the V3 report intentionally does not publish a V1 comparison or promotion verdict.

## Archive Integrity

The archive includes `ARCHIVE_MANIFEST.sha256`. Verify it after extraction:

```bash
sha256sum -c ARCHIVE_MANIFEST.sha256
```

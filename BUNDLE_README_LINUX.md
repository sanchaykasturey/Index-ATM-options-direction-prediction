# V2 Cloud Bundle (Linux / Lightning AI Studio)

This bundle is prepared for running V2 Lorentzian-Mandelbrot training and testing on a Linux GPU instance.

## Included

- Core training/testing scripts:
  - `train_lorentzian_v2.py`
  - `verify_lorentzian_v2.py`
  - `freeze_v2_dataset.py`
  - `lorentzian_v2.py`
  - `lorentzian_v1.py` (shared distance backend + baselines)
- Dataset build/verify scripts:
  - `build_feature_dataset_v2.py`
  - `feature_dataset_v2.py`
  - `verify_feature_dataset_v2.py`
  - V1 equivalents for compatibility/tests
- Test suites:
  - `test_lorentzian_v2.py`
  - `test_lorentzian_v1.py`
  - `test_feature_dataset_v2.py`
  - other repo tests
- Datasets and benchmark artifacts:
  - `data/processed/atm-options-state-features-v2-fractal`
  - `data/processed/atm-options-state-features-v1`
  - `output_results/v1-full-l4`
- Dependencies:
  - `requirements.txt`
  - `requirements-gpu-cuda13.txt`

## Linux Setup

```bash
cd Index-ATM-options-direction-prediction
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
# Optional GPU path (CUDA/cuDNN compatible environment)
python -m pip install -r requirements-gpu-cuda13.txt
```

## Quick Verification

```bash
python verify_feature_dataset_v2.py --output-root data/processed/atm-options-state-features-v2-fractal --expected-day-count 488
python -m unittest test_lorentzian_v2.py
```

## Smoke Training (Recommended First)

```bash
python train_lorentzian_v2.py \
  --smoke \
  --dataset-root data/processed/atm-options-state-features-v2-fractal \
  --benchmark-run-root output_results/v1-full-l4 \
  --output-root output_results \
  --run-id v2-smoke-cloud \
  --distance-device cuda \
  --gpu-profile l4 \
  --smoke-days-per-split 1 \
  --train-eval-rows 10 \
  --query-batch-size 4 \
  --reference-chunk-size 128

python verify_lorentzian_v2.py output_results/v2-smoke-cloud
```

## Full V2 Training

```bash
python train_lorentzian_v2.py \
  --full \
  --dataset-root data/processed/atm-options-state-features-v2-fractal \
  --benchmark-run-root output_results/v1-full-l4 \
  --output-root output_results \
  --run-id v2-full-l4-cloud \
  --distance-device cuda \
  --gpu-profile l4 \
  --train-eval-rows 10000

python verify_lorentzian_v2.py output_results/v2-full-l4-cloud
```

## Notes

- V2 cloud training now defaults to CUDA and L4 batch sizing.
- Use `--allow-cpu --distance-device cpu` only for local smoke checks without a CUDA GPU.
- `--with-baselines` and `--with-ablations` are available for research diagnostics, but they are disabled by default for efficient full cloud training.
- Keep the relative paths unchanged inside the extracted bundle.
- V2 run comparison expects benchmark artifacts under `output_results/v1-full-l4`.

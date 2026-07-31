# Reproducibility Notes

## Scope

This repository supports reproducibility of paper tables/figures without retraining.

## Fixed Seed

Global seed is `42` and is applied in:
- `main.py` via `_set_global_seed` before baselines/CNN workflows.
- `scripts/common_cpu_benchmark.py` via `set_seed`.
- `model.py` smoke test block (`if __name__ == "__main__"`).

## Environment Snapshot (from canonical benchmark context)

- Python: 3.10.12
- NumPy: see `artifacts/paper/manifest.json`
- PyTorch: 2.5.1 (canonical artifact context)
- scikit-learn: see `artifacts/paper/manifest.json`
- CPU benchmark target: 1 thread, batch size 1, warm-up 20, timed calls 300

## Canonical Checkpoints and Results

- 1D-CNN checkpoint: `artifacts/cnn_raw.pth`
  - Canonical metrics: Accuracy 0.9980, Macro-F1 0.9980, Params 86,246, Errors 3
- 2D-CNN checkpoint: `artifacts/cnn_spectrogram.pth`
  - Canonical metrics: Accuracy 0.9940, Macro-F1 0.9940, Params 389,574, Errors 9

Canonical paper artifacts are listed in `artifacts/paper/manifest.json`.

## Command Set

### Compile/smoke
```bash
python -m compileall .
python model.py
python main.py --help
python scripts/common_cpu_benchmark.py --help
```

### Baselines and CNN workflows
```bash
python main.py --dataset-root "$GNSS_DATASET_ROOT" baselines
python main.py --dataset-root "$GNSS_DATASET_ROOT" train-cnn --mode raw
python main.py --dataset-root "$GNSS_DATASET_ROOT" train-cnn --mode spectrogram
```

### Common-CPU benchmark (model-only timing)
```bash
python scripts/common_cpu_benchmark.py \
  --dataset-root "$GNSS_DATASET_ROOT" \
  --raw-checkpoint artifacts/cnn_raw.pth \
  --spectrogram-checkpoint artifacts/cnn_spectrogram.pth \
  --threads 1 --warmup 20 --samples-per-class 10 --repeats 5
```

## Timing Inclusion/Exclusion

Included in timing:
- model forward/predict on preloaded tensors/features.

Excluded from timing:
- feature extraction,
- STFT/spectrogram preprocessing,
- file I/O.

## Recreate Table II and Confusion Matrices Without Retraining

1. Use canonical JSON/CSV files from `artifacts/paper/`.
2. Use notebooks `03` to `05` for table/figure regeneration from existing artifacts.
3. Use confusion matrices in `artifacts/paper/confusion_matrices/` as fixed outputs.

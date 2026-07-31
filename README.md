# GNSS Jamming Classification (Code for Conference Paper)

This repository contains code and fixed artifacts for a GNSS interference classification benchmark using three input representations:
- Handcrafted 17-feature vectors with classical ML models.
- Raw IQ (2-channel) with a lightweight 1D-CNN.
- STFT spectrograms with a lightweight 2D-CNN.

The dataset is external and not included in this repository. See `DATASET.md`.

## Important Context

This benchmark uses synthetic, high-JSR conditions. Very small differences among top accuracy values should not be over-interpreted as universal ranking across all operational scenarios.

The timing benchmark in this repository is model-only:
- Included: forward prediction/inference of already loaded models.
- Excluded: feature extraction, STFT generation, and file I/O.

## Canonical Results Used in the Paper

| Model | Accuracy | Macro-F1 | Capacity | Size | Errors |
|---|---:|---:|---|---:|---:|
| RandomForest | 1.0000 | 1.0000 | 400 trees | 2.9937 MB | 0 |
| MLP | 1.0000 | 1.0000 | 10,950 fitted weights/biases | 0.1730 MB | 0 |
| LogisticRegression | 0.9993 | 0.9993 | 108 fitted coefficients | 0.001542 MB | 1 |
| 1D-CNN raw IQ | 0.9980 | 0.9980 | 86,246 trainable parameters | 0.3317 MB | 3 |
| 2D-CNN spectrogram | 0.9940 | 0.9940 | 389,574 trainable parameters | 1.4898 MB | 9 |
| SVM | 0.9620 | 0.9616 | 891 support vectors | 0.1545 MB | 57 |

## Common-CPU Benchmark (Canonical)

Hardware/method: AMD Ryzen 9 7950X, CPU, 1 thread, batch size 1, 20 warm-up calls, 300 timed calls, preloaded inputs, no I/O or preprocessing in timed region.

| Model | Median [ms] | IQR [ms] |
|---|---:|---:|
| LogisticRegression | 0.141 | 0.00327 |
| MLP | 0.167 | 0.00412 |
| SVM | 0.207 | 0.00519 |
| 1D-CNN | 7.52 | 0.0133 |
| RandomForest | 7.91 | 0.0622 |
| 2D-CNN | 35.2 | 1.36 |

Key takeaway: LogisticRegression is the main efficiency reference. RandomForest has the largest serialized estimator and is slightly slower than 1D-CNN in this benchmark.

## Environment and Installation

### Python
- Python 3.10+

### Install
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

PyTorch notes:
- CPU-only: install CPU wheels from the official PyTorch index.
- CUDA: install CUDA-matching wheels for your driver/GPU.

## Dataset Setup

Set dataset root with either:
1. CLI argument `--dataset-root`, or
2. environment variable `GNSS_DATASET_ROOT`, or
3. fallback default from `config.py`.

Example:
```bash
export GNSS_DATASET_ROOT=/path/to/Raw_IQ_Dataset
```

Expected dataset structure is documented in `DATASET.md`.

## Reproducible Command Set

### 1) Sanity checks
```bash
python model.py
python main.py --help
python scripts/common_cpu_benchmark.py --help
```

### 2) Baselines (17 handcrafted features)
```bash
python main.py --dataset-root "$GNSS_DATASET_ROOT" baselines
```

### 3) Train CNNs (if needed)
```bash
python main.py --dataset-root "$GNSS_DATASET_ROOT" train-cnn --mode raw
python main.py --dataset-root "$GNSS_DATASET_ROOT" train-cnn --mode spectrogram
```

### 4) Evaluate existing checkpoints (no retraining)
Use the fixed artifacts in `artifacts/paper/` and checkpoints:
- `artifacts/cnn_raw.pth`
- `artifacts/cnn_spectrogram.pth`

### 5) Generate common-CPU benchmark (model-only)
```bash
python scripts/common_cpu_benchmark.py \
  --dataset-root "$GNSS_DATASET_ROOT" \
  --raw-checkpoint artifacts/cnn_raw.pth \
  --spectrogram-checkpoint artifacts/cnn_spectrogram.pth \
  --threads 1 --warmup 20 --samples-per-class 10 --repeats 5
```

### 6) Notebooks order
Run notebooks in this order for analysis artifacts:
- `01_load_dataset.ipynb`
- `02_visualize_iq_and_spectrograms.ipynb`
- `03_feature_baselines.ipynb`
- `04_neural_vis.ipynb`
- `05_results_and_confusion_matrix.ipynb`
- `06_dataloader_debug.ipynb` (diagnostic only)

## Paper Artifact Files

Canonical files used in the manuscript are under `artifacts/paper/`:
- `baseline_results.json`
- `cnn_raw_results.json`
- `cnn_spectrogram_results.json`
- `common_cpu_benchmark.csv`
- `common_cpu_benchmark.json`
- `paper_summary_table.csv`
- `paper_per_class_metrics.csv`
- `confusion_matrices/`
- `manifest.json`

## Code Availability Statement (for manuscript)

The raw-IQ dataset is publicly available from Zenodo at DOI 10.5281/zenodo.4629685. The feature-extraction, training, evaluation, common-CPU timing, configuration, and figure-generation code, together with the fixed seed and derived paper artifacts, is available at [FINAL REPOSITORY URL].

## Citation

- Dataset DOI: 10.5281/zenodo.4629685
- See `CITATION.cff` for code and paper citation metadata.

## Limitations

- The benchmark focuses on one synthetic, high-JSR setup and may not transfer directly to operational channels.
- Timing values are platform-dependent and should be compared by relative order and robust statistics (median/IQR), not absolute micro-differences.
- Model-only latency excludes preprocessing and storage overhead, which may dominate in end-to-end systems.

# Dataset Access

The dataset is external and is not distributed with this repository.

Zenodo DOI: 10.5281/zenodo.4629685

## Expected Directory Structure

Set your dataset root to the folder that contains both `Training/` and `Testing/`.

```text
Raw_IQ_Dataset/
  Training/
    DME/
    NB/
    NoJam/
    SingleAM/
    SingleChirp/
    SingleFM/
  Testing/
    DME/
    NB/
    NoJam/
    SingleAM/
    SingleChirp/
    SingleFM/
```

Each class directory should contain `.mat` files with complex IQ under key `GNSS_plus_Jammer_awgn`.

## Configure Path

Use one of the following:

1. CLI (highest priority):
```bash
python main.py --dataset-root /path/to/Raw_IQ_Dataset inspect
```

2. Environment variable:
```bash
export GNSS_DATASET_ROOT=/path/to/Raw_IQ_Dataset
python main.py inspect
```

3. Fallback default in `config.py` (`dataset_root`).

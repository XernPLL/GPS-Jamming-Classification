config = {
    # Root folder containing Training/ and Testing/ subfolders.
    # Priority at runtime: --dataset-root > GNSS_DATASET_ROOT > this default.
    "dataset_root": "dataset",

    # Names of dataset subfolders for split selection.
    # Typical values: "Training", "Testing"
    "train_split": "Training",
    "test_split": "Testing",

    # Class folder names used for label indexing (order defines class index).
    # Keep in sync with real directory names.
    "class_names": ["DME", "NB", "NoJam", "SingleAM", "SingleChirp", "SingleFM"],

    # Human-readable names used in reports/plots/W&B.
    "display_class_names": [
        "DME",
        "narrowband",
        "no jamming",
        "single AM",
        "single chirp",
        "single FM",
    ],

    # Key used to read IQ array from MAT files.
    "mat_key": "GNSS_plus_Jammer_awgn",

    # Input normalization mode.
    # Supported: "rms", "maxabs", "none"
    "normalize": "rms",

    # Expected number of IQ samples in one file (informational/config helper).
    "sample_length": 16368,

    # STFT parameters for spectrogram-based models.
    # nperseg: window length, noverlap: overlap between windows, nfft: FFT bins.
    "spectrogram_nperseg": 256,
    "spectrogram_noverlap": 192,
    "spectrogram_nfft": 256,

    # Dataloader settings.
    # batch_size typical: 16-128 depending on GPU memory.
    # num_workers typical: 0-8 depending on CPU and storage speed.
    "batch_size": 32,
    "num_workers": 4,

    # Random seed for reproducibility (splits, shuffling where applicable).
    "random_state": 42,

    # Output directories for metrics, plots, and model files.
    "results_dir": "artifacts",

    # Default action when running `python main.py` without CLI args.
    # Supported: "inspect", "export-features", "baselines", "train-cnn"
    "default_command": "train-cnn",

    # Default CNN variant used with default_command="train-cnn".
    # Supported: "raw" (1D CNN on IQ), "spectrogram" (2D CNN on STFT)
    "default_cnn_mode": "raw",

    # W&B integration settings.
    # wandb: True/False
    # wandb_entity can be None if not needed.
    "wandb": False,
    "wandb_project": "gnss-jamming-classification",
    "wandb_entity": None,

    # Run display name in W&B and checkpoint subfolder naming context.
    "run_name": "gnss_jamming_run",

    # Fraction of training data used for validation.
    # Typical range: 0.1-0.3
    "validation_split": 0.2,

    # Validation cadence in epochs.
    # 1 = validate every epoch, 2 = every second epoch, etc.
    "val_every_n_epochs": 1,

    # Test cadence in epochs during training.
    # 0 = disable periodic test (only final test), >0 = run every N epochs.
    "test_every_n_epochs": 0,

    # How often to log step-level metrics to W&B/console (in training steps).
    # Smaller value = denser curves, more logging overhead.
    "wandb_log_every_n_steps": 25,

    # Spectrogram media logging to W&B (only for spectrogram mode).
    # media_every_n_epochs: log spectrogram image grid every N epochs.
    # media_max_images: number of examples in a single grid image.
    "log_spectrogram_examples": True,
    "media_every_n_epochs": 1,
    "media_max_images": 6,

    # Console and checkpoint behavior.
    # print_enabled: True/False for live logs.
    # save_every_n_epochs: save periodic checkpoint every N epochs.
    "print_enabled": True,
    "save_every_n_epochs": 2,
    "checkpoint_dir": "artifacts/checkpoints",

    # Automatic mixed precision.
    # True recommended on modern CUDA GPUs; False for strict FP32/debug.
    "amp": False,

    # Hyperparameters for 1D CNN on raw IQ.
    # hidden_channels typical: 64-256
    # dropout typical: 0.1-0.5
    # learning_rate typical: 1e-4 to 3e-3
    # epochs typical: 10-100
    "raw_cnn": {
        "hidden_channels": 128,
        "dropout": 0.2,
        "learning_rate": 1e-4,
        "epochs": 40,
    },

    # Hyperparameters for 2D CNN on spectrograms.
    "spectrogram_cnn": {
        "hidden_channels": 128,
        "dropout": 0.2,
        "learning_rate": 1e-4,
        "epochs": 40,
    },

    # Hyperparameters for MLP baseline on handcrafted features.
    # hidden_dim typical: 64-512
    # dropout typical: 0.1-0.5
    "mlp": {
        "hidden_dim": 128,
        "dropout": 0.25,
    },
}

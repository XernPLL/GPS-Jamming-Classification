#!/usr/bin/env python3
"""Common-CPU inference benchmark for the GNSS interference paper.

Purpose
-------
Re-measure *model-only* inference latency for all six models on one CPU,
with batch size 1 and identical timing methodology. File I/O and signal
preprocessing are excluded from the timed region. Classical models are
re-fitted with the same definitions as in trainer.py; CNN weights are loaded
from the checkpoints produced by main.py.

Run from the project root, for example:
    python scripts/common_cpu_benchmark.py \
        --raw-checkpoint artifacts/cnn_raw.pth \
        --spectrogram-checkpoint artifacts/cnn_spectrogram.pth

Outputs (default: artifacts/benchmark/):
    common_cpu_benchmark.csv
    common_cpu_benchmark.json

The script does not retrain either CNN.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import torch

# Keep root imports stable when invoking from scripts/.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import config  # noqa: E402
from model import build_model, count_trainable_parameters  # noqa: E402
from operation import GnssJammingDataset, build_feature_matrix  # noqa: E402
from trainer import model_size_mb, train_classical_models  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark classical and CNN GNSS interference classifiers on the "
            "same CPU with batch size 1."
        )
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Dataset root containing Training/ and Testing/ (default: config.py or GNSS_DATASET_ROOT).",
    )
    parser.add_argument(
        "--raw-checkpoint",
        type=Path,
        default=Path(config["results_dir"]) / "cnn_raw.pth",
        help="Checkpoint produced by `python main.py train-cnn --mode raw`.",
    )
    parser.add_argument(
        "--spectrogram-checkpoint",
        type=Path,
        default=Path(config["results_dir"]) / "cnn_spectrogram.pth",
        help="Checkpoint produced by `python main.py train-cnn --mode spectrogram`.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(config["results_dir"]) / "benchmark",
        help="Directory for CSV/JSON output.",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=10,
        help="Preloaded test samples per class used for timing (default: 10).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Number of passes over the selected test samples (default: 5).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=20,
        help="Untimed warm-up calls per model (default: 20).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="CPU threads used by PyTorch and RandomForest inference (default: 1).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=int(config.get("random_state", 42)),
        help="Random seed (default: config random_state).",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cpu_model_name() -> str:
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except Exception:
            pass
    value = platform.processor() or platform.uname().processor
    return value or "unknown"


def state_dict_from_checkpoint(path: Path) -> dict[str, torch.Tensor]:
    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}\n"
            "Create it with main.py or pass the correct --raw-checkpoint/"
            "--spectrogram-checkpoint path."
        )
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        return payload["model_state_dict"]
    if isinstance(payload, dict) and all(isinstance(v, torch.Tensor) for v in payload.values()):
        return payload
    raise ValueError(f"Unsupported checkpoint format: {path}")


def load_cnn(mode: str, checkpoint: Path) -> torch.nn.Module:
    if mode == "raw":
        model = build_model(
            "raw_cnn",
            num_classes=len(config["class_names"]),
            hidden_dim=int(config["raw_cnn"]["hidden_channels"]),
            dropout=float(config["raw_cnn"]["dropout"]),
        )
    elif mode == "spectrogram":
        model = build_model(
            "spectrogram_cnn",
            num_classes=len(config["class_names"]),
            hidden_dim=int(config["spectrogram_cnn"]["hidden_channels"]),
            dropout=float(config["spectrogram_cnn"]["dropout"]),
        )
    else:
        raise ValueError(f"Unknown CNN mode: {mode}")

    state = state_dict_from_checkpoint(checkpoint)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Checkpoint architecture mismatch for {mode}: {checkpoint}. "
            "Make sure config.py and model.py match the training run."
        ) from exc
    model.to("cpu").eval()
    return model


def select_stratified_indices(dataset: GnssJammingDataset, samples_per_class: int) -> list[int]:
    if samples_per_class < 1:
        raise ValueError("--samples-per-class must be at least 1")
    chosen: list[int] = []
    counts: dict[int, int] = {i: 0 for i in range(len(config["class_names"]))}
    for index, record in enumerate(dataset.samples):
        label = int(record.label)
        if counts[label] < samples_per_class:
            chosen.append(index)
            counts[label] += 1
        if all(value >= samples_per_class for value in counts.values()):
            break
    missing = {label: samples_per_class - count for label, count in counts.items() if count < samples_per_class}
    if missing:
        raise RuntimeError(f"Not enough test samples for stratified timing selection: {missing}")
    return chosen


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def summarise_timings_ms(values: list[float]) -> dict[str, float | int]:
    if not values:
        raise ValueError("No timing samples collected")
    q1 = percentile(values, 25)
    q3 = percentile(values, 75)
    return {
        "calls": len(values),
        "median_ms": float(statistics.median(values)),
        "mean_ms": float(statistics.fmean(values)),
        "std_ms": float(statistics.pstdev(values)),
        "q1_ms": q1,
        "q3_ms": q3,
        "iqr_ms": q3 - q1,
        "p95_ms": percentile(values, 95),
    }


def benchmark_calls(
    call: Callable[[Any], Any],
    samples: list[Any],
    warmup: int,
    repeats: int,
) -> dict[str, float | int]:
    if repeats < 1:
        raise ValueError("--repeats must be at least 1")
    if not samples:
        raise ValueError("No benchmark samples provided")

    for i in range(max(warmup, 0)):
        call(samples[i % len(samples)])

    timings_ms: list[float] = []
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(repeats):
            for sample in samples:
                start_ns = time.perf_counter_ns()
                call(sample)
                end_ns = time.perf_counter_ns()
                timings_ms.append((end_ns - start_ns) / 1_000_000.0)
    finally:
        if gc_was_enabled:
            gc.enable()
    return summarise_timings_ms(timings_ms)


def unwrap_pipeline_final_estimator(fitted_model: Any) -> Any:
    if hasattr(fitted_model, "named_steps") and fitted_model.named_steps:
        return list(fitted_model.named_steps.values())[-1]
    return fitted_model


def capacity_description(name: str, fitted_model: Any) -> str:
    estimator = unwrap_pipeline_final_estimator(fitted_model)
    if name == "RandomForest":
        return f"{int(getattr(estimator, 'n_estimators', 0))} trees"
    if name == "SVM":
        n_support = getattr(estimator, "n_support_", None)
        if n_support is not None:
            return f"{int(np.sum(n_support))} support vectors"
        return "support-vector count unavailable"
    if name == "LogisticRegression":
        coef = getattr(estimator, "coef_", None)
        intercept = getattr(estimator, "intercept_", None)
        total = int(coef.size if coef is not None else 0) + int(intercept.size if intercept is not None else 0)
        return f"{total} fitted coefficients"
    if name == "MLP":
        coefs = getattr(estimator, "coefs_", [])
        intercepts = getattr(estimator, "intercepts_", [])
        total = int(sum(x.size for x in coefs) + sum(x.size for x in intercepts))
        return f"{total} fitted weights/biases"
    return "n/a"


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if args.threads < 1:
        raise ValueError("--threads must be at least 1")
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    dataset_root = Path(
        args.dataset_root
        or os.getenv("GNSS_DATASET_ROOT")
        or config["dataset_root"]
    ).expanduser().resolve()
    if not (dataset_root / config["train_split"]).exists() or not (dataset_root / config["test_split"]).exists():
        raise FileNotFoundError(
            f"Dataset root does not contain {config['train_split']}/ and {config['test_split']}/: "
            f"{dataset_root}"
        )

    print("Building handcrafted feature matrices and fitting classical models...")
    X_train, y_train, _ = build_feature_matrix(
        dataset_root,
        config["train_split"],
        normalize=config["normalize"],
        mat_key=config["mat_key"],
        class_names=config["class_names"],
    )
    X_test, y_test, _ = build_feature_matrix(
        dataset_root,
        config["test_split"],
        normalize=config["normalize"],
        mat_key=config["mat_key"],
        class_names=config["class_names"],
    )
    classical_results, fitted_classical = train_classical_models(
        X_train,
        y_train,
        X_test,
        y_test,
        class_names=config["display_class_names"],
        random_state=args.seed,
    )
    classical_result_by_name = {row["model"]: row for row in classical_results}

    # Use one thread for RF inference, matching the declared benchmark setting.
    rf_model = fitted_classical.get("RandomForest")
    if rf_model is not None and hasattr(rf_model, "n_jobs"):
        rf_model.n_jobs = args.threads

    raw_dataset = GnssJammingDataset(
        root=dataset_root,
        split=config["test_split"],
        mode="raw_iq",
        normalize=config["normalize"],
        mat_key=config["mat_key"],
        class_names=config["class_names"],
        spectrogram_nperseg=config["spectrogram_nperseg"],
        spectrogram_noverlap=config["spectrogram_noverlap"],
        spectrogram_nfft=config["spectrogram_nfft"],
    )
    spec_dataset = GnssJammingDataset(
        root=dataset_root,
        split=config["test_split"],
        mode="spectrogram",
        normalize=config["normalize"],
        mat_key=config["mat_key"],
        class_names=config["class_names"],
        spectrogram_nperseg=config["spectrogram_nperseg"],
        spectrogram_noverlap=config["spectrogram_noverlap"],
        spectrogram_nfft=config["spectrogram_nfft"],
    )
    indices = select_stratified_indices(raw_dataset, args.samples_per_class)
    if len(raw_dataset) != len(spec_dataset):
        raise RuntimeError("Raw and spectrogram test datasets have different lengths")

    print(f"Preloading {len(indices)} raw-IQ and spectrogram test samples...")
    raw_samples = [raw_dataset[index][0].unsqueeze(0).contiguous() for index in indices]
    spec_samples = [spec_dataset[index][0].unsqueeze(0).contiguous() for index in indices]
    feature_samples = [X_test[index : index + 1] for index in indices]

    print("Loading CNN checkpoints...")
    raw_cnn = load_cnn("raw", args.raw_checkpoint.expanduser().resolve())
    spec_cnn = load_cnn("spectrogram", args.spectrogram_checkpoint.expanduser().resolve())

    common = {
        "execution_backend": "CPU",
        "batch_size": 1,
        "preprocessing_in_timed_region": False,
        "file_io_in_timed_region": False,
        "warmup_calls": args.warmup,
        "repeats": args.repeats,
        "selected_test_samples": len(indices),
        "samples_per_class": args.samples_per_class,
        "threads": args.threads,
    }

    rows: list[dict[str, Any]] = []

    print("Benchmarking classical models...")
    for name in ["RandomForest", "MLP", "LogisticRegression", "SVM"]:
        fitted = fitted_classical[name]
        stats = benchmark_calls(
            lambda x, model=fitted: model.predict(x),
            feature_samples,
            warmup=args.warmup,
            repeats=args.repeats,
        )
        result_row = classical_result_by_name[name]
        rows.append(
            {
                "model": name,
                "input": "handcrafted",
                "accuracy": float(result_row["accuracy"]),
                "macro_f1": float(result_row["macro_f1"]),
                "capacity": capacity_description(name, fitted),
                "model_size_mb": float(model_size_mb(fitted)),
                **common,
                **stats,
            }
        )

    print("Benchmarking CNNs...")
    with torch.inference_mode():
        raw_stats = benchmark_calls(
            lambda x: raw_cnn(x),
            raw_samples,
            warmup=args.warmup,
            repeats=args.repeats,
        )
        spec_stats = benchmark_calls(
            lambda x: spec_cnn(x),
            spec_samples,
            warmup=args.warmup,
            repeats=args.repeats,
        )

    rows.append(
        {
            "model": "1D-CNN",
            "input": "raw IQ",
            "accuracy": "from existing test artifact",
            "macro_f1": "from existing test artifact",
            "capacity": f"{count_trainable_parameters(raw_cnn)} trainable parameters",
            "model_size_mb": float(model_size_mb(raw_cnn)),
            **common,
            **raw_stats,
        }
    )
    rows.append(
        {
            "model": "2D-CNN",
            "input": "spectrogram",
            "accuracy": "from existing test artifact",
            "macro_f1": "from existing test artifact",
            "capacity": f"{count_trainable_parameters(spec_cnn)} trainable parameters",
            "model_size_mb": float(model_size_mb(spec_cnn)),
            **common,
            **spec_stats,
        }
    )

    context = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cpu_model": cpu_model_name(),
        "dataset_root": "provided_via_cli_or_env",
        "raw_checkpoint": args.raw_checkpoint.name,
        "spectrogram_checkpoint": args.spectrogram_checkpoint.name,
        "method_note": (
            "Model-only latency on one CPU, batch size 1. Test tensors/features were "
            "preloaded; file I/O and representation preprocessing were excluded. Median "
            "and IQR are recommended for the paper."
        ),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "common_cpu_benchmark.csv"
    json_path = args.output_dir / "common_cpu_benchmark.json"
    save_csv(csv_path, rows)
    json_path.write_text(
        json.dumps({"context": context, "rows": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nCommon-CPU benchmark complete.")
    print(f"CPU: {context['cpu_model']}")
    print(f"CSV: {csv_path}")
    print(f"JSON: {json_path}\n")
    print("Recommended paper values: median_ms and iqr_ms (three significant figures).")
    for row in rows:
        print(
            f"{row['model']:>18}: median={float(row['median_ms']):.6g} ms, "
            f"IQR={float(row['iqr_ms']):.6g} ms, p95={float(row['p95_ms']):.6g} ms, "
            f"capacity={row['capacity']}"
        )


if __name__ == "__main__":
    main()

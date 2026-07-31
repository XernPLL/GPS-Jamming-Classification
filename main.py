"""Command line entry point for the GNSS jamming classification pipeline."""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import config
from logger import UnifiedLogger
from model import build_model, count_trainable_parameters
from operation import (
    CLASS_NAMES,
    DISPLAY_CLASS_NAMES,
    GnssJammingDataset,
    build_feature_matrix,
    dataset_summary,
    first_sample_from_dataset,
    load_complex_iq,
    normalize_iq,
    plot_sample_diagnostics,
)
from trainer import (
    benchmark_torch_inference_time,
    evaluate_torch_model,
    model_size_mb,
    plot_confusion_matrix,
    save_json,
    save_results_csv,
    train_classical_models,
    train_torch_model,
)

try:
    import wandb
except Exception:  # pragma: no cover - optional dependency
    wandb = None


def _ensure_results_dir() -> Path:
    results_dir = Path(config["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir


def _now_utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")


def _create_run_id(command: str, mode: str | None = None) -> str:
    prefix = mode if mode else command
    return f"{prefix}_{_now_utc_stamp()}"


def _namespace_to_dict(args) -> dict:
    return {key: value for key, value in vars(args).items() if key != "func"}


def _save_run_metadata(results_dir: Path, run_id: str, command: str, args, extra: dict | None = None) -> Path:
    run_records_dir = results_dir / "run_records"
    run_records_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = run_records_dir / f"{run_id}.json"
    payload = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "args": _namespace_to_dict(args),
        "config": config,
        **(extra or {}),
    }
    save_json(metadata_path, payload)
    return metadata_path


def _append_run_registry(results_dir: Path, row: dict) -> Path:
    registry_path = results_dir / "run_registry.jsonl"
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    with registry_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return registry_path


def _save_versioned_json(results_dir: Path, base_filename: str, payload, run_id: str) -> tuple[Path, Path]:
    base_path = results_dir / base_filename
    unique_path = results_dir / f"{Path(base_filename).stem}_{run_id}.json"
    save_json(base_path, payload)
    save_json(unique_path, payload)
    return base_path, unique_path


def _save_versioned_csv(results_dir: Path, base_filename: str, rows: list[dict], run_id: str) -> tuple[Path, Path]:
    base_path = results_dir / base_filename
    unique_path = results_dir / f"{Path(base_filename).stem}_{run_id}.csv"
    save_results_csv(base_path, rows)
    save_results_csv(unique_path, rows)
    return base_path, unique_path


def _set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_dataset_root(cli_dataset_root: str | None) -> Path:
    if cli_dataset_root:
        return Path(cli_dataset_root).expanduser()
    env_dataset_root = os.getenv("GNSS_DATASET_ROOT")
    if env_dataset_root:
        return Path(env_dataset_root).expanduser()
    return Path(config.get("dataset_root", "dataset")).expanduser()


def _benchmark_context(device: str | torch.device) -> dict:
    device = torch.device(device)
    context = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": str(device),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            context["cuda_name"] = torch.cuda.get_device_name(device)
        except Exception:
            pass
    return context


def _maybe_init_wandb(run_name: str, extra_config: dict | None = None):
    if not config.get("wandb") or wandb is None:
        return None

    wandb.init(
        project=config.get("wandb_project"),
        entity=config.get("wandb_entity"),
        config={**config, **(extra_config or {})},
        name=config.get("run_name") or run_name,
    )
    return wandb


def _save_training_checkpoint(checkpoint_payload: dict, checkpoint_root: Path, mode: str, save_every_n_epochs: int) -> None:
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    epoch = int(checkpoint_payload["epoch"])
    model = checkpoint_payload["model"]
    optimizer = checkpoint_payload["optimizer"]
    scaler = checkpoint_payload["scaler"]
    metrics = checkpoint_payload.get("metrics", {})

    if epoch % max(save_every_n_epochs, 1) == 0:
        epoch_path = checkpoint_root / f"cnn_{mode}_epoch_{epoch}.pth"
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "metrics": metrics,
                "config": config,
            },
            epoch_path,
        )

    if checkpoint_payload.get("is_best", False):
        best_path = checkpoint_root / f"cnn_{mode}_best.pth"
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "metrics": metrics,
                "config": config,
            },
            best_path,
        )


def _make_spectrogram_mosaic(batch: torch.Tensor, max_images: int = 6) -> np.ndarray:
    samples = batch.detach().cpu().numpy()
    samples = samples[: max(max_images, 1)]
    images = []
    for sample in samples:
        image = sample[0]
        image = (image - image.min()) / (image.max() - image.min() + 1e-8)
        image = (image * 255.0).astype(np.uint8)
        images.append(image)
    if not images:
        return np.zeros((64, 64), dtype=np.uint8)
    return np.concatenate(images, axis=1)


def inspect_dataset(args) -> None:
    dataset_root = _resolve_dataset_root(args.dataset_root)
    summary = dataset_summary(dataset_root, config["class_names"])
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.sample_plot:
        iq = first_sample_from_dataset(dataset_root, config["train_split"], args.sample_plot)
        fig, _axes = plot_sample_diagnostics(iq, title=f"{args.sample_plot} diagnostic")
        output_path = _ensure_results_dir() / f"{args.sample_plot}_diagnostic.png"
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        print(f"Saved diagnostic plot to {output_path}")


def export_features(args) -> None:
    results_dir = _ensure_results_dir()
    dataset_root = _resolve_dataset_root(args.dataset_root)
    X_train, y_train, _ = build_feature_matrix(
        dataset_root,
        config["train_split"],
        normalize=config["normalize"],
        mat_key=config["mat_key"],
        class_names=config["class_names"],
        max_samples_per_class=args.max_samples_per_class,
    )
    X_test, y_test, _ = build_feature_matrix(
        dataset_root,
        config["test_split"],
        normalize=config["normalize"],
        mat_key=config["mat_key"],
        class_names=config["class_names"],
        max_samples_per_class=args.max_samples_per_class,
    )

    np.save(results_dir / "X_train.npy", X_train)
    np.save(results_dir / "y_train.npy", y_train)
    np.save(results_dir / "X_test.npy", X_test)
    np.save(results_dir / "y_test.npy", y_test)
    save_json(
        results_dir / "feature_meta.json",
        {
            "class_names": DISPLAY_CLASS_NAMES,
            "feature_dim": int(X_train.shape[1]),
            "train_samples": int(len(y_train)),
            "test_samples": int(len(y_test)),
        },
    )
    print(f"Saved feature matrices to {results_dir}")


def run_baselines(args) -> None:
    results_dir = _ensure_results_dir()
    _set_global_seed(int(config.get("random_state", 42)))
    dataset_root = _resolve_dataset_root(args.dataset_root)
    run_id = _create_run_id("baselines")
    metadata_path = _save_run_metadata(
        results_dir,
        run_id,
        "baselines",
        args,
        extra={"resolved_dataset_root": str(dataset_root)},
    )
    run = _maybe_init_wandb("baselines")
    X_train, y_train, _ = build_feature_matrix(
        dataset_root,
        config["train_split"],
        normalize=config["normalize"],
        mat_key=config["mat_key"],
        class_names=config["class_names"],
        max_samples_per_class=args.max_samples_per_class,
    )
    X_test, y_test, _ = build_feature_matrix(
        dataset_root,
        config["test_split"],
        normalize=config["normalize"],
        mat_key=config["mat_key"],
        class_names=config["class_names"],
        max_samples_per_class=args.max_samples_per_class,
    )

    results, _fitted_models = train_classical_models(
        X_train,
        y_train,
        X_test,
        y_test,
        class_names=DISPLAY_CLASS_NAMES,
        random_state=config["random_state"],
    )
    base_json, unique_json = _save_versioned_json(results_dir, "baseline_results.json", results, run_id)
    base_csv, unique_csv = _save_versioned_csv(results_dir, "baseline_results.csv", results, run_id)
    registry_path = _append_run_registry(
        results_dir,
        {
            "run_id": run_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "command": "baselines",
            "metadata_path": str(metadata_path),
            "latest_json": str(base_json),
            "versioned_json": str(unique_json),
            "latest_csv": str(base_csv),
            "versioned_csv": str(unique_csv),
        },
    )
    if run is not None:
        run.log({f"baseline/{row['model']}": row["accuracy"] for row in results})
        run.finish()
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"Saved baseline outputs to {results_dir}")
    print(f"Run metadata: {metadata_path}")
    print(f"Run registry: {registry_path}")


def run_cnn(args) -> None:
    results_dir = _ensure_results_dir()
    _set_global_seed(int(config.get("random_state", 42)))
    dataset_root = _resolve_dataset_root(args.dataset_root)
    run_id = _create_run_id("train-cnn", args.mode)
    metadata_path = _save_run_metadata(
        results_dir,
        run_id,
        "train-cnn",
        args,
        extra={"cnn_mode": args.mode, "resolved_dataset_root": str(dataset_root)},
    )
    run_name = f"cnn_{args.mode}"
    run = _maybe_init_wandb(run_name, {"cnn_mode": args.mode, "epochs": args.epochs, "batch_size": args.batch_size})
    logger = UnifiedLogger(use_wandb=run is not None, wandb_module=run, print_enabled=bool(config.get("print_enabled", True)))
    dataset_mode = "raw_iq" if args.mode == "raw" else "spectrogram"
    train_dataset = GnssJammingDataset(
        root=dataset_root,
        split=config["train_split"],
        mode=dataset_mode,
        normalize=config["normalize"],
        mat_key=config["mat_key"],
        class_names=config["class_names"],
        max_samples_per_class=args.max_samples_per_class,
    )
    test_dataset = GnssJammingDataset(
        root=dataset_root,
        split=config["test_split"],
        mode=dataset_mode,
        normalize=config["normalize"],
        mat_key=config["mat_key"],
        class_names=config["class_names"],
        max_samples_per_class=args.max_samples_per_class,
    )

    validation_split = float(config.get("validation_split", 0.2))
    validation_split = min(max(validation_split, 0.0), 0.4)
    val_size = int(len(train_dataset) * validation_split)
    train_size = len(train_dataset) - val_size

    if val_size > 0 and train_size > 0:
        split_generator = torch.Generator().manual_seed(int(config.get("random_state", 42)))
        train_dataset, val_dataset = torch.utils.data.random_split(train_dataset, [train_size, val_size], generator=split_generator)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=config["num_workers"])
    else:
        val_loader = None

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=config["num_workers"])
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=config["num_workers"])

    preview_spectrogram_batch = None
    if args.mode == "spectrogram" and bool(config.get("log_spectrogram_examples", True)):
        preview_spectrogram_batch = next(iter(test_loader))[0]

    if args.mode == "raw":
        model = build_model(
            "raw_cnn",
            num_classes=len(config["class_names"]),
            hidden_dim=config["raw_cnn"]["hidden_channels"],
            dropout=config["raw_cnn"]["dropout"],
        )
        learning_rate = config["raw_cnn"]["learning_rate"]
        epochs = args.epochs or config["raw_cnn"]["epochs"]
    else:
        model = build_model(
            "spectrogram_cnn",
            num_classes=len(config["class_names"]),
            hidden_dim=config["spectrogram_cnn"]["hidden_channels"],
            dropout=config["spectrogram_cnn"]["dropout"],
        )
        learning_rate = config["spectrogram_cnn"]["learning_rate"]
        epochs = args.epochs or config["spectrogram_cnn"]["epochs"]

    checkpoint_root = Path(config.get("checkpoint_dir", str(results_dir / "checkpoints"))) / (config.get("run_name") or run_name)
    save_every_n_epochs = int(config.get("save_every_n_epochs", 1))
    test_every_n_epochs = int(config.get("test_every_n_epochs", 0))
    media_every_n_epochs = int(config.get("media_every_n_epochs", 1))
    media_max_images = int(config.get("media_max_images", 6))
    val_every_n_epochs = int(config.get("val_every_n_epochs", 1))

    print(f"Training start | mode={args.mode} | epochs={epochs} | batch_size={args.batch_size} | train_samples={len(train_dataset)} | val_samples={len(val_loader.dataset) if val_loader is not None else 0}")

    def _on_epoch_end(payload: dict) -> None:
        epoch = int(payload["epoch"])
        global_step = int(payload["global_step"])
        model_ref = payload["model"]

        if test_every_n_epochs > 0 and epoch % test_every_n_epochs == 0:
            test_metrics = evaluate_torch_model(model_ref, test_loader, device=args.device)
            logger.step(
                {
                    "Graph": {
                        "test/epoch_accuracy": float(test_metrics["accuracy"]),
                        "test/epoch_macro_f1": float(test_metrics["macro_f1"]),
                        "test/epoch_macro_precision": float(test_metrics["macro_precision"]),
                        "test/epoch_macro_recall": float(test_metrics["macro_recall"]),
                        "test/epoch": epoch,
                    },
                    "Image": {},
                    "Audio": {},
                    "Print": {
                        "test_epoch": epoch,
                        "test_acc": round(float(test_metrics["accuracy"]), 6),
                        "test_f1": round(float(test_metrics["macro_f1"]), 6),
                    },
                },
                step=global_step,
            )

        if (
            args.mode == "spectrogram"
            and preview_spectrogram_batch is not None
            and media_every_n_epochs > 0
            and epoch % media_every_n_epochs == 0
        ):
            mosaic = _make_spectrogram_mosaic(preview_spectrogram_batch, max_images=media_max_images)
            logger.step(
                {
                    "Graph": {},
                    "Image": {"spectrogram_examples": mosaic},
                    "Audio": {},
                    "Print": {},
                },
                step=global_step,
            )

    model, history = train_torch_model(
        model,
        train_loader,
        val_loader=val_loader,
        epochs=epochs,
        lr=learning_rate,
        device=args.device,
        use_amp=config.get("amp", True),
        logger=logger,
        log_every_n_steps=int(config.get("wandb_log_every_n_steps", 25)),
        checkpoint_callback=lambda payload: _save_training_checkpoint(payload, checkpoint_root, args.mode, save_every_n_epochs),
        epoch_end_callback=_on_epoch_end,
        val_every_n_epochs=val_every_n_epochs,
    )
    evaluation = evaluate_torch_model(model, test_loader, device=args.device)
    params = count_trainable_parameters(model)
    sample_batch = next(iter(test_loader))[0]
    inference_batch_time_ms = benchmark_torch_inference_time(model, sample_batch, device=args.device)
    inference_time_ms = float(inference_batch_time_ms / max(int(sample_batch.shape[0]), 1))
    benchmark_context = _benchmark_context(args.device)

    results = {
        "model": "1D-CNN" if args.mode == "raw" else "2D-CNN",
        "input": "raw IQ" if args.mode == "raw" else "spectrogram",
        "accuracy": evaluation["accuracy"],
        "macro_f1": evaluation["macro_f1"],
        "macro_precision": evaluation["macro_precision"],
        "macro_recall": evaluation["macro_recall"],
        "params": params,
        "model_size_mb": model_size_mb(model),
        "inference_time_ms": inference_time_ms,
        "inference_batch_time_ms": float(inference_batch_time_ms),
        "inference_batch_size": int(sample_batch.shape[0]),
        "benchmark_context": benchmark_context,
        "confusion_matrix": evaluation["confusion_matrix"],
        "classification_report": evaluation["classification_report"],
        "history": history,
    }

    base_json, unique_json = _save_versioned_json(results_dir, f"cnn_{args.mode}_results.json", results, run_id)
    base_csv, unique_csv = _save_versioned_csv(results_dir, f"cnn_{args.mode}_results.csv", [results], run_id)
    confusion_path = results_dir / f"cnn_{args.mode}_confusion_matrix.png"
    fig, _ax = plot_confusion_matrix(
        evaluation["confusion_matrix"],
        DISPLAY_CLASS_NAMES,
        title=f"{results['model']} confusion matrix",
        output_path=confusion_path,
    )
    checkpoint_path = results_dir / f"cnn_{args.mode}.pth"
    torch.save({"model_state_dict": model.state_dict(), "config": config, "results": results}, checkpoint_path)
    print(f"Final checkpoint: {checkpoint_path}")
    print(f"Epoch/best checkpoints: {checkpoint_root}")
    if run is not None:
        report = evaluation["classification_report"]
        class_logs = {}
        for class_index, class_name in enumerate(DISPLAY_CLASS_NAMES):
            key = str(class_index)
            if key in report:
                class_logs[f"test/{class_name}/precision"] = float(report[key]["precision"])
                class_logs[f"test/{class_name}/recall"] = float(report[key]["recall"])
                class_logs[f"test/{class_name}/f1"] = float(report[key]["f1-score"])

        run.log({
            f"cnn/{args.mode}/accuracy": results["accuracy"],
            f"cnn/{args.mode}/macro_f1": results["macro_f1"],
            f"cnn/{args.mode}/macro_precision": results["macro_precision"],
            f"cnn/{args.mode}/macro_recall": results["macro_recall"],
            f"cnn/{args.mode}/params": results["params"],
            f"cnn/{args.mode}/inference_time_ms": results["inference_time_ms"],
            f"cnn/{args.mode}/confusion_matrix": wandb.Image(str(confusion_path)),
            **class_logs,
        })
        try:
            import matplotlib.pyplot as plt

            plt.close(fig)
        except Exception:
            pass
        run.finish()
    logger.close()
    registry_path = _append_run_registry(
        results_dir,
        {
            "run_id": run_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "command": "train-cnn",
            "mode": args.mode,
            "metadata_path": str(metadata_path),
            "latest_json": str(base_json),
            "versioned_json": str(unique_json),
            "latest_csv": str(base_csv),
            "versioned_csv": str(unique_csv),
            "checkpoint": str(checkpoint_path),
            "confusion_matrix": str(confusion_path),
        },
    )
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"Saved checkpoint to {checkpoint_path}")
    print(f"Run metadata: {metadata_path}")
    print(f"Run registry: {registry_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GNSS jamming classification pipeline")
    parser.add_argument(
        "--dataset-root",
        default=None,
        help="Dataset root (overrides GNSS_DATASET_ROOT and config.py default).",
    )
    subparsers = parser.add_subparsers(dest="command")

    inspect_parser = subparsers.add_parser("inspect", help="Summarize the dataset and optionally plot one sample")
    inspect_parser.add_argument("--sample-plot", default=None, choices=config["class_names"])
    inspect_parser.set_defaults(func=inspect_dataset)

    features_parser = subparsers.add_parser("export-features", help="Export handcrafted feature matrices")
    features_parser.add_argument("--max-samples-per-class", type=int, default=None)
    features_parser.set_defaults(func=export_features)

    baselines_parser = subparsers.add_parser("baselines", help="Train classical baselines on handcrafted features")
    baselines_parser.add_argument("--max-samples-per-class", type=int, default=None)
    baselines_parser.set_defaults(func=run_baselines)

    cnn_parser = subparsers.add_parser("train-cnn", help="Train a lightweight CNN")
    cnn_parser.add_argument("--mode", choices=["raw", "spectrogram"], default="raw")
    cnn_parser.add_argument("--epochs", type=int, default=None)
    cnn_parser.add_argument("--batch-size", type=int, default=config["batch_size"])
    cnn_parser.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    cnn_parser.add_argument("--max-samples-per-class", type=int, default=None)
    cnn_parser.set_defaults(func=run_cnn)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command is None:
        dataset_cli = ["--dataset-root", args.dataset_root] if args.dataset_root else []
        default_command = config.get("default_command", "train-cnn")
        if default_command == "inspect":
            args = parser.parse_args(dataset_cli + ["inspect"])
        elif default_command == "export-features":
            args = parser.parse_args(dataset_cli + ["export-features"])
        elif default_command == "baselines":
            args = parser.parse_args(dataset_cli + ["baselines"])
        elif default_command == "train-cnn":
            args = parser.parse_args(dataset_cli + [
                "train-cnn",
                "--mode",
                config.get("default_cnn_mode", "raw"),
            ])
        else:
            raise ValueError(f"Unknown default_command in config: {default_command}")

    args.func(args)


if __name__ == "__main__":
    main()

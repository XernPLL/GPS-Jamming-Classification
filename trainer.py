"""Training and evaluation helpers for classical and neural models."""

from __future__ import annotations

import copy
import json
import pickle
import time
from pathlib import Path
from contextlib import nullcontext

import numpy as np
import torch
from torch import nn

from model import count_trainable_parameters


def _unpack_batch(batch):
    if len(batch) == 2:
        inputs, targets = batch
    else:
        inputs, targets = batch[0], batch[1]
    return inputs, targets


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str] | None = None) -> dict:
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score

    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": report,
    }


def model_parameter_count(model) -> int | str:
    if hasattr(model, "named_steps") and getattr(model, "steps", None):
        model = model.steps[-1][1]
    if isinstance(model, nn.Module):
        return count_trainable_parameters(model)
    if hasattr(model, "coefs_"):
        return int(sum(coef.size for coef in model.coefs_) + sum(intercept.size for intercept in model.intercepts_))
    if hasattr(model, "coef_"):
        count = int(model.coef_.size)
        intercept = getattr(model, "intercept_", None)
        if intercept is not None:
            count += int(intercept.size)
        return count
    return "-"


def model_size_mb(model) -> float | str:
    if hasattr(model, "named_steps") and getattr(model, "steps", None):
        model = model.steps[-1][1]
    if isinstance(model, nn.Module):
        total_bytes = 0
        for tensor in model.state_dict().values():
            total_bytes += int(tensor.numel()) * int(tensor.element_size())
        return float(total_bytes / (1024.0 * 1024.0))
    try:
        payload = pickle.dumps(model)
        return float(len(payload) / (1024.0 * 1024.0))
    except Exception:
        return "-"


def train_torch_model(
    model: nn.Module,
    train_loader,
    val_loader=None,
    epochs: int = 20,
    lr: float = 1e-3,
    device: str | torch.device | None = None,
    use_amp: bool | None = None,
    logger=None,
    log_every_n_steps: int = 50,
    checkpoint_callback=None,
    epoch_end_callback=None,
    val_every_n_epochs: int = 1,
):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    amp_enabled = torch.cuda.is_available() if use_amp is None else bool(use_amp) and device.type == "cuda"

    try:
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
    }
    best_state = copy.deepcopy(model.state_dict())
    best_val_accuracy = -1.0
    global_step = 0

    for epoch_index in range(epochs):
        model.train()
        train_losses = []
        train_predictions = []
        train_targets = []

        for step_index, batch in enumerate(train_loader, start=1):
            inputs, targets = _unpack_batch(batch)
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad(set_to_none=True)
            if amp_enabled:
                try:
                    autocast_context = torch.amp.autocast(device_type="cuda", enabled=True)
                except Exception:
                    autocast_context = torch.cuda.amp.autocast(enabled=True)
            else:
                autocast_context = nullcontext()

            with autocast_context:
                logits = model(inputs)
                loss = criterion(logits, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_losses.append(float(loss.item()))
            train_predictions.extend(torch.argmax(logits.detach(), dim=1).cpu().numpy().tolist())
            train_targets.extend(targets.detach().cpu().numpy().tolist())

            global_step += 1
            if global_step % max(log_every_n_steps, 1) == 0:
                step_payload = {
                    "Graph": {
                        "train/step_loss": float(loss.item()),
                        "train/lr": float(optimizer.param_groups[0]["lr"]),
                        "train/global_step": int(global_step),
                    },
                    "Image": {},
                    "Audio": {},
                    "Print": {
                        "epoch": int(epoch_index + 1),
                        "step": int(global_step),
                        "step_in_epoch": int(step_index),
                        "loss": round(float(loss.item()), 6),
                        "lr": f"{optimizer.param_groups[0]['lr']:.6g}",
                    },
                }
                if logger is not None:
                    logger.step(step_payload, step=global_step)
                else:
                    print(step_payload["Print"])

        train_metrics = classification_metrics(np.asarray(train_targets), np.asarray(train_predictions))
        history["train_loss"].append(float(np.mean(train_losses)))
        history["train_accuracy"].append(train_metrics["accuracy"])

        epoch_log = {
            "train/epoch_loss": history["train_loss"][-1],
            "train/epoch_accuracy": train_metrics["accuracy"],
            "train/epoch_macro_f1": train_metrics["macro_f1"],
            "train/epoch": int(epoch_index + 1),
        }

        is_best = False

        should_run_val = (
            val_loader is not None
            and (
                (epoch_index + 1) % max(val_every_n_epochs, 1) == 0
                or (epoch_index + 1) == epochs
            )
        )

        if should_run_val:
            val_metrics = evaluate_torch_model(model, val_loader, device=device)
            history["val_loss"].append(val_metrics["loss"])
            history["val_accuracy"].append(val_metrics["accuracy"])
            epoch_log.update(
                {
                    "val/epoch_loss": val_metrics["loss"],
                    "val/epoch_accuracy": val_metrics["accuracy"],
                    "val/epoch_macro_f1": val_metrics["macro_f1"],
                }
            )
            if val_metrics["accuracy"] > best_val_accuracy:
                best_val_accuracy = val_metrics["accuracy"]
                best_state = copy.deepcopy(model.state_dict())
                is_best = True

        if logger is not None:
            logger.step(
                {
                    "Graph": {
                        **epoch_log,
                        "train/global_step": int(global_step),
                    },
                    "Image": {},
                    "Audio": {},
                    "Print": {
                        "epoch_end": int(epoch_index + 1),
                        "train_loss": round(float(epoch_log["train/epoch_loss"]), 6),
                        "train_acc": round(float(epoch_log["train/epoch_accuracy"]), 6),
                        "train_f1": round(float(epoch_log["train/epoch_macro_f1"]), 6),
                        "val_acc": round(float(epoch_log.get("val/epoch_accuracy", -1.0)), 6),
                        "best_val_acc": round(float(best_val_accuracy), 6) if best_val_accuracy >= 0 else "n/a",
                    },
                },
                step=global_step,
            )
        else:
            print(epoch_log)

        if checkpoint_callback is not None:
            checkpoint_callback(
                {
                    "epoch": int(epoch_index + 1),
                    "global_step": int(global_step),
                    "is_best": bool(is_best),
                    "metrics": epoch_log,
                    "model": model,
                    "optimizer": optimizer,
                    "scaler": scaler,
                }
            )

        if epoch_end_callback is not None:
            epoch_end_callback(
                {
                    "epoch": int(epoch_index + 1),
                    "global_step": int(global_step),
                    "metrics": epoch_log,
                    "model": model,
                }
            )

    if val_loader is not None:
        model.load_state_dict(best_state)
    return model, history


def evaluate_torch_model(model: nn.Module, data_loader, device: str | torch.device | None = None) -> dict:
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(device)
    model.eval()
    criterion = nn.CrossEntropyLoss()

    losses = []
    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for batch in data_loader:
            inputs, targets = _unpack_batch(batch)
            inputs = inputs.to(device)
            targets = targets.to(device)
            logits = model(inputs)
            loss = criterion(logits, targets)
            losses.append(float(loss.item()))
            all_predictions.extend(torch.argmax(logits, dim=1).cpu().numpy().tolist())
            all_targets.extend(targets.cpu().numpy().tolist())

    y_true = np.asarray(all_targets)
    y_pred = np.asarray(all_predictions)
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    return {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": report,
        "predictions": y_pred,
        "targets": y_true,
    }


def benchmark_torch_inference_time(model: nn.Module, sample_batch: torch.Tensor, device: str | torch.device | None = None, repeats: int = 100, warmup: int = 10) -> float:
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(device)
    model.eval()
    sample_batch = sample_batch.to(device)

    with torch.no_grad():
        for _ in range(warmup):
            _ = model(sample_batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(repeats):
            _ = model(sample_batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

    return float((elapsed / max(repeats, 1)) * 1000.0)


def train_classical_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str] | None = None,
    random_state: int = 42,
):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=400,
            random_state=random_state,
            class_weight="balanced_subsample",
            n_jobs=-1,
        ),
        "SVM": make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced")),
        "LogisticRegression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=5000, class_weight="balanced", random_state=random_state),
        ),
        "MLP": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, random_state=random_state),
        ),
    }

    try:
        from xgboost import XGBClassifier  # type: ignore[import-not-found]

        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=random_state,
        )
    except Exception:
        pass

    results = []
    fitted_models = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        start = time.perf_counter()
        predictions = model.predict(X_test)
        elapsed = time.perf_counter() - start

        results.append(
            {
                "model": name,
                "input": "handcrafted",
                "accuracy": float(accuracy_score(y_test, predictions)),
                "macro_f1": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
                "macro_precision": float(precision_score(y_test, predictions, average="macro", zero_division=0)),
                "macro_recall": float(recall_score(y_test, predictions, average="macro", zero_division=0)),
                "params": model_parameter_count(model),
                "model_size_mb": model_size_mb(model),
                "inference_time_ms": float((elapsed / max(len(y_test), 1)) * 1000.0),
                "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
                "classification_report": classification_report(
                    y_test,
                    predictions,
                    target_names=class_names,
                    output_dict=True,
                    zero_division=0,
                ),
            }
        )
        fitted_models[name] = model

    return results, fitted_models


def save_json(path: str | Path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def save_results_csv(path: str | Path, rows: list[dict]) -> None:
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def plot_confusion_matrix(matrix: list[list[int]], class_names: list[str], title: str, output_path: str | Path | None = None):
    import matplotlib.pyplot as plt

    matrix = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(image, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted label",
        ylabel="True label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    threshold = matrix.max() / 2.0 if matrix.size else 0.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, format(matrix[i, j], "d"), ha="center", va="center", color="white" if matrix[i, j] > threshold else "black")

    fig.tight_layout()
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
    return fig, ax

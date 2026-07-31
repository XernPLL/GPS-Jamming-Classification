"""Lightweight classifiers for GNSS jamming recognition."""

from __future__ import annotations

import torch
from torch import nn


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


class HandcraftedMLP(nn.Module):
    def __init__(self, input_dim: int, num_classes: int = 6, hidden_dim: int = 128, dropout: float = 0.25):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class RawIQCNN1D(nn.Module):
    def __init__(self, num_classes: int = 6, hidden_channels: int = 128, dropout: float = 0.2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(64, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


class SpectrogramCNN2D(nn.Module):
    def __init__(self, num_classes: int = 6, hidden_channels: int = 128, dropout: float = 0.2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_model(model_name: str, input_dim: int | None = None, num_classes: int = 6, hidden_dim: int = 128, dropout: float = 0.25) -> nn.Module:
    model_name = model_name.lower()
    if model_name == "mlp":
        if input_dim is None:
            raise ValueError("input_dim is required for MLP")
        return HandcraftedMLP(input_dim=input_dim, num_classes=num_classes, hidden_dim=hidden_dim, dropout=dropout)
    if model_name in {"raw_cnn", "1d_cnn"}:
        return RawIQCNN1D(num_classes=num_classes, hidden_channels=hidden_dim, dropout=dropout)
    if model_name in {"spectrogram_cnn", "2d_cnn"}:
        return SpectrogramCNN2D(num_classes=num_classes, hidden_channels=hidden_dim, dropout=dropout)
    raise ValueError(f"Unknown model_name: {model_name}")


def _smoke_test_model(model: nn.Module, dummy_input: torch.Tensor, model_name: str, num_classes: int) -> None:
    model.eval()
    with torch.no_grad():
        output = model(dummy_input)

    expected_shape = (dummy_input.shape[0], num_classes)
    print(f"[{model_name}] input shape:  {tuple(dummy_input.shape)}")
    print(f"[{model_name}] output shape: {tuple(output.shape)}")
    if tuple(output.shape) != expected_shape:
        raise RuntimeError(f"{model_name} output shape mismatch. Expected {expected_shape}, got {tuple(output.shape)}")
    print(f"[{model_name}] params: {count_trainable_parameters(model)}")
    print()


if __name__ == "__main__":
    torch.manual_seed(42)

    batch_size = 4
    num_classes = 6
    feature_dim = 17
    iq_length = 16368
    spec_h = 256
    spec_w = 256

    mlp = HandcraftedMLP(input_dim=feature_dim, num_classes=num_classes)
    raw_cnn = RawIQCNN1D(num_classes=num_classes)
    spec_cnn = SpectrogramCNN2D(num_classes=num_classes)

    x_mlp = torch.randn(batch_size, feature_dim)
    x_raw = torch.randn(batch_size, 2, iq_length)
    x_spec = torch.randn(batch_size, 1, spec_h, spec_w)

    print("Running model smoke tests on dummy inputs...\n")
    _smoke_test_model(mlp, x_mlp, "HandcraftedMLP", num_classes)
    _smoke_test_model(raw_cnn, x_raw, "RawIQCNN1D", num_classes)
    _smoke_test_model(spec_cnn, x_spec, "SpectrogramCNN2D", num_classes)
    print("All model smoke tests passed.")



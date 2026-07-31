"""Dataset utilities, feature extraction, and plotting helpers for GNSS jamming classification."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import signal
from scipy.io import loadmat
from scipy.stats import kurtosis, skew
from torch.utils.data import Dataset


CLASS_NAMES = ["DME", "NB", "NoJam", "SingleAM", "SingleChirp", "SingleFM"]
DISPLAY_CLASS_NAMES = [
    "DME",
    "narrowband",
    "no jamming",
    "single AM",
    "single chirp",
    "single FM",
]
HANDCRAFTED_FEATURE_NAMES = [
    "mean_abs",
    "std_abs",
    "max_abs",
    "rms_power",
    "peak_to_average_ratio",
    "real_mean",
    "real_std",
    "imag_mean",
    "imag_std",
    "phase_mean",
    "phase_std",
    "spectral_centroid",
    "spectral_bandwidth",
    "spectral_entropy",
    "dominant_frequency_bin",
    "spectral_skewness",
    "spectral_kurtosis",
]


@dataclass(frozen=True)
class SampleRecord:
    path: Path
    label: int
    class_name: str
    split: str


def _resolve_mat_array(mat_dict: dict, mat_key: str) -> np.ndarray:
    if mat_key in mat_dict:
        array = mat_dict[mat_key]
    else:
        candidates = [value for key, value in mat_dict.items() if not key.startswith("__")]
        if not candidates:
            raise KeyError(f"No usable array found in MAT file. Keys: {list(mat_dict.keys())}")
        array = candidates[0]

    array = np.asarray(array).squeeze()
    if not np.iscomplexobj(array):
        array = array.astype(np.complex64)
    return array.astype(np.complex64)


def load_complex_iq(mat_path: str | Path, mat_key: str) -> np.ndarray:
    mat = loadmat(mat_path)
    iq = _resolve_mat_array(mat, mat_key)
    return iq.reshape(-1)


def normalize_iq(iq: np.ndarray, method: str = "rms", eps: float = 1e-8) -> np.ndarray:
    if method is None or method == "none":
        return iq.astype(np.complex64)

    magnitude = np.abs(iq).astype(np.float32)
    if method == "rms":
        scale = float(np.sqrt(np.mean(magnitude ** 2)) + eps)
    elif method == "maxabs":
        scale = float(np.max(magnitude) + eps)
    else:
        raise ValueError(f"Unknown normalization method: {method}")
    return (iq / scale).astype(np.complex64)


def complex_to_channels(iq: np.ndarray) -> np.ndarray:
    stacked = np.stack([iq.real, iq.imag], axis=0)
    return stacked.astype(np.float32)


def iq_to_spectrogram(
    iq: np.ndarray,
    nperseg: int = 256,
    noverlap: int = 192,
    nfft: int = 256,
    log_scale: bool = True,
) -> np.ndarray:
    _, _, stft_matrix = signal.stft(
        iq,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        return_onesided=False,
        boundary=None,
        padded=False,
    )
    stft_matrix = np.fft.fftshift(stft_matrix, axes=0)
    spectrogram = np.abs(stft_matrix).astype(np.float32)
    if log_scale:
        spectrogram = np.log1p(spectrogram)
    spectrogram = spectrogram / (spectrogram.max() + 1e-8)
    return spectrogram.astype(np.float32)


def power_spectral_density(iq: np.ndarray, nfft: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    spectrum = np.fft.fftshift(np.fft.fft(iq, n=nfft))
    frequencies = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0))
    power = np.abs(spectrum) ** 2
    power = power.astype(np.float32)
    return frequencies.astype(np.float32), power


def extract_handcrafted_features(iq: np.ndarray, fft_length: int = 4096) -> np.ndarray:
    iq = iq.astype(np.complex64)
    magnitude = np.abs(iq).astype(np.float32)
    power = magnitude ** 2
    phase = np.angle(iq).astype(np.float32)

    frequencies = np.fft.fftshift(np.fft.fftfreq(fft_length, d=1.0)).astype(np.float32)
    spectrum = np.abs(np.fft.fftshift(np.fft.fft(iq, n=fft_length))) ** 2
    spectrum = spectrum.astype(np.float32)
    spectrum_sum = float(np.sum(spectrum) + 1e-8)
    spectrum_norm = spectrum / spectrum_sum

    centroid = float(np.sum(frequencies * spectrum_norm))
    bandwidth = float(np.sqrt(np.sum(((frequencies - centroid) ** 2) * spectrum_norm)))
    entropy = float(-np.sum(spectrum_norm * np.log(spectrum_norm + 1e-8)))
    dominant_bin = float(frequencies[int(np.argmax(spectrum))])
    spectrum_skewness = float(np.nan_to_num(skew(spectrum, bias=False), nan=0.0))
    spectrum_kurtosis = float(np.nan_to_num(kurtosis(spectrum, bias=False, fisher=False), nan=0.0))

    features = np.array(
        [
            float(np.mean(magnitude)),
            float(np.std(magnitude)),
            float(np.max(magnitude)),
            float(np.mean(power)),
            float(np.max(power) / (np.mean(power) + 1e-8)),
            float(np.mean(iq.real)),
            float(np.std(iq.real)),
            float(np.mean(iq.imag)),
            float(np.std(iq.imag)),
            float(np.mean(phase)),
            float(np.std(phase)),
            centroid,
            bandwidth,
            entropy,
            dominant_bin,
            spectrum_skewness,
            spectrum_kurtosis,
        ],
        dtype=np.float32,
    )
    return features


class GnssJammingDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: str,
        mode: str = "raw_iq",
        normalize: str = "rms",
        mat_key: str = "GNSS_plus_Jammer_awgn",
        class_names: list[str] | None = None,
        return_path: bool = False,
        spectrogram_nperseg: int = 256,
        spectrogram_noverlap: int = 192,
        spectrogram_nfft: int = 256,
        max_samples_per_class: int | None = None,
    ):
        self.root = Path(root)
        self.split = split
        self.mode = mode
        self.normalize = normalize
        self.mat_key = mat_key
        self.class_names = class_names or CLASS_NAMES
        self.return_path = return_path
        self.spectrogram_nperseg = spectrogram_nperseg
        self.spectrogram_noverlap = spectrogram_noverlap
        self.spectrogram_nfft = spectrogram_nfft

        split_root = self.root / split
        if not split_root.exists():
            raise FileNotFoundError(f"Split directory does not exist: {split_root}")

        samples: list[SampleRecord] = []
        for label, class_name in enumerate(self.class_names):
            class_dir = split_root / class_name
            if not class_dir.exists():
                continue
            files = sorted(class_dir.glob("*.mat"))
            if max_samples_per_class is not None:
                files = files[:max_samples_per_class]
            samples.extend(
                SampleRecord(path=file_path, label=label, class_name=class_name, split=split)
                for file_path in files
            )

        if not samples:
            raise RuntimeError(f"No MAT files found under {split_root}")

        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def _load_sample(self, index: int) -> tuple[np.ndarray, int, str]:
        record = self.samples[index]
        iq = load_complex_iq(record.path, self.mat_key)
        iq = normalize_iq(iq, self.normalize)
        return iq, record.label, str(record.path)

    def __getitem__(self, index: int):
        iq, label, path = self._load_sample(index)

        if self.mode == "raw_iq":
            item = torch.from_numpy(complex_to_channels(iq))
        elif self.mode == "spectrogram":
            spec = iq_to_spectrogram(
                iq,
                nperseg=self.spectrogram_nperseg,
                noverlap=self.spectrogram_noverlap,
                nfft=self.spectrogram_nfft,
            )
            item = torch.from_numpy(spec[None, ...])
        else:
            raise ValueError(f"Unsupported mode: {self.mode}")

        target = torch.tensor(label, dtype=torch.long)
        if self.return_path:
            return item, target, path
        return item, target


def dataset_summary(root: str | Path, class_names: list[str] | None = None) -> dict[str, dict[str, int]]:
    class_names = class_names or CLASS_NAMES
    root = Path(root)
    summary: dict[str, dict[str, int]] = {}
    for split in ["Training", "Testing"]:
        split_counts: dict[str, int] = {}
        for class_name in class_names:
            class_dir = root / split / class_name
            split_counts[class_name] = len(list(class_dir.glob("*.mat"))) if class_dir.exists() else 0
        summary[split] = split_counts
    return summary


def build_feature_matrix(
    root: str | Path,
    split: str,
    normalize: str = "rms",
    mat_key: str = "GNSS_plus_Jammer_awgn",
    class_names: list[str] | None = None,
    max_samples_per_class: int | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    dataset = GnssJammingDataset(
        root=root,
        split=split,
        mode="raw_iq",
        normalize=normalize,
        mat_key=mat_key,
        class_names=class_names,
        return_path=True,
        max_samples_per_class=max_samples_per_class,
    )

    features: list[np.ndarray] = []
    labels: list[int] = []
    paths: list[str] = []
    for index in range(len(dataset)):
        iq, label, path = dataset._load_sample(index)
        features.append(extract_handcrafted_features(iq))
        labels.append(label)
        paths.append(path)

    return np.stack(features), np.asarray(labels, dtype=np.int64), paths


def plot_sample_diagnostics(
    iq: np.ndarray,
    title: str | None = None,
    spectrogram_nperseg: int = 256,
    spectrogram_noverlap: int = 192,
    spectrogram_nfft: int = 256,
):
    spectrogram = iq_to_spectrogram(
        iq,
        nperseg=spectrogram_nperseg,
        noverlap=spectrogram_noverlap,
        nfft=spectrogram_nfft,
    )
    frequencies, psd = power_spectral_density(iq, nfft=1024)
    magnitude = np.abs(iq)
    phase = np.angle(iq)

    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    sample_index = np.arange(len(iq))

    axes[0, 0].plot(sample_index, iq.real, linewidth=0.8)
    axes[0, 0].set_title("I(t)")
    axes[0, 1].plot(sample_index, iq.imag, linewidth=0.8, color="tab:orange")
    axes[0, 1].set_title("Q(t)")
    axes[1, 0].plot(sample_index, magnitude, linewidth=0.8, color="tab:green")
    axes[1, 0].set_title("|IQ|")
    axes[1, 1].plot(sample_index, phase, linewidth=0.8, color="tab:red")
    axes[1, 1].set_title("Phase")
    axes[2, 0].plot(frequencies, psd, linewidth=0.8, color="tab:purple")
    axes[2, 0].set_title("PSD")
    axes[2, 1].imshow(spectrogram, aspect="auto", origin="lower", cmap="magma")
    axes[2, 1].set_title("STFT spectrogram")

    for ax in axes.ravel():
        ax.grid(alpha=0.2)

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig, axes


def first_sample_from_dataset(root: str | Path, split: str, class_name: str | None = None) -> np.ndarray:
    root = Path(root) / split
    if class_name is None:
        class_name = CLASS_NAMES[0]
    sample_path = next((root / class_name).glob("*.mat"))
    return load_complex_iq(sample_path, "GNSS_plus_Jammer_awgn")


def count_samples(root: str | Path, class_names: list[str] | None = None) -> dict[str, Counter]:
    class_names = class_names or CLASS_NAMES
    summary = {}
    root = Path(root)
    for split in ["Training", "Testing"]:
        counts = Counter()
        for class_name in class_names:
            counts[class_name] = len(list((root / split / class_name).glob("*.mat")))
        summary[split] = counts
    return summary

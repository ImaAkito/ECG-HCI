from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt


@dataclass(frozen=True)
class WindowConfig:
    window_seconds: float = 30.0
    overlap: float = 0.5
    min_valid_fraction: float = 0.95
    majority_fraction: float = 0.95

    def __post_init__(self) -> None:
        if not np.isfinite(self.window_seconds) or self.window_seconds <= 0:
            raise ValueError("window_seconds must be finite and positive")
        if not 0 <= self.overlap < 1:
            raise ValueError("overlap must be in [0, 1)")
        if not 0 < self.min_valid_fraction <= 1 or not 0 < self.majority_fraction <= 1:
            raise ValueError("Label fractions must be in (0, 1]")


def bandpass_filter(
    signal: np.ndarray,
    fs: int,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    order: int = 4,
) -> np.ndarray:
    """Apply a stable Butterworth bandpass filter to the ECG signal."""
    if signal.ndim != 1:
        raise ValueError("bandpass_filter expects a 1D signal.")
    if fs <= 0 or not np.all(np.isfinite(signal)):
        raise ValueError("Sampling rate must be positive and ECG samples finite")
    nyquist = fs / 2.0
    low = max(lowcut / nyquist, 1e-5)
    high = min(highcut / nyquist, 0.999)
    if not 0.0 < low < high < 1.0:
        raise ValueError(f"Invalid bandpass range: low={lowcut}, high={highcut}, fs={fs}")
    sos = butter(order, [low, high], btype="bandpass", output="sos")
    return sosfiltfilt(sos, signal.astype(np.float64)).astype(np.float32)


def zscore_normalize(signal: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Normalize a signal to zero mean and unit variance."""
    mean = float(np.mean(signal))
    std = float(np.std(signal))
    if std < eps:
        return np.zeros_like(signal, dtype=np.float32)
    return ((signal - mean) / std).astype(np.float32)


def robust_scale(signal: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Median/IQR scaling as a fallback for noisy windows."""
    median = float(np.median(signal))
    q1, q3 = np.percentile(signal, [25, 75])
    iqr = float(q3 - q1)
    if iqr < eps:
        return zscore_normalize(signal, eps=eps)
    return ((signal - median) / iqr).astype(np.float32)


def resample_signal(signal: np.ndarray, original_fs: int, target_fs: int) -> np.ndarray:
    """Resample ECG to a target frequency with polyphase filtering."""
    if original_fs == target_fs:
        return signal.astype(np.float32)
    gcd = int(np.gcd(original_fs, target_fs))
    up = target_fs // gcd
    down = original_fs // gcd
    return resample_poly(signal, up=up, down=down).astype(np.float32)


def prepare_ecg_window(
    signal: np.ndarray,
    original_fs: int,
    target_fs: int | None = None,
    normalize: bool = True,
    robust: bool = False,
) -> np.ndarray:
    """Resample and normalize a window for model input."""
    window = signal.astype(np.float32)
    if target_fs is not None and target_fs != original_fs:
        window = resample_signal(window, original_fs=original_fs, target_fs=target_fs)
    if normalize:
        window = robust_scale(window) if robust else zscore_normalize(window)
    return window.astype(np.float32)


def window_bounds(
    num_samples: int,
    fs: int,
    window_seconds: float,
    overlap: float,
) -> list[tuple[int, int]]:
    """Return inclusive-exclusive sample bounds for sliding windows."""
    if not 0.0 <= overlap < 1.0:
        raise ValueError("overlap must be in [0, 1).")
    window_size = int(round(window_seconds * fs))
    if window_size <= 0:
        raise ValueError("window_seconds results in empty windows.")
    step = max(1, int(round(window_size * (1.0 - overlap))))
    bounds: list[tuple[int, int]] = []
    start = 0
    while start + window_size <= num_samples:
        bounds.append((start, start + window_size))
        start += step
    return bounds


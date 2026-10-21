"""HRV feature extraction utilities for ECG-based stress classification.

The module is intentionally dependency-light so it can run in the current
workspace without additional installs. It prefers `wfdb`-based R-peak
detectors when available and falls back to a SciPy peak detector.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

try:  # Optional dependency, already available in this workspace.
    from wfdb import processing as wfdb_processing
except Exception:  # pragma: no cover - optional path.
    wfdb_processing = None

HRV_FEATURE_NAMES = (
    "mean_rr_ms",
    "mean_hr_bpm",
    "sdnn_ms",
    "rmssd_ms",
    "pnn50",
    "nn50",
    "rr_count",
)


def _to_1d_float_array(signal: Sequence[float] | np.ndarray) -> np.ndarray:
    array = np.asarray(signal, dtype=float)
    if array.ndim == 0:
        return array.reshape(1)
    if array.ndim > 1:
        array = np.squeeze(array)
    if array.ndim != 1:
        raise ValueError(f"Expected a 1D ECG signal, got shape {array.shape}")
    return array


def bandpass_filter_ecg(
    ecg: Sequence[float] | np.ndarray,
    fs: float,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    order: int = 4,
) -> np.ndarray:
    """Band-pass filter the ECG signal.

    The default pass band is wide enough for R-peak detection and follows the
    typical ECG preprocessing range used for HRV analysis.
    """

    signal = _to_1d_float_array(ecg)
    if signal.size == 0:
        return signal.copy()

    nyquist = 0.5 * float(fs)
    low = max(lowcut / nyquist, 1e-5)
    high = min(highcut / nyquist, 0.99999)
    if not 0 < low < high < 1:
        return signal.astype(float, copy=True)

    sos = butter(order, [low, high], btype="bandpass", output="sos")
    try:
        return sosfiltfilt(sos, signal)
    except ValueError:
        # Very short windows can be shorter than the padding requirement.
        return signal.astype(float, copy=True)


def _detect_r_peaks_wfdb(ecg: np.ndarray, fs: float) -> np.ndarray:
    if wfdb_processing is None:
        raise RuntimeError("wfdb.processing is not available")

    detector_candidates = []
    for name in ("xqrs_detect", "gqrs_detect"):
        detector = getattr(wfdb_processing, name, None)
        if detector is not None:
            detector_candidates.append(detector)

    last_error: Exception | None = None
    for detector in detector_candidates:
        try:
            peaks = detector(ecg, fs)
            peaks = np.asarray(peaks, dtype=int)
            if peaks.size:
                return np.unique(peaks)
        except Exception as exc:  # pragma: no cover - optional path.
            last_error = exc
            continue

    if last_error is not None:
        raise last_error
    raise RuntimeError("No wfdb peak detector available")


def _detect_r_peaks_scipy(ecg: np.ndarray, fs: float) -> np.ndarray:
    centered = ecg - np.median(ecg)
    if centered.size < fs or np.std(centered) < 1e-10:
        return np.empty(0, dtype=int)
    # QRS energy suppresses broad P/T waves and is invariant to lead polarity.
    sos = butter(3, [8, min(25, fs * 0.4)], fs=fs, btype="bandpass", output="sos")
    qrs = sosfiltfilt(sos, centered)
    width = max(1, int(0.08 * fs))
    energy = np.convolve(qrs ** 2, np.ones(width) / width, mode="same")
    reference = float(np.percentile(energy, 99))
    if reference < 1e-15:
        return np.empty(0, dtype=int)
    candidates, _ = find_peaks(energy, distance=max(1, int(0.3 * fs)),
                               height=reference * 0.15, prominence=reference * 0.1)
    radius = max(1, int(0.08 * fs))
    refined = []
    for candidate in candidates:
        lo, hi = max(0, candidate - radius), min(len(centered), candidate + radius + 1)
        refined.append(lo + int(np.argmax(np.abs(centered[lo:hi]))))
    return np.unique(np.asarray(refined, dtype=int))


def detect_r_peaks(
    ecg: Sequence[float] | np.ndarray,
    fs: float,
    prefer_wfdb: bool = True,
    apply_filter: bool = True,
) -> np.ndarray:
    """Detect R-peaks in an ECG trace."""

    filtered = bandpass_filter_ecg(ecg, fs) if apply_filter else _to_1d_float_array(ecg)
    if filtered.size == 0:
        return np.asarray([], dtype=int)

    detectors: list = []
    if prefer_wfdb and wfdb_processing is not None:
        detectors.append(_detect_r_peaks_wfdb)
    detectors.append(_detect_r_peaks_scipy)

    last_error: Exception | None = None
    for detector in detectors:
        try:
            peaks = detector(filtered, fs)
            peaks = np.asarray(peaks, dtype=int)
            peaks = peaks[(peaks >= 0) & (peaks < filtered.size)]
            if peaks.size >= 2:
                return np.unique(np.sort(peaks))
        except Exception as exc:  # pragma: no cover - optional path.
            last_error = exc
            continue

    if last_error is not None:
        raise last_error
    return np.asarray([], dtype=int)


def compute_rr_intervals(
    r_peaks: Sequence[int] | np.ndarray,
    fs: float,
    min_rr_seconds: float = 0.3,
    max_rr_seconds: float = 2.0,
    preserve_gaps: bool = False,
) -> np.ndarray:
    """Compute RR intervals in seconds and drop implausible values."""

    peaks = np.asarray(r_peaks, dtype=float)
    if peaks.size < 2:
        return np.asarray([], dtype=float)

    rr_seconds = np.diff(np.sort(peaks)) / float(fs)
    valid = np.isfinite(rr_seconds)
    valid &= rr_seconds >= float(min_rr_seconds)
    valid &= rr_seconds <= float(max_rr_seconds)
    if preserve_gaps:
        return np.where(valid, rr_seconds, np.nan)
    return rr_seconds[valid]


def compute_hrv_features(
    rr_intervals: Sequence[float] | np.ndarray,
) -> dict[str, float]:
    """Derive standard time-domain HRV features from RR intervals.

    Parameters
    ----------
    rr_intervals:
        RR intervals expressed in seconds.
    """

    original_rr = np.asarray(rr_intervals, dtype=float)
    rr = original_rr[np.isfinite(original_rr)]

    if rr.size == 0:
        return {name: np.nan for name in HRV_FEATURE_NAMES}

    mean_rr_seconds = float(np.mean(rr))
    rr_ms = rr * 1000.0
    # Rejected beats split the sequence; do not invent adjacent NN intervals across gaps.
    diff_rr_ms = np.diff(original_rr * 1000)
    diff_rr_ms = diff_rr_ms[np.isfinite(diff_rr_ms)]

    if rr_ms.size > 1:
        sdnn_ms = float(np.std(rr_ms, ddof=1))
    else:
        sdnn_ms = 0.0

    if diff_rr_ms.size > 0:
        rmssd_ms = float(np.sqrt(np.mean(diff_rr_ms**2)))
        nn50 = int(np.sum(np.abs(diff_rr_ms) > 50.0))
        pnn50 = float(nn50 / diff_rr_ms.size * 100.0)
    else:
        rmssd_ms = 0.0
        nn50 = 0
        pnn50 = 0.0

    mean_hr_bpm = float(60.0 / mean_rr_seconds) if mean_rr_seconds > 0 else np.nan

    return {
        "mean_rr_ms": float(mean_rr_seconds * 1000.0),
        "mean_hr_bpm": mean_hr_bpm,
        "sdnn_ms": sdnn_ms,
        "rmssd_ms": rmssd_ms,
        "pnn50": pnn50,
        "nn50": int(nn50),
        "rr_count": int(rr.size),
    }


def extract_hrv_features(
    ecg: Sequence[float] | np.ndarray,
    fs: float,
    prefer_wfdb: bool = True,
    apply_filter: bool = True,
) -> dict[str, float]:
    """Convenience helper that runs the full ECG -> HRV pipeline."""

    r_peaks = detect_r_peaks(ecg, fs=fs, prefer_wfdb=prefer_wfdb, apply_filter=apply_filter)
    rr_intervals = compute_rr_intervals(r_peaks, fs=fs, preserve_gaps=True)
    return compute_hrv_features(rr_intervals)


def batch_extract_hrv_features(
    ecg_windows: Iterable[Sequence[float] | np.ndarray],
    fs: float,
    prefer_wfdb: bool = True,
    apply_filter: bool = True,
) -> list[dict[str, float]]:
    """Extract HRV features for multiple ECG windows."""

    return [
        extract_hrv_features(window, fs=fs, prefer_wfdb=prefer_wfdb, apply_filter=apply_filter)
        for window in ecg_windows
    ]

"""Conservative technical ECG quality checks, not clinical diagnostics."""
from __future__ import annotations

import numpy as np
from scipy.signal import welch

from ecg_hci.hrv import detect_r_peaks
from ecg_hci.preprocessing import bandpass_filter


def assess_ecg_quality(ecg: np.ndarray, fs: int) -> dict:
    x = np.asarray(ecg, dtype=float)
    reasons = []
    if x.ndim != 1 or fs < 100 or len(x) < fs * 5:
        return {"acceptable": False, "reasons": ["invalid_shape_rate_or_duration"]}
    if not np.isfinite(x).all():
        return {"acceptable": False, "reasons": ["nonfinite_samples"]}
    scale = float(np.std(x))
    flat_fraction = float(np.mean(np.abs(np.diff(x)) <= max(scale * 1e-5, 1e-12)))
    if scale <= 1e-8 or flat_fraction > 0.5:
        reasons.append("flatline_or_repeated_samples")
    extremes = float(max(np.mean(x == x.min()), np.mean(x == x.max())))
    if extremes > 0.1:
        reasons.append("possible_clipping")
    frequencies, power = welch(x, fs=fs, nperseg=min(len(x), fs * 4))
    total = float(power[frequencies >= 0.5].sum())
    noise_ratio = float(power[frequencies > 40].sum() / total) if total > 0 else 1.0
    if noise_ratio > 0.6:
        reasons.append("high_frequency_noise")
    peaks = detect_r_peaks(bandpass_filter(x, fs), fs, prefer_wfdb=False, apply_filter=False)
    rr = np.diff(peaks) / fs
    valid = (rr >= 0.3) & (rr <= 2)
    valid_fraction = float(valid.mean()) if len(rr) else 0.0
    if len(rr) < 4 or valid_fraction < 0.8:
        reasons.append("unreliable_r_peaks")
    return {"acceptable": not reasons, "reasons": reasons, "std": scale,
            "flat_fraction": flat_fraction, "saturation_fraction": extremes,
            "high_frequency_ratio": noise_ratio, "r_peak_count": len(peaks),
            "valid_rr_fraction": valid_fraction,
            "heart_rate_bpm": float(60 / np.median(rr[valid])) if valid.any() else None}

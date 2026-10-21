"""Deterministic ECG-shaped fixtures for engineering tests, never efficacy evidence."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def synthetic_ecg(seconds: float, fs: int = 700, *, seed: int = 42, stress: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(round(seconds * fs)) / fs
    signal = 0.015 * rng.normal(size=len(t)) + 0.03 * np.sin(2 * np.pi * 0.2 * t)
    beat = 0.5
    while beat < seconds:
        for offset, amplitude, width in ((-0.18, 0.12, 0.035), (-0.035, -0.15, 0.012),
                                          (0, 1.2, 0.009), (0.025, -0.25, 0.012), (0.25, 0.25, 0.06)):
            lo = max(0, int((beat + offset - width * 5) * fs))
            hi = min(len(t), int((beat + offset + width * 5) * fs) + 1)
            signal[lo:hi] += amplitude * np.exp(-0.5 * ((t[lo:hi] - beat - offset) / width) ** 2)
        beat += (0.63 if stress else 0.88) + rng.normal(0, 0.015 if stress else 0.05)
    return signal.astype(np.float32)


def make_fixture_dataset(output_dir, *, subjects: int = 8, seconds_per_class: int = 90, seed: int = 42) -> Path:
    if subjects < 6 or seconds_per_class < 30:
        raise ValueError("Fixtures require at least 6 subjects and 30 seconds per class")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "provenance.json").exists():
        raise FileExistsError("Refusing to replace an existing dataset")
    for subject in range(2, subjects + 2):
        directory = output / f"S{subject}"
        directory.mkdir(exist_ok=True)
        ecg = np.r_[synthetic_ecg(seconds_per_class, seed=seed + subject),
                    synthetic_ecg(seconds_per_class, seed=seed + subject + 100, stress=True)]
        labels = np.r_[np.ones(seconds_per_class * 700), np.full(seconds_per_class * 700, 2)].astype(np.int16)
        np.savez_compressed(directory / f"S{subject}.npz", ecg=ecg, labels=labels, fs=np.int64(700))
    provenance = {"source": "synthetic", "seed": seed, "purpose": "Engineering tests only; not WESAD or stress validation"}
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return output

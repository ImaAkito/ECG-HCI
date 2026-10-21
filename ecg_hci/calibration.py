"""Binary probability calibration fitted exclusively on held-out subjects."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.metrics import f1_score, log_loss


def binary_probabilities(probabilities: np.ndarray) -> np.ndarray:
    p = np.asarray(probabilities, dtype=float)
    if p.ndim == 1:
        p = np.column_stack((1 - p, p))
    if p.ndim != 2 or p.shape[1] != 2 or not len(p):
        raise ValueError("Expected nonempty binary probabilities with shape (n, 2)")
    if not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1):
        raise ValueError("Probabilities must be finite and in [0, 1]")
    if not np.allclose(p.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Each probability row must sum to one")
    return p


def _labels(y: np.ndarray, n: int) -> np.ndarray:
    y = np.asarray(y)
    if y.ndim != 1 or len(y) != n or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected aligned binary labels")
    return y.astype(int)


@dataclass
class BinaryCalibration:
    temperature: float = 1.0
    threshold: float = 0.5
    fitted: bool = False
    num_calibration_windows: int = 0

    def fit(self, probabilities: np.ndarray, y: np.ndarray) -> "BinaryCalibration":
        p = binary_probabilities(probabilities)
        y = _labels(y, len(p))
        if len(np.unique(y)) != 2:
            raise ValueError("Calibration subjects must contain both classes")
        logits = logit(np.clip(p[:, 1], 1e-7, 1 - 1e-7))

        def objective(log_temperature: float) -> float:
            scores = expit(logits / np.exp(log_temperature))
            return float(log_loss(y, np.column_stack((1 - scores, scores)), labels=[0, 1]))

        result = minimize_scalar(objective, bounds=(-3.0, 3.0), method="bounded")
        if not result.success:
            raise RuntimeError("Probability calibration failed")
        self.temperature = float(np.exp(result.x))
        calibrated = self.transform(p)[:, 1]
        candidates = np.linspace(0.1, 0.9, 81)
        scores = [f1_score(y, calibrated >= t, labels=[0, 1], average="macro", zero_division=0)
                  for t in candidates]
        best = max(range(len(candidates)), key=lambda i: (scores[i], -abs(candidates[i] - 0.5)))
        self.threshold = float(candidates[best])
        self.fitted = True
        self.num_calibration_windows = len(y)
        return self

    def transform(self, probabilities: np.ndarray) -> np.ndarray:
        p = binary_probabilities(probabilities)
        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Invalid calibration temperature")
        stress = expit(logit(np.clip(p[:, 1], 1e-7, 1 - 1e-7)) / self.temperature)
        return np.column_stack((1 - stress, stress))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "BinaryCalibration":
        instance = cls(**payload)
        if not 0 < instance.threshold < 1 or not 0 < instance.temperature < 100:
            raise ValueError("Invalid calibration configuration")
        return instance


def calibration_metrics(y: np.ndarray, probabilities: np.ndarray, bins: int = 10) -> dict:
    p = binary_probabilities(probabilities)
    y = _labels(y, len(p))
    if bins < 1:
        raise ValueError("bins must be positive")
    rows = []
    ece = 0.0
    for i in range(bins):
        lower, upper = i / bins, (i + 1) / bins
        mask = (p[:, 1] >= lower) & ((p[:, 1] < upper) if i < bins - 1 else (p[:, 1] <= upper))
        count = int(mask.sum())
        predicted = float(p[mask, 1].mean()) if count else None
        observed = float(y[mask].mean()) if count else None
        if count:
            ece += count / len(y) * abs(predicted - observed)
        rows.append({"lower": lower, "upper": upper, "count": count,
                     "mean_probability": predicted, "stress_fraction": observed})
    return {"brier_score": float(np.mean((p[:, 1] - y) ** 2)),
            "log_loss": float(log_loss(y, p, labels=[0, 1])), "ece": float(ece), "bins": rows}


def selective_metrics(y: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5,
                      min_confidence: float = 0.65) -> dict:
    p = binary_probabilities(probabilities)
    y = _labels(y, len(p))
    pred = (p[:, 1] >= threshold).astype(int)
    keep = p[np.arange(len(p)), pred] >= min_confidence
    return {"coverage": float(keep.mean()), "accepted_windows": int(keep.sum()),
            "total_windows": len(y), "threshold": threshold, "min_confidence": min_confidence,
            "accuracy": float(np.mean(y[keep] == pred[keep])) if keep.any() else None,
            "f1_macro": float(f1_score(y[keep], pred[keep], labels=[0, 1], average="macro",
                                       zero_division=0)) if keep.any() else None}

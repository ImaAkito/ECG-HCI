"""Versioned, checksummed inference bundles with the training preprocessing contract."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np

from ecg_hci.calibration import BinaryCalibration
from ecg_hci.hrv import HRV_FEATURE_NAMES, extract_hrv_features
from ecg_hci.preprocessing import WindowConfig, bandpass_filter, prepare_ecg_window
from ecg_hci.quality import assess_ecg_quality


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_bundle(output_dir, *, model, model_kind, calibration, window_config,
                  task_mode="binary_stress", target_fs=256, metadata=None) -> Path:
    if task_mode != "binary_stress" or model_kind not in {"cnn", "baseline"}:
        raise ValueError("Bundles currently support binary_stress CNN or baseline models")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / ("weights.pt" if model_kind == "cnn" else "model.pkl")
    if model_kind == "cnn":
        import torch
        torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, model_path)
    else:
        if list(model.classes_) != [0, 1]:
            raise ValueError("Baseline classes must be [0, 1]")
        with model_path.open("wb") as handle:
            pickle.dump(model, handle)
    manifest = {"format_version": 1, "model_kind": model_kind, "model_file": model_path.name,
                "sha256": _digest(model_path), "task_mode": task_mode, "fs": 700,
                "target_fs": int(target_fs), "preprocessing_version": "window_v2",
                "filter": {"lowcut": 0.5, "highcut": 40.0, "order": 4},
                "window_config": asdict(window_config), "calibration": calibration.to_dict(),
                "min_confidence": 0.65, "metadata": metadata or {}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    return output


class ModelBundle:
    def __init__(self, manifest: dict, model):
        self.manifest = manifest
        self.model = model
        self.fs = int(manifest["fs"])
        self.window_config = WindowConfig(**manifest["window_config"])
        self.calibration = BinaryCalibration.from_dict(manifest["calibration"])

    @classmethod
    def load(cls, directory) -> "ModelBundle":
        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest["format_version"] != 1 or manifest["preprocessing_version"] != "window_v2":
            raise ValueError("Unsupported model bundle/preprocessing version")
        filename = manifest["model_file"]
        if Path(filename).name != filename:
            raise ValueError("Model file must be inside the bundle")
        path = directory / filename
        if _digest(path) != manifest["sha256"]:
            raise ValueError("Model checksum mismatch")
        if manifest["model_kind"] == "cnn":
            import torch
            from ecg_hci.neural import ECG1DCNN
            model = ECG1DCNN(num_classes=2)
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            model.eval()
        elif manifest["model_kind"] == "baseline":
            with path.open("rb") as handle:
                model = pickle.load(handle)
        else:
            raise ValueError("Unknown model kind")
        return cls(manifest, model)

    def predict_window(self, raw_window, fs) -> dict:
        raw = np.asarray(raw_window, dtype=np.float32)
        if fs != self.fs or raw.ndim != 1 or len(raw) != round(fs * self.window_config.window_seconds):
            raise ValueError("ECG window shape/rate differs from the model manifest")
        quality = assess_ecg_quality(raw, fs)
        result = {"status": "poor_signal", "stress_probability": None,
                  "predicted_label": None, "confidence": None, "quality": quality,
                  "calibrated": self.calibration.fitted,
                  "data_source": self.manifest.get("metadata", {}).get("data_source", "unknown")}
        if not quality["acceptable"]:
            return result
        filtered = bandpass_filter(raw, fs)
        if self.manifest["model_kind"] == "cnn":
            import torch
            x = prepare_ecg_window(filtered, fs, self.manifest["target_fs"], normalize=True)
            with torch.inference_mode():
                probabilities = torch.softmax(self.model(torch.from_numpy(x[None, None, :])), dim=1).numpy()
        else:
            import pandas as pd
            features = extract_hrv_features(filtered, fs, prefer_wfdb=False, apply_filter=False)
            probabilities = self.model.predict_proba(pd.DataFrame([features], columns=HRV_FEATURE_NAMES))
        p = self.calibration.transform(probabilities)[0]
        label = int(p[1] >= self.calibration.threshold)
        confidence = float(p[label])
        accepted = self.calibration.fitted and confidence >= self.manifest.get("min_confidence", 0.65)
        result.update(status="ok" if accepted else "uncertain", stress_probability=float(p[1]),
                      predicted_label=label if accepted else None, confidence=confidence)
        return result

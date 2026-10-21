"""Controlled corruption experiments; report abstention coverage alongside quality."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ecg_hci.bundle import ModelBundle
from ecg_hci.metrics import compute_classification_metrics, save_json
from ecg_hci.wesad import build_labeled_windows, load_subject_record


def run_robustness(dataset_dir, bundle_dir, subject_ids, output_dir, *, seed=42) -> dict:
    bundle = ModelBundle.load(bundle_dir)
    rng = np.random.default_rng(seed)
    if not subject_ids:
        raise ValueError("Specify held-out test subjects explicitly")
    metadata = bundle.manifest.get("metadata", {})
    fit_subjects = set(metadata.get("train_subjects", [])) | set(metadata.get("val_subjects", [])) | set(metadata.get("calibration_subjects", []))
    if fit_subjects.intersection(subject_ids):
        raise ValueError("Robustness subjects overlap model development subjects")
    rows = {name: {"y": [], "pred": [], "rejections": {}}
            for name in ("clean", "snr_20db", "snr_10db", "flatline")}
    for subject in subject_ids:
        record = load_subject_record(dataset_dir, subject)
        windows = build_labeled_windows(subject, record.labels, record.fs, "binary_stress", bundle.window_config)
        for window in windows:
            raw = record.ecg[window.start:window.end]
            scale = float(np.std(raw))
            for name, payload in rows.items():
                corrupted = raw.copy()
                if name.startswith("snr_"):
                    snr = int(name[4:6])
                    corrupted += rng.normal(0, scale / 10 ** (snr / 20), len(raw))
                elif name == "flatline":
                    corrupted[:] = 0
                result = bundle.predict_window(corrupted, record.fs)
                payload["y"].append(window.label)
                payload["pred"].append(result["predicted_label"])
                status = result["status"]
                payload["rejections"][status] = payload["rejections"].get(status, 0) + 1
    summary = {"seed": seed, "subjects": subject_ids, "bundle": str(bundle_dir), "scenarios": {}}
    for name, payload in rows.items():
        accepted = np.array([p is not None for p in payload["pred"]])
        summary["scenarios"][name] = {
            "total_windows": len(accepted), "coverage": float(accepted.mean()) if len(accepted) else 0,
            "statuses": payload["rejections"],
            "accepted_metrics": compute_classification_metrics(
                np.asarray(payload["y"])[accepted], np.asarray(payload["pred"], dtype=object)[accepted].astype(int),
                labels=[0, 1], target_names=["non_stress", "stress"]) if accepted.any() else None}
    save_json(summary, Path(output_dir) / "robustness.json")
    return summary

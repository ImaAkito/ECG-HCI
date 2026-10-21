from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ecg_hci.preprocessing import WindowConfig, bandpass_filter
from ecg_hci.wesad import collect_windowed_dataset, load_subject_record


@dataclass(frozen=True)
class CnnRunContext:
    dataset_dir: Path
    cnn_dir: Path
    task_mode: str
    target_names: list[str]
    split: dict[str, list[str]]
    window_config: WindowConfig
    target_fs: int
    device: str
    preprocessing_version: str = "record_v1"
    prediction_format: str = "legacy"
    decision_threshold: float = 0.5


def _resolve_cnn_dir(run_dir: str | Path) -> Path:
    run_path = Path(run_dir)
    cnn_summary = run_path / "summary.json"
    nested_summary = run_path / "cnn" / "summary.json"
    if nested_summary.exists():
        return run_path / "cnn"
    if cnn_summary.exists():
        return run_path
    raise FileNotFoundError(f"Could not find CNN summary.json in {run_path}")


def load_cnn_run_context(dataset_dir: str | Path, run_dir: str | Path) -> CnnRunContext:
    dataset_dir = Path(dataset_dir)
    cnn_dir = _resolve_cnn_dir(run_dir)
    summary = json.loads((cnn_dir / "summary.json").read_text(encoding="utf-8"))
    if summary.get("model") == "cnn":
        manifest = json.loads((cnn_dir / "bundle/manifest.json").read_text(encoding="utf-8"))
        fold = json.loads((cnn_dir.parent / "summary.json").read_text(encoding="utf-8"))
        return CnnRunContext(dataset_dir, cnn_dir, "binary_stress", ["non_stress", "stress"],
            {"test": list(fold["split"]["test"])}, WindowConfig(**manifest["window_config"]),
            int(manifest["target_fs"]), "saved predictions", "window_v2", "evaluation_v2",
            float(manifest["calibration"]["threshold"]))
    target_names = list(summary.get("target_names") or summary.get("class_names") or [])
    split = {key: list(value) for key, value in summary["split"].items() if key in {"train", "val", "test"}}
    config = summary["window_config"]
    return CnnRunContext(
        dataset_dir=dataset_dir,
        cnn_dir=cnn_dir,
        task_mode=str(summary["task_mode"]),
        target_names=target_names,
        split=split,
        window_config=WindowConfig(
            window_seconds=float(config["window_seconds"]),
            overlap=float(config["overlap"]),
            min_valid_fraction=float(config["min_valid_fraction"]),
            majority_fraction=float(config["majority_fraction"]),
        ),
        target_fs=int(summary["target_fs"]),
        device=str(summary.get("device", "unknown")),
        preprocessing_version=str(summary.get("preprocessing_version", "record_v1")),
    )


@lru_cache(maxsize=8)
def _cached_split_dataset(
    dataset_dir: str,
    task_mode: str,
    split_subjects_key: tuple[str, ...],
    window_seconds: float,
    overlap: float,
    min_valid_fraction: float,
    majority_fraction: float,
    target_fs: int,
    filter_scope: str,
):
    return collect_windowed_dataset(
        dataset_dir=dataset_dir,
        subject_ids=list(split_subjects_key),
        task_mode=task_mode,
        config=WindowConfig(
            window_seconds=window_seconds,
            overlap=overlap,
            min_valid_fraction=min_valid_fraction,
            majority_fraction=majority_fraction,
        ),
        target_fs=target_fs,
        normalize=True,
        filter_scope=filter_scope,
    )


def load_split_dataset(context: CnnRunContext, split_name: str):
    return _cached_split_dataset(
        str(context.dataset_dir),
        context.task_mode,
        tuple(context.split[split_name]),
        context.window_config.window_seconds,
        context.window_config.overlap,
        context.window_config.min_valid_fraction,
        context.window_config.majority_fraction,
        context.target_fs,
        "window" if context.preprocessing_version == "window_v2" else "record",
    )


def load_prediction_arrays(context: CnnRunContext, split_name: str) -> dict[str, np.ndarray]:
    path = context.cnn_dir / ("predictions.npz" if context.prediction_format == "evaluation_v2"
                              else f"{split_name}_predictions.npz")
    with np.load(path, allow_pickle=True) as data:
        return {key: data[key] for key in data.files}


def build_prediction_table(context: CnnRunContext, split_name: str) -> pd.DataFrame:
    dataset = load_split_dataset(context, split_name)
    predictions = load_prediction_arrays(context, split_name)
    y_true = predictions["y_true"]
    y_pred = predictions["y_pred"]
    y_prob = predictions["y_prob"]
    subjects = predictions["subjects"].astype(str)

    if len(dataset.windows) != len(y_true):
        raise ValueError("Prediction file length does not match reconstructed dataset windows.")
    if not np.array_equal(subjects, dataset.subjects.astype(str)) or not np.array_equal(y_true, dataset.y):
        raise ValueError("Prediction ordering/labels do not match the reconstructed windows")

    records: list[dict[str, Any]] = []
    local_subject_counters: dict[str, int] = {}
    for idx, window in enumerate(dataset.windows):
        subject_id = str(subjects[idx])
        local_index = local_subject_counters.get(subject_id, 0)
        local_subject_counters[subject_id] = local_index + 1

        row = {
            "global_index": idx,
            "subject_id": subject_id,
            "subject_window_index": local_index,
            "start_sample": int(window.start),
            "end_sample": int(window.end),
            "start_sec": float(window.start / dataset.original_fs),
            "end_sec": float(window.end / dataset.original_fs),
            "duration_sec": float((window.end - window.start) / dataset.original_fs),
            "true_label_id": int(y_true[idx]),
            "pred_label_id": int(y_pred[idx]),
            "true_label": context.target_names[int(y_true[idx])],
            "pred_label": context.target_names[int(y_pred[idx])],
            "correct": bool(y_true[idx] == y_pred[idx]),
            "pred_confidence": float(y_prob[idx, int(y_pred[idx])]),
            "accepted": bool(predictions["accepted"][idx]) if "accepted" in predictions else None,
        }
        for class_idx, class_name in enumerate(context.target_names):
            safe_name = class_name.replace(" ", "_")
            row[f"prob_{safe_name}"] = float(y_prob[idx, class_idx])
        records.append(row)

    return pd.DataFrame.from_records(records)


@lru_cache(maxsize=32)
def load_filtered_subject_ecg(dataset_dir: str, subject_id: str) -> np.ndarray:
    record = load_subject_record(dataset_dir, subject_id)
    return bandpass_filter(record.ecg, fs=record.fs)


def get_window_signals(
    context: CnnRunContext,
    split_name: str,
    global_index: int,
) -> dict[str, Any]:
    dataset = load_split_dataset(context, split_name)
    window = dataset.windows[global_index]
    subject_id = str(dataset.subjects[global_index])
    if context.preprocessing_version == "window_v2":
        record = load_subject_record(context.dataset_dir, subject_id)
        raw_filtered = bandpass_filter(record.ecg[window.start:window.end], record.fs)
    else:
        raw_filtered = load_filtered_subject_ecg(str(context.dataset_dir), subject_id)[window.start : window.end]
    model_input = dataset.x[global_index]
    if model_input.ndim > 1:
        model_input = np.squeeze(model_input)
    return {
        "subject_id": subject_id,
        "window": window,
        "raw_filtered": raw_filtered,
        "raw_fs": dataset.original_fs,
        "model_input": np.asarray(model_input),
        "model_fs": dataset.input_fs,
    }


def plot_subject_probabilities(
    frame: pd.DataFrame,
    positive_class_name: str = "stress",
    positive_class_display_name: str | None = None,
    decision_threshold: float = 0.5,
):
    column_name = f"prob_{positive_class_name.replace(' ', '_')}"
    class_name = positive_class_display_name or positive_class_name
    fig, ax = plt.subplots(figsize=(10, 3.8))
    times = frame["start_sec"].to_numpy(dtype=float)
    values = frame[column_name].to_numpy(dtype=float)
    if len(times) > 1:
        nominal_step = float(np.median(np.diff(times)))
        breaks = np.flatnonzero(np.diff(times) > nominal_step * 1.5) + 1
        times = np.insert(times, breaks, np.nan)
        values = np.insert(values, breaks, np.nan)
    ax.plot(times, values, color="#1f77b4", linewidth=1.5)
    ax.axhline(decision_threshold, color="#666666", linestyle="--", linewidth=0.8,
               label=f"Порог {decision_threshold:.2f}")
    incorrect = frame[~frame["correct"]]
    if not incorrect.empty:
        ax.scatter(
            incorrect["start_sec"],
            incorrect[column_name],
            color="#d62728",
            s=30,
            label="ошибки модели",
            zorder=3,
        )
        ax.legend(loc="upper right")
    ax.set_title(f"Предсказанная вероятность класса «{class_name}»")
    ax.set_xlabel("Время начала окна, с")
    ax.set_ylabel("Вероятность")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def plot_window_signals(
    raw_filtered: np.ndarray,
    raw_fs: int,
    model_input: np.ndarray,
    model_fs: int,
    title: str,
):
    raw_time = np.arange(len(raw_filtered)) / raw_fs
    model_time = np.arange(len(model_input)) / model_fs

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=False)
    axes[0].plot(raw_time, raw_filtered, color="#2a6f97", linewidth=0.8)
    axes[0].set_title(f"{title} | Отфильтрованный ECG ({raw_fs} Гц)")
    axes[0].set_xlabel("Время, с")
    axes[0].set_ylabel("Амплитуда")
    axes[0].grid(alpha=0.25)

    axes[1].plot(model_time, model_input, color="#bc4749", linewidth=0.8)
    axes[1].set_title(f"Вход модели ({model_fs} Гц, нормализовано)")
    axes[1].set_xlabel("Время, с")
    axes[1].set_ylabel("Амплитуда")
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    return fig

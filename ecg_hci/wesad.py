from __future__ import annotations

import pickle
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ecg_hci.preprocessing import WindowConfig, bandpass_filter, prepare_ecg_window, window_bounds

CHEST_ECG_FS = 700
IGNORED_PROTOCOL_LABELS = {0, 5, 6, 7}
TASK_LABEL_MAPS = {
    "binary_stress": {1: 0, 2: 1, 3: 0, 4: 0},
    "protocol4": {1: 0, 2: 1, 3: 2, 4: 3},
}
TASK_TARGET_NAMES = {
    "binary_stress": ["non_stress", "stress"],
    "protocol4": ["baseline", "stress", "amusement", "meditation"],
}


@dataclass(frozen=True)
class SubjectRecord:
    subject_id: str
    ecg: np.ndarray
    labels: np.ndarray
    fs: int = CHEST_ECG_FS


@dataclass(frozen=True)
class LabeledWindow:
    subject_id: str
    start: int
    end: int
    label: int
    valid_fraction: float
    majority_fraction: float


@dataclass(frozen=True)
class WindowedDataset:
    x: np.ndarray
    y: np.ndarray
    subjects: np.ndarray
    windows: list[LabeledWindow]
    input_fs: int
    original_fs: int

    def to_summary(self) -> dict[str, object]:
        unique_labels, label_counts = np.unique(self.y, return_counts=True)
        unique_subjects, subject_counts = np.unique(self.subjects, return_counts=True)
        return {
            "num_windows": int(len(self.y)),
            "input_fs": int(self.input_fs),
            "original_fs": int(self.original_fs),
            "labels": {int(label): int(count) for label, count in zip(unique_labels, label_counts)},
            "subjects": {str(subject): int(count) for subject, count in zip(unique_subjects, subject_counts)},
        }


def list_subject_ids(dataset_dir: str | Path) -> list[str]:
    root = Path(dataset_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}. See README for WESAD setup.")
    subject_ids = [path.name for path in root.iterdir()
                   if path.is_dir() and path.name.startswith("S") and path.name[1:].isdigit()
                   and any((path / f"{path.name}{suffix}").is_file() for suffix in (".pkl", ".npz"))]
    if not subject_ids:
        raise ValueError(f"No WESAD S*/S*.pkl recordings found in {root}")
    return sorted(subject_ids, key=lambda item: int(item[1:]))


def subject_pickle_path(dataset_dir: str | Path, subject_id: str) -> Path:
    return Path(dataset_dir) / subject_id / f"{subject_id}.pkl"


def load_subject_record(dataset_dir: str | Path, subject_id: str) -> SubjectRecord:
    compact_path = Path(dataset_dir) / subject_id / f"{subject_id}.npz"
    if compact_path.is_file():
        with np.load(compact_path, allow_pickle=False) as compact:
            ecg = compact["ecg"].astype(np.float32).reshape(-1)
            labels = compact["labels"].astype(np.int16).reshape(-1)
            fs = int(compact["fs"])
        if fs != CHEST_ECG_FS or not len(ecg) or len(ecg) != len(labels):
            raise ValueError(f"Invalid compact WESAD record: {compact_path}")
        return SubjectRecord(subject_id, ecg, labels, fs)
    path = subject_pickle_path(dataset_dir, subject_id)
    with path.open("rb") as handle:
        payload = pickle.load(handle, encoding="latin1")
    ecg = np.asarray(payload["signal"]["chest"]["ECG"]).reshape(-1).astype(np.float32)
    labels = np.asarray(payload["label"]).reshape(-1).astype(np.int16)
    if len(ecg) != len(labels) or not len(ecg):
        raise ValueError(f"ECG/label length mismatch or empty record: {subject_id}")
    return SubjectRecord(subject_id=subject_id, ecg=ecg, labels=labels, fs=CHEST_ECG_FS)


def task_label_mapping(task_mode: str) -> dict[int, int]:
    if task_mode not in TASK_LABEL_MAPS:
        supported = ", ".join(sorted(TASK_LABEL_MAPS))
        raise ValueError(f"Unsupported task_mode={task_mode!r}. Choose one of: {supported}")
    return TASK_LABEL_MAPS[task_mode]


def task_target_names(task_mode: str) -> list[str]:
    if task_mode not in TASK_TARGET_NAMES:
        supported = ", ".join(sorted(TASK_TARGET_NAMES))
        raise ValueError(f"Unsupported task_mode={task_mode!r}. Choose one of: {supported}")
    return list(TASK_TARGET_NAMES[task_mode])


def describe_subject(record: SubjectRecord) -> dict[str, object]:
    unique_labels, counts = np.unique(record.labels, return_counts=True)
    return {
        "subject_id": record.subject_id,
        "num_samples": int(record.ecg.shape[0]),
        "duration_seconds": float(record.ecg.shape[0] / record.fs),
        "sampling_rate_hz": int(record.fs),
        "protocol_label_counts": {int(label): int(count) for label, count in zip(unique_labels, counts)},
    }


def build_labeled_windows(
    subject_id: str,
    labels: np.ndarray,
    fs: int,
    task_mode: str,
    config: WindowConfig,
) -> list[LabeledWindow]:
    mapping = task_label_mapping(task_mode)
    windows: list[LabeledWindow] = []
    for start, end in window_bounds(
        num_samples=len(labels),
        fs=fs,
        window_seconds=config.window_seconds,
        overlap=config.overlap,
    ):
        raw_window_labels = labels[start:end]
        valid_mask = np.isin(raw_window_labels, list(mapping))
        valid_fraction = float(np.mean(valid_mask))
        if valid_fraction < config.min_valid_fraction:
            continue
        mapped = np.fromiter((mapping[int(label)] for label in raw_window_labels[valid_mask]), dtype=np.int64)
        unique, counts = np.unique(mapped, return_counts=True)
        winner_index = int(np.argmax(counts))
        majority = float(counts[winner_index] / counts.sum())
        if majority < config.majority_fraction:
            continue
        windows.append(
            LabeledWindow(
                subject_id=subject_id,
                start=start,
                end=end,
                label=int(unique[winner_index]),
                valid_fraction=valid_fraction,
                majority_fraction=majority,
            )
        )
    return windows


def collect_windowed_dataset(
    dataset_dir: str | Path,
    subject_ids: list[str],
    task_mode: str = "binary_stress",
    config: WindowConfig | None = None,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    target_fs: int | None = 256,
    normalize: bool = True,
    filter_scope: str = "window",
) -> WindowedDataset:
    config = config or WindowConfig()
    x_windows: list[np.ndarray] = []
    y_labels: list[int] = []
    subject_refs: list[str] = []
    kept_windows: list[LabeledWindow] = []
    model_fs = target_fs or CHEST_ECG_FS
    if filter_scope not in {"window", "record"}:
        raise ValueError("filter_scope must be window or record")

    for subject_id in subject_ids:
        record = load_subject_record(dataset_dir, subject_id)
        filtered = (bandpass_filter(record.ecg, fs=record.fs, lowcut=lowcut, highcut=highcut)
                    if filter_scope == "record" else record.ecg)
        windows = build_labeled_windows(subject_id, record.labels, record.fs, task_mode, config)
        for window in windows:
            segment = filtered[window.start : window.end]
            if not np.all(np.isfinite(segment)):
                continue
            if filter_scope == "window":
                segment = bandpass_filter(segment, fs=record.fs, lowcut=lowcut, highcut=highcut)
            prepared = prepare_ecg_window(
                segment,
                original_fs=record.fs,
                target_fs=target_fs,
                normalize=normalize,
                robust=False,
            )
            x_windows.append(prepared)
            y_labels.append(window.label)
            subject_refs.append(subject_id)
            kept_windows.append(window)

    if not x_windows:
        raise RuntimeError("No windows were generated. Try relaxing window filtering thresholds.")

    x = np.stack(x_windows).astype(np.float32)
    y = np.asarray(y_labels, dtype=np.int64)
    subjects = np.asarray(subject_refs, dtype=object)
    return WindowedDataset(
        x=x,
        y=y,
        subjects=subjects,
        windows=kept_windows,
        input_fs=model_fs,
        original_fs=CHEST_ECG_FS,
    )


def export_subject_descriptions(dataset_dir: str | Path) -> list[dict[str, object]]:
    return [describe_subject(load_subject_record(dataset_dir, subject_id)) for subject_id in list_subject_ids(dataset_dir)]


def dataset_protocol_summary(dataset_dir: str | Path) -> dict[str, object]:
    subjects = export_subject_descriptions(dataset_dir)
    total_samples = int(sum(item["num_samples"] for item in subjects))
    total_seconds = float(sum(item["duration_seconds"] for item in subjects))
    return {
        "dataset_dir": str(Path(dataset_dir).resolve()),
        "num_subjects": len(subjects),
        "subjects": subjects,
        "total_samples": total_samples,
        "total_duration_hours": total_seconds / 3600.0,
    }


def window_to_dict(window: LabeledWindow) -> dict[str, object]:
    return asdict(window)

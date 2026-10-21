"""Disk-backed, subject-local ECG cache; legacy pickles must be trusted.

The source-rate ECG is retained without recording-level filtering. Completed
windows alone are filtered, resampled, and cached *without* normalization.
Only one legacy recording is decoded at a time; fold readers use memory maps.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import pickle
import tempfile
from typing import Any, Mapping

import numpy as np

from ecg_hci import hrv, preprocessing, wesad
from ecg_hci.preprocessing import WindowConfig
from ecg_hci.quality import assess_ecg_quality


def _digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _key(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class CachedSubject:
    subject_id: str
    path: Path
    metadata: dict[str, Any]

    @property
    def y(self) -> np.ndarray:
        return np.load(self.path / "y.npy", mmap_mode="r", allow_pickle=False)[:len(self)]

    @property
    def features(self) -> np.ndarray:
        return np.load(self.path / "features.npy", mmap_mode="r", allow_pickle=False)[:len(self)]

    @property
    def x(self) -> np.ndarray:
        return np.load(self.path / "windows.npy", mmap_mode="r", allow_pickle=False)[:len(self)]

    def __len__(self) -> int:
        return int(self.metadata["num_windows"])


class SubjectCache:
    """Content-addressed raw and window caches, safe to reuse across folds.

    ``subject_files`` can contain trusted WESAD-format ``.pkl`` files or
    non-pickled ``.npz`` fixtures with ``ecg``, ``labels`` (protocol labels), and
    an optional scalar ``fs``. Fixture use does not establish dataset identity.
    Feature extraction does not fit an imputer, scaler, or any learned state.
    """

    def __init__(
        self,
        cache_dir: str | Path,
        subject_files: Mapping[str, str | Path],
        *,
        window_config: WindowConfig | None = None,
        target_fs: int = 256,
        prefer_wfdb: bool = False,
        dataset_dir: str | Path | None = None,
    ) -> None:
        self.root = Path(cache_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.sources = {str(s): Path(p).resolve() for s, p in subject_files.items()}
        self.dataset_dir = Path(dataset_dir).resolve() if dataset_dir is not None else None
        self.config = window_config or WindowConfig()
        self.target_fs = int(target_fs)
        if self.target_fs != target_fs or self.target_fs <= 80:
            raise ValueError("target_fs must be an integer above 80 Hz")
        if not np.isfinite(self.config.window_seconds) or self.config.window_seconds <= 0:
            raise ValueError("window_seconds must be positive and finite")
        if not 0 <= self.config.overlap < 1:
            raise ValueError("overlap must be in [0, 1)")
        if not 0 < self.config.min_valid_fraction <= 1 or not 0 < self.config.majority_fraction <= 1:
            raise ValueError("Window label fractions must be in (0, 1]")
        self.prefer_wfdb = bool(prefer_wfdb)
        self._entries: dict[str, CachedSubject] = {}
        self.stats = {"source_loads": 0, "raw_hits": 0, "window_hits": 0, "window_builds": 0}
        self.contract = {
            "schema": 1,
            "task_mode": "binary_stress",
            "window_config": asdict(self.config),
            "target_fs": self.target_fs,
            "filter_scope": "window",
            "lowcut": 0.5,
            "highcut": 40.0,
            "filter_order": 4,
            "normalize": False,
            "prefer_wfdb": self.prefer_wfdb,
            "feature_names": list(hrv.HRV_FEATURE_NAMES),
            "feature_sampling_rate": "source_rate",
            "implementation_sha256": {
                module.__name__: _digest_file(Path(module.__file__))
                for module in (preprocessing, wesad, hrv)
            },
        }

    def _load_source(self, path: Path, subject_id: str) -> tuple[np.ndarray, np.ndarray, int]:
        if self.dataset_dir is not None:
            record = wesad.load_subject_record(self.dataset_dir, subject_id)
            ecg, labels, fs_value = record.ecg, record.labels, record.fs
        elif path.suffix.lower() == ".npz":
            with np.load(path, allow_pickle=False) as payload:
                ecg = np.asarray(payload["ecg"], dtype=np.float32).reshape(-1)
                labels = np.asarray(payload["labels"]).reshape(-1)
                fs_value = payload["fs"].item() if "fs" in payload else wesad.CHEST_ECG_FS
        elif path.suffix.lower() == ".pkl":
            # This is a legacy trusted-input boundary, not a safe upload parser.
            with path.open("rb") as handle:
                payload = pickle.load(handle, encoding="latin1")
            ecg = np.asarray(payload["signal"]["chest"]["ECG"], dtype=np.float32).reshape(-1)
            labels = np.asarray(payload["label"]).reshape(-1)
            fs_value = wesad.CHEST_ECG_FS
        else:
            raise ValueError(f"Unsupported subject file: {path.suffix}")
        fs = int(fs_value)
        if fs != fs_value or fs <= 80:
            raise ValueError("Source fs must be an integer above 80 Hz")
        if len(ecg) != len(labels):
            raise ValueError("ECG and protocol labels must have the same length")
        if not np.all(np.isfinite(labels)) or not np.all(labels == np.floor(labels)):
            raise ValueError("Protocol labels must be finite integers")
        self.stats["source_loads"] += 1
        return ecg, labels.astype(np.int64), fs

    @staticmethod
    def _publish(stage: Path, target: Path) -> None:
        try:
            os.rename(stage, target)
        except OSError:
            # A concurrent writer may have completed this exact content key.
            if not (target / "metadata.json").is_file():
                raise

    def prepare(self, subject_id: str) -> CachedSubject:
        subject_id = str(subject_id)
        if subject_id in self._entries:
            return self._entries[subject_id]
        source = self.sources[subject_id]
        fingerprint = {"sha256": _digest_file(source), "subject_id": subject_id}
        raw_dir = self.root / ("raw_" + _key(fingerprint))
        if not (raw_dir / "metadata.json").exists():
            with tempfile.TemporaryDirectory(prefix="raw_stage_", dir=self.root) as temp:
                stage = Path(temp) / "entry"
                stage.mkdir()
                ecg, labels, fs = self._load_source(source, subject_id)
                np.save(stage / "ecg.npy", ecg, allow_pickle=False)
                np.save(stage / "labels.npy", labels, allow_pickle=False)
                del ecg, labels
                (stage / "metadata.json").write_text(json.dumps({**fingerprint, "fs": fs}), encoding="utf-8")
                self._publish(stage, raw_dir)
        else:
            self.stats["raw_hits"] += 1
        raw_meta = json.loads((raw_dir / "metadata.json").read_text(encoding="utf-8"))
        window_dir = self.root / ("windows_" + _key({**fingerprint, **self.contract}))
        if not (window_dir / "metadata.json").exists():
            self._build_windows(subject_id, raw_dir, window_dir, raw_meta)
            self.stats["window_builds"] += 1
        else:
            self.stats["window_hits"] += 1
        metadata = json.loads((window_dir / "metadata.json").read_text(encoding="utf-8"))
        entry = CachedSubject(subject_id, window_dir, metadata)
        self._entries[subject_id] = entry
        return entry

    def _build_windows(
        self, subject_id: str, raw_dir: Path, target: Path, raw_meta: dict[str, Any]
    ) -> None:
        ecg = np.load(raw_dir / "ecg.npy", mmap_mode="r", allow_pickle=False)
        labels = np.load(raw_dir / "labels.npy", mmap_mode="r", allow_pickle=False)
        fs = raw_meta["fs"]
        candidates = wesad.build_labeled_windows(subject_id, labels, fs, "binary_stress", self.config)
        input_size = int(round(self.config.window_seconds * fs))
        output_size = (input_size * self.target_fs + fs - 1) // fs
        with tempfile.TemporaryDirectory(prefix="window_stage_", dir=self.root) as temp:
            stage = Path(temp) / "entry"
            stage.mkdir()
            capacity = max(1, len(candidates))
            x = np.lib.format.open_memmap(stage / "windows.npy", mode="w+", dtype=np.float32,
                                          shape=(capacity, output_size))
            y = np.lib.format.open_memmap(stage / "y.npy", mode="w+", dtype=np.int64, shape=(capacity,))
            features = np.lib.format.open_memmap(stage / "features.npy", mode="w+", dtype=np.float64,
                                                 shape=(capacity, len(hrv.HRV_FEATURE_NAMES)))
            quality: list[dict[str, Any]] = []
            skipped: dict[str, int] = {"nonfinite": 0, "filter_error": 0}
            count = 0
            for window in candidates:
                segment = ecg[window.start:window.end]
                if not np.all(np.isfinite(segment)):
                    skipped["nonfinite"] += 1
                    continue
                try:
                    filtered = preprocessing.bandpass_filter(segment, fs=fs, lowcut=0.5, highcut=40.0)
                    prepared = preprocessing.prepare_ecg_window(
                        filtered, original_fs=fs, target_fs=self.target_fs, normalize=False)
                except ValueError:
                    skipped["filter_error"] += 1
                    continue
                if len(prepared) != output_size or not np.all(np.isfinite(prepared)):
                    skipped["nonfinite"] += 1
                    continue
                values = hrv.extract_hrv_features(filtered, fs=fs,
                                                  prefer_wfdb=self.prefer_wfdb, apply_filter=False)
                vector = np.asarray([values[name] for name in hrv.HRV_FEATURE_NAMES], dtype=float)
                vector[~np.isfinite(vector)] = np.nan
                x[count], y[count], features[count] = prepared, window.label, vector
                quality.append({**asdict(window), "std": float(np.std(prepared)),
                                "finite_feature_count": int(np.isfinite(vector).sum()),
                                "flat_signal": bool(np.std(prepared) < 1e-8),
                                "signal_quality": assess_ecg_quality(segment, fs)})
                count += 1
            x.flush()
            y.flush()
            features.flush()
            # Close all Windows file mappings before atomically publishing the directory.
            del x, y, features
            metadata = {"subject_id": subject_id, "source_sha256": raw_meta["sha256"],
                        "original_fs": fs, "num_windows": count, "candidate_windows": len(candidates),
                        "skipped_windows": skipped, "quality": quality,
                        "quality_is_clinically_validated": False, "contract": self.contract}
            (stage / "metadata.json").write_text(json.dumps(metadata, allow_nan=False), encoding="utf-8")
            self._publish(stage, target)

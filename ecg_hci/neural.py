"""Raw ECG neural pipeline for WESAD-style window classification.

This module is intentionally dependency-light: it uses only ``numpy`` and
``torch`` so it can run in a minimal environment and be wired into future
data-loading/windowing code without extra package requirements.

The public API covers:

* ``ECGWindowDataset`` for window/label tensors
* ``ECG1DCNN`` for compact raw-ECG classification
* training / evaluation helpers with weighted loss and early stopping
* checkpoint save/load utilities
* simple classification metrics, including macro F1

The code is designed for binary or multiclass problems.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, MutableMapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from ecg_hci.metrics import (
    compute_classification_metrics as compute_full_classification_metrics,
    per_subject_metrics,
    save_json,
)
from ecg_hci.preprocessing import WindowConfig
from ecg_hci.splits import validate_subject_split
from ecg_hci.visualization import (
    build_error_table,
    plot_confusion_matrix,
    plot_history_curves,
    plot_per_subject_metrics,
    save_figure,
)
from ecg_hci.wesad import collect_windowed_dataset, task_target_names

ArrayLike = np.ndarray | torch.Tensor | Sequence[float] | Sequence[Sequence[float]]

__all__ = [
    "ECGWindowDataset",
    "ECG1DCNN",
    "EarlyStopping",
    "classification_metrics",
    "build_class_weights",
    "build_weighted_sampler",
    "make_dataloader",
    "train_one_epoch",
    "evaluate_model",
    "fit_model",
    "predict",
    "save_checkpoint",
    "load_checkpoint",
    "set_seed",
    "run_cnn_experiment",
]


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    """Seed numpy and torch for reproducible experiments."""

    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _to_numpy(array: ArrayLike, *, dtype: np.dtype | None = None) -> np.ndarray:
    if isinstance(array, torch.Tensor):
        out = array.detach().cpu().numpy()
    else:
        out = np.asarray(array)
    if dtype is not None:
        out = out.astype(dtype, copy=False)
    return out


def _ensure_channel_first(windows: np.ndarray) -> np.ndarray:
    """Convert windows to shape ``(n_samples, channels, length)``."""

    if windows.ndim == 2:
        return windows[:, None, :]
    if windows.ndim != 3:
        raise ValueError(
            "windows must have shape (n, length) or (n, channels, length); "
            f"got {windows.shape}"
        )

    # If the second dimension is larger than the last one, assume the layout is
    # (n, length, channels) and transpose to channel-first.
    if windows.shape[1] > windows.shape[2]:
        return np.transpose(windows, (0, 2, 1))
    return windows


def _safe_divide(numer: np.ndarray, denom: np.ndarray) -> np.ndarray:
    out = np.zeros_like(numer, dtype=np.float64)
    mask = denom != 0
    out[mask] = numer[mask] / denom[mask]
    return out


def _confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int
) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true.astype(int), y_pred.astype(int), strict=False):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    return cm


def _classification_report_from_cm(cm: np.ndarray) -> dict[str, Any]:
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    support = cm.sum(axis=1).astype(np.float64)

    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    f1 = _safe_divide(2.0 * precision * recall, precision + recall)

    total = cm.sum().astype(np.float64)
    accuracy = float(tp.sum() / total) if total > 0 else 0.0

    macro = {
        "precision_macro": float(np.mean(precision)) if len(precision) else 0.0,
        "recall_macro": float(np.mean(recall)) if len(recall) else 0.0,
        "f1_macro": float(np.mean(f1)) if len(f1) else 0.0,
    }
    weighted = {
        "precision_weighted": float(np.average(precision, weights=support))
        if support.sum() > 0
        else 0.0,
        "recall_weighted": float(np.average(recall, weights=support))
        if support.sum() > 0
        else 0.0,
        "f1_weighted": float(np.average(f1, weights=support))
        if support.sum() > 0
        else 0.0,
    }

    per_class = []
    for idx in range(len(precision)):
        per_class.append(
            {
                "class": int(idx),
                "support": int(support[idx]),
                "precision": float(precision[idx]),
                "recall": float(recall[idx]),
                "f1": float(f1[idx]),
            }
        )

    return {
        "accuracy": accuracy,
        **macro,
        **weighted,
        "support": int(total),
        "per_class": per_class,
    }


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class ECGWindowDataset(Dataset):
    """Dataset of raw ECG windows and integer labels.

    Parameters
    ----------
    windows:
        Array-like data with shape ``(n_samples, length)`` or
        ``(n_samples, channels, length)``.
    labels:
        Integer class labels with shape ``(n_samples,)``.
    transform:
        Optional callable applied to each window tensor.
    normalize:
        If ``True``, standardize each sample to zero mean and unit variance.
    """

    def __init__(
        self,
        windows: ArrayLike,
        labels: ArrayLike,
        *,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
        normalize: bool = False,
    ) -> None:
        windows_np = _ensure_channel_first(_to_numpy(windows, dtype=np.float32))
        labels_np = _to_numpy(labels, dtype=np.int64).reshape(-1)
        if windows_np.shape[0] != labels_np.shape[0]:
            raise ValueError(
                "windows and labels must contain the same number of samples; "
                f"got {windows_np.shape[0]} and {labels_np.shape[0]}"
            )

        self.windows = windows_np
        self.labels = labels_np
        self.transform = transform
        self.normalize = normalize

    def __len__(self) -> int:
        return self.windows.shape[0]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        window = torch.from_numpy(self.windows[index])
        if self.normalize:
            mean = window.mean(dim=-1, keepdim=True)
            std = window.std(dim=-1, keepdim=True).clamp_min(1e-6)
            window = (window - mean) / std
        if self.transform is not None:
            window = self.transform(window)
        label = torch.tensor(self.labels[index], dtype=torch.long)
        return window, label

    @property
    def num_classes(self) -> int:
        return int(np.max(self.labels)) + 1 if len(self.labels) else 0


class ECGAugmentation:
    """Small signal perturbations applied to training windows only."""

    def __call__(self, window: torch.Tensor) -> torch.Tensor:
        gain = torch.empty(1).uniform_(0.9, 1.1)
        noise = torch.randn_like(window) * torch.empty(1).uniform_(0, 0.025)
        shift = int(torch.randint(-64, 65, (1,)).item())
        return torch.roll(window * gain + noise, shifts=shift, dims=-1)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class ConvBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int,
        stride: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ECG1DCNN(nn.Module):
    """Compact 1D CNN for raw ECG window classification."""

    def __init__(
        self,
        *,
        num_classes: int,
        in_channels: int = 1,
        channels: Sequence[int] = (32, 64, 128),
        kernel_sizes: Sequence[int] = (7, 5, 3),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if len(channels) != len(kernel_sizes):
            raise ValueError("channels and kernel_sizes must have the same length")

        blocks: list[nn.Module] = []
        current = in_channels
        for out_ch, kernel_size in zip(channels, kernel_sizes, strict=False):
            blocks.append(
                ConvBlock(
                    current,
                    out_ch,
                    kernel_size=kernel_size,
                    dropout=dropout,
                )
            )
            current = out_ch

        self.feature_extractor = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(current, max(current // 2, 32)),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(max(current // 2, 32), num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        if x.ndim != 3:
            raise ValueError(f"expected input shape (batch, channels, length); got {x.shape}")
        x = self.feature_extractor(x)
        x = self.pool(x)
        return self.classifier(x)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def classification_metrics(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    num_classes: int | None = None,
) -> dict[str, Any]:
    """Compute accuracy, macro/weighted precision-recall-F1 and confusion matrix."""

    true_np = _to_numpy(y_true, dtype=np.int64).reshape(-1)
    pred_np = _to_numpy(y_pred, dtype=np.int64).reshape(-1)
    if true_np.shape[0] != pred_np.shape[0]:
        raise ValueError("y_true and y_pred must contain the same number of samples")
    if num_classes is None:
        max_true = int(true_np.max()) if true_np.size else -1
        max_pred = int(pred_np.max()) if pred_np.size else -1
        num_classes = max(max_true, max_pred) + 1

    cm = _confusion_matrix(true_np, pred_np, num_classes)
    report = _classification_report_from_cm(cm)
    report["confusion_matrix"] = cm.tolist()
    report["num_classes"] = int(num_classes)
    return report


def build_class_weights(
    labels: ArrayLike,
    *,
    num_classes: int | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build inverse-frequency class weights for ``CrossEntropyLoss``."""

    labels_np = _to_numpy(labels, dtype=np.int64).reshape(-1)
    if num_classes is None:
        num_classes = int(labels_np.max()) + 1 if labels_np.size else 0
    counts = np.bincount(labels_np, minlength=num_classes).astype(np.float32)
    total = counts.sum()
    weights = np.zeros_like(counts, dtype=np.float32)
    nonzero = counts > 0
    weights[nonzero] = total / (num_classes * counts[nonzero])
    tensor = torch.as_tensor(weights, dtype=torch.float32)
    if device is not None:
        tensor = tensor.to(device)
    return tensor


def build_weighted_sampler(labels: ArrayLike) -> WeightedRandomSampler:
    """Create a sampler that upweights minority classes."""

    labels_np = _to_numpy(labels, dtype=np.int64).reshape(-1)
    counts = np.bincount(labels_np)
    sample_weights = np.zeros_like(labels_np, dtype=np.float64)
    for cls, count in enumerate(counts):
        if count > 0:
            sample_weights[labels_np == cls] = 1.0 / count
    weights = torch.as_tensor(sample_weights, dtype=torch.double)
    return WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)


# ---------------------------------------------------------------------------
# DataLoader helpers
# ---------------------------------------------------------------------------


def make_dataloader(
    dataset: Dataset,
    *,
    batch_size: int = 32,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool | None = None,
    weighted_sampler: bool = False,
) -> DataLoader:
    """Build a ``DataLoader`` with optional weighted sampling."""

    sampler = None
    if weighted_sampler:
        labels = getattr(dataset, "labels", None)
        if labels is None:
            raise ValueError("weighted_sampler=True requires the dataset to expose labels")
        sampler = build_weighted_sampler(labels)
        shuffle = False

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )


# ---------------------------------------------------------------------------
# Training / evaluation
# ---------------------------------------------------------------------------


@dataclass
class EarlyStopping:
    """Track the best validation score and stop after patience epochs."""

    patience: int = 10
    min_delta: float = 1e-4
    best_score: float = float("-inf")
    best_epoch: int = -1
    num_bad_epochs: int = 0

    def step(self, score: float, epoch: int) -> bool:
        """Return ``True`` when training should stop."""

        if score > self.best_score + self.min_delta:
            self.best_score = score
            self.best_epoch = epoch
            self.num_bad_epochs = 0
            return False
        self.num_bad_epochs += 1
        return self.num_bad_epochs >= self.patience


def _move_batch_to_device(
    batch: tuple[torch.Tensor, torch.Tensor], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    x, y = batch
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    *,
    device: torch.device | str = "cpu",
    grad_clip: float | None = None,
) -> dict[str, Any]:
    """Train for one epoch and return loss/metrics."""

    device = torch.device(device)
    model.train()
    running_loss = 0.0
    num_samples = 0
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []

    for batch in loader:
        x, y = _move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        batch_size = int(y.shape[0])
        running_loss += float(loss.item()) * batch_size
        num_samples += batch_size
        preds = torch.argmax(logits.detach(), dim=1)
        all_true.append(y.detach().cpu().numpy())
        all_pred.append(preds.cpu().numpy())

    y_true = np.concatenate(all_true) if all_true else np.empty(0, dtype=np.int64)
    y_pred = np.concatenate(all_pred) if all_pred else np.empty(0, dtype=np.int64)
    metrics = classification_metrics(y_true, y_pred)
    metrics["loss"] = running_loss / num_samples if num_samples else 0.0
    return metrics


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    *,
    criterion: nn.Module | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Evaluate a model and return metrics plus raw predictions."""

    device = torch.device(device)
    model.eval()
    running_loss = 0.0
    num_samples = 0
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    all_prob: list[np.ndarray] = []

    for batch in loader:
        x, y = _move_batch_to_device(batch, device)
        logits = model(x)
        if criterion is not None:
            loss = criterion(logits, y)
            running_loss += float(loss.item()) * int(y.shape[0])
            num_samples += int(y.shape[0])
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)
        all_true.append(y.detach().cpu().numpy())
        all_pred.append(preds.cpu().numpy())
        all_prob.append(probs.detach().cpu().numpy())

    y_true = np.concatenate(all_true) if all_true else np.empty(0, dtype=np.int64)
    y_pred = np.concatenate(all_pred) if all_pred else np.empty(0, dtype=np.int64)
    y_prob = np.concatenate(all_prob) if all_prob else np.empty((0, 0), dtype=np.float32)

    metrics = classification_metrics(y_true, y_pred)
    result = {
        "loss": running_loss / num_samples if num_samples else None,
        "metrics": metrics,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }
    return result


def predict(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: torch.device | str = "cpu",
) -> dict[str, np.ndarray]:
    """Return predictions and probabilities without computing loss."""

    result = evaluate_model(model, loader, device=device)
    return {
        "y_true": result["y_true"],
        "y_pred": result["y_pred"],
        "y_prob": result["y_prob"],
    }


def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    epoch: int = 0,
    best_score: float | None = None,
    history: Mapping[str, Any] | None = None,
    meta: Mapping[str, Any] | None = None,
) -> Path:
    """Save a training checkpoint and return the final path."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "epoch": int(epoch),
        "best_score": best_score,
        "history": dict(history) if history is not None else None,
        "meta": dict(meta) if meta is not None else None,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(payload, path)
    return path


def load_checkpoint(
    path: str | Path,
    *,
    model: nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load a checkpoint and optionally restore model / optimizer states."""

    checkpoint = torch.load(Path(path), map_location=map_location, weights_only=True)
    if model is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint


def fit_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    epochs: int = 50,
    device: torch.device | str = "cpu",
    optimizer: torch.optim.Optimizer | None = None,
    criterion: nn.Module | None = None,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    grad_clip: float | None = 1.0,
    patience: int = 10,
    min_delta: float = 1e-4,
    checkpoint_path: str | Path | None = None,
    class_weights: torch.Tensor | None = None,
    scheduler: torch.optim.lr_scheduler._LRScheduler | None = None,
) -> dict[str, Any]:
    """Train with early stopping on validation macro F1.

    Returns a history dictionary with per-epoch metrics and the best epoch info.
    """

    device = torch.device(device)
    model = model.to(device)
    if epochs < 1 or patience < 1 or len(train_loader) == 0 or len(val_loader) == 0:
        raise ValueError("Training requires positive epochs/patience and nonempty loaders")

    if optimizer is None:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if criterion is None:
        if class_weights is not None:
            class_weights = class_weights.to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)

    stopper = EarlyStopping(patience=patience, min_delta=min_delta)
    history: dict[str, list[Any]] = {
        "train_loss": [],
        "val_loss": [],
        "train_metrics": [],
        "val_metrics": [],
    }

    best_path = Path(checkpoint_path) if checkpoint_path is not None else None
    best_state: dict[str, Any] | None = None

    for epoch in range(1, epochs + 1):
        train_result = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device=device,
            grad_clip=grad_clip,
        )
        val_result = evaluate_model(model, val_loader, criterion=criterion, device=device)

        history["train_loss"].append(train_result["loss"])
        history["val_loss"].append(val_result["loss"])
        history["train_metrics"].append(train_result)
        history["val_metrics"].append(val_result["metrics"])

        val_score = float(val_result["metrics"]["f1_macro"])
        print(f"Epoch {epoch}/{epochs}: train loss={train_result['loss']:.4f}, "
              f"val loss={val_result['loss']:.4f}, val macro F1={val_score:.4f}", flush=True)
        if best_state is None or val_score > stopper.best_score + min_delta:
            best_state = {
                "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "best_score": val_score,
                "history": history,
            }
            if best_path is not None:
                save_checkpoint(
                    best_path,
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    best_score=val_score,
                    history=history,
                    meta={"device": str(device)},
                )

        if scheduler is not None:
            scheduler.step()

        if stopper.step(val_score, epoch):
            break

    if best_state is None:
        best_state = {
            "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": 0,
            "best_score": float("-inf"),
            "history": history,
        }

    model.load_state_dict(best_state["model_state_dict"])

    return {
        "model": model,
        "optimizer": optimizer,
        "history": history,
        "best_epoch": best_state["epoch"],
        "best_score": best_state["best_score"],
        "early_stopping": {
            "patience": stopper.patience,
            "min_delta": stopper.min_delta,
        },
        "checkpoint_path": str(best_path) if best_path is not None else None,
    }


def _resolve_device(device: torch.device | str) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _resolve_split_subjects(split: Mapping[str, Any]) -> dict[str, list[str]]:
    validate_subject_split(dict(split))
    return {
        "train": [str(item) for item in split["train"]],
        "val": [str(item) for item in split["val"]],
        "test": [str(item) for item in split["test"]],
    }


def run_cnn_experiment(
    *,
    dataset_dir: str | Path,
    split: Mapping[str, Any],
    task_mode: str = "binary_stress",
    window_config: WindowConfig | None = None,
    output_dir: str | Path,
    seed: int = 42,
    epochs: int = 12,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    target_fs: int = 256,
    patience: int = 4,
    device: torch.device | str = "auto",
) -> dict[str, Any]:
    """Run the end-to-end raw ECG CNN experiment."""

    set_seed(seed)
    device = _resolve_device(device)
    window_config = window_config or WindowConfig()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    split_subjects = _resolve_split_subjects(split)

    split_datasets = {
        split_name: collect_windowed_dataset(
            dataset_dir=dataset_dir,
            subject_ids=subject_ids,
            task_mode=task_mode,
            config=window_config,
            target_fs=target_fs,
            normalize=True,
        )
        for split_name, subject_ids in split_subjects.items()
    }
    labels = sorted(int(item) for item in np.unique(split_datasets["train"].y))
    target_names = task_target_names(task_mode)

    train_dataset = ECGWindowDataset(split_datasets["train"].x, split_datasets["train"].y,
                                     normalize=False, transform=ECGAugmentation())
    ordered_train_dataset = ECGWindowDataset(split_datasets["train"].x, split_datasets["train"].y)
    val_dataset = ECGWindowDataset(split_datasets["val"].x, split_datasets["val"].y, normalize=False)
    test_dataset = ECGWindowDataset(split_datasets["test"].x, split_datasets["test"].y, normalize=False)

    train_loader = make_dataloader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )
    train_eval_loader = make_dataloader(ordered_train_dataset, batch_size=batch_size)
    val_loader = make_dataloader(val_dataset, batch_size=batch_size)
    test_loader = make_dataloader(test_dataset, batch_size=batch_size)

    model = ECG1DCNN(
        num_classes=max(labels) + 1,
        in_channels=train_dataset.windows.shape[1],
    )
    class_weights = build_class_weights(train_dataset.labels, num_classes=max(labels) + 1)
    checkpoint_path = output_dir / "best_model.pt"
    fit_result = fit_model(
        model,
        train_loader,
        val_loader,
        epochs=epochs,
        device=device,
        lr=learning_rate,
        patience=patience,
        checkpoint_path=checkpoint_path,
        class_weights=class_weights,
    )
    trained_model = fit_result["model"]
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    evaluation_payload: dict[str, dict[str, Any]] = {}
    for split_name, loader, dataset in (
        ("train", train_eval_loader, split_datasets["train"]),
        ("val", val_loader, split_datasets["val"]),
        ("test", test_loader, split_datasets["test"]),
    ):
        raw_eval = evaluate_model(trained_model, loader, criterion=criterion, device=device)
        metrics = compute_full_classification_metrics(
            raw_eval["y_true"],
            raw_eval["y_pred"],
            labels=labels,
            target_names=target_names,
        )
        payload = {
            "loss": raw_eval["loss"],
            "metrics": metrics,
            "per_subject": per_subject_metrics(
                raw_eval["y_true"],
                raw_eval["y_pred"],
                dataset.subjects,
            ),
        }
        evaluation_payload[split_name] = payload
        save_json(payload, output_dir / f"{split_name}_metrics.json")
        save_figure(
            plot_confusion_matrix(
                metrics["confusion_matrix"],
                target_names,
                title=f"CNN {split_name}: confusion matrix",
            ),
            plots_dir / f"{split_name}_confusion_matrix.png",
        )
        save_figure(
            plot_per_subject_metrics(
                payload["per_subject"],
                title=f"CNN {split_name}: per-subject macro F1",
                metric_key="f1_macro",
            ),
            plots_dir / f"{split_name}_per_subject_f1.png",
        )
        save_figure(
            plot_per_subject_metrics(
                payload["per_subject"],
                title=f"CNN {split_name}: per-subject accuracy",
                metric_key="accuracy",
            ),
            plots_dir / f"{split_name}_per_subject_accuracy.png",
        )
        np.savez_compressed(
            output_dir / f"{split_name}_predictions.npz",
            y_true=raw_eval["y_true"],
            y_pred=raw_eval["y_pred"],
            y_prob=raw_eval["y_prob"],
            subjects=dataset.subjects.astype(str),
            start_sample=np.asarray([window.start for window in dataset.windows]),
            end_sample=np.asarray([window.end for window in dataset.windows]),
        )
        error_table = build_error_table(
            subjects=dataset.subjects,
            y_true=raw_eval["y_true"],
            y_pred=raw_eval["y_pred"],
            probabilities=raw_eval["y_prob"],
            class_names=target_names,
            start_sec=np.asarray([window.start / dataset.original_fs for window in dataset.windows], dtype=float),
            end_sec=np.asarray([window.end / dataset.original_fs for window in dataset.windows], dtype=float),
        )
        error_table.to_csv(output_dir / f"{split_name}_errors.csv", index=False)

    training_history = fit_result["history"]
    save_json(training_history, output_dir / "training_history.json")
    loss_fig, f1_fig = plot_history_curves(training_history, title_prefix="CNN training")
    save_figure(loss_fig, plots_dir / "training_loss.png")
    save_figure(f1_fig, plots_dir / "training_macro_f1.png")
    summary = {
        "task_mode": task_mode,
        "preprocessing_version": "window_v2",
        "balancing": "class_weight_only",
        "augmentation": "training_only_gain_noise_shift",
        "target_names": target_names,
        "split": split_subjects,
        "window_config": {
            "window_seconds": window_config.window_seconds,
            "overlap": window_config.overlap,
            "min_valid_fraction": window_config.min_valid_fraction,
            "majority_fraction": window_config.majority_fraction,
        },
        "target_fs": target_fs,
        "device": str(device),
        "best_epoch": fit_result["best_epoch"],
        "best_score": fit_result["best_score"],
        "checkpoint_path": str(checkpoint_path),
        "plots_dir": str(plots_dir),
        "window_summaries": {name: dataset.to_summary() for name, dataset in split_datasets.items()},
        "metrics": evaluation_payload,
        "error_tables": {
            split_name: str(output_dir / f"{split_name}_errors.csv")
            for split_name in ("train", "val", "test")
        },
    }
    save_json(summary, output_dir / "summary.json")
    return summary

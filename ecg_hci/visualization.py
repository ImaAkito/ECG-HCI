from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save_figure(fig: plt.Figure, path: str | Path, dpi: int = 160) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return target


def figure_to_png_bytes(fig: plt.Figure, dpi: int = 160) -> bytes:
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight")
    buffer.seek(0)
    return buffer.getvalue()


def plot_confusion_matrix(
    confusion_matrix: list[list[int]] | np.ndarray,
    class_names: list[str],
    title: str,
) -> plt.Figure:
    cm = np.asarray(confusion_matrix, dtype=float)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    image = ax.imshow(cm, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=25, ha="right")
    ax.set_yticklabels(class_names)
    threshold = cm.max() * 0.5 if cm.size else 0.0
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            color = "white" if cm[row, col] > threshold else "black"
            ax.text(col, row, f"{int(cm[row, col])}", ha="center", va="center", color=color, fontsize=10)
    fig.tight_layout()
    return fig


def plot_per_subject_metrics(
    per_subject_rows: list[dict[str, Any]],
    title: str,
    metric_key: str = "f1_macro",
) -> plt.Figure:
    frame = pd.DataFrame(per_subject_rows).sort_values(metric_key, ascending=True)
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.bar(frame["subject_id"], frame[metric_key], color="#2a6f97")
    ax.set_title(title)
    ax.set_xlabel("Subject")
    ax.set_ylabel(metric_key)
    ax.set_ylim(0.0, 1.0)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_model_comparison(
    model_rows: list[dict[str, Any]],
    title: str,
) -> plt.Figure:
    frame = pd.DataFrame(model_rows)
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    x = np.arange(len(frame))
    width = 0.35
    ax.bar(x - width / 2, frame["val_f1_macro"], width=width, label="val macro F1", color="#457b9d")
    ax.bar(x + width / 2, frame["test_f1_macro"], width=width, label="test macro F1", color="#e76f51")
    ax.set_xticks(x)
    ax.set_xticklabels(frame["model_name"], rotation=15, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("macro F1")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_history_curves(history: dict[str, list[Any]], title_prefix: str = "Обучение CNN") -> tuple[plt.Figure, plt.Figure]:
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    train_loss = np.asarray(history["train_loss"], dtype=float)
    val_loss = np.asarray(history["val_loss"], dtype=float)
    train_f1 = np.asarray([row["f1_macro"] for row in history["train_metrics"]], dtype=float)
    val_f1 = np.asarray([row["f1_macro"] for row in history["val_metrics"]], dtype=float)

    fig_loss, ax_loss = plt.subplots(figsize=(8.4, 4.2))
    ax_loss.plot(epochs, train_loss, marker="o", label="train loss", color="#457b9d")
    ax_loss.plot(epochs, val_loss, marker="o", label="val loss", color="#e76f51")
    ax_loss.set_title(f"{title_prefix}: loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(alpha=0.25)
    ax_loss.legend()
    fig_loss.tight_layout()

    fig_f1, ax_f1 = plt.subplots(figsize=(8.4, 4.2))
    ax_f1.plot(epochs, train_f1, marker="o", label="train macro F1", color="#2a9d8f")
    ax_f1.plot(epochs, val_f1, marker="o", label="val macro F1", color="#bc4749")
    ax_f1.set_title(f"{title_prefix}: macro F1")
    ax_f1.set_xlabel("Epoch")
    ax_f1.set_ylabel("macro F1")
    ax_f1.set_ylim(0.0, 1.0)
    ax_f1.grid(alpha=0.25)
    ax_f1.legend()
    fig_f1.tight_layout()

    return fig_loss, fig_f1


def build_error_table(
    *,
    subjects: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray | None = None,
    class_names: list[str] | None = None,
    start_sec: np.ndarray | None = None,
    end_sec: np.ndarray | None = None,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "subject_id": subjects.astype(str),
            "true_label_id": y_true.astype(int),
            "pred_label_id": y_pred.astype(int),
        }
    )
    if class_names is not None:
        frame["true_label"] = [class_names[idx] for idx in frame["true_label_id"]]
        frame["pred_label"] = [class_names[idx] for idx in frame["pred_label_id"]]
    if start_sec is not None:
        frame["start_sec"] = start_sec
    if end_sec is not None:
        frame["end_sec"] = end_sec
    if probabilities is not None and probabilities.ndim == 2:
        for idx in range(probabilities.shape[1]):
            name = class_names[idx] if class_names is not None else f"class_{idx}"
            frame[f"prob_{name.replace(' ', '_')}"] = probabilities[:, idx]
        confidence = probabilities[np.arange(len(probabilities)), y_pred.astype(int)]
        frame["pred_confidence"] = confidence
    frame["correct"] = frame["true_label_id"] == frame["pred_label_id"]
    frame = frame[~frame["correct"]].copy()
    if "pred_confidence" in frame.columns:
        frame = frame.sort_values("pred_confidence", ascending=False)
    return frame.reset_index(drop=True)

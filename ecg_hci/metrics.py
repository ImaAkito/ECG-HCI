from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[int] | None = None,
    target_names: list[str] | None = None,
) -> dict[str, object]:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average=None,
        zero_division=0,
    )
    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average="weighted",
        zero_division=0,
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(weighted_precision),
        "recall_weighted": float(weighted_recall),
        "f1_weighted": float(weighted_f1),
        "precision_macro": float(macro_precision),
        "recall_macro": float(macro_recall),
        "f1_macro": float(macro_f1),
        "per_class": [
            {
                "label": int(label) if labels is not None else index,
                "precision": float(cls_precision),
                "recall": float(cls_recall),
                "f1": float(cls_f1),
                "support": int(cls_support),
            }
            for index, (label, cls_precision, cls_recall, cls_f1, cls_support) in enumerate(
                zip(labels or range(len(precision)), precision, recall, f1, support)
            )
        ],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "classification_report": report,
    }


def per_subject_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    subjects: np.ndarray,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    unique_subjects = sorted({str(subject) for subject in subjects}, key=lambda item: int(item[1:]))
    for subject_id in unique_subjects:
        mask = subjects == subject_id
        rows.append(
            {
                "subject_id": subject_id,
                "num_windows": int(np.sum(mask)),
                "accuracy": float(accuracy_score(y_true[mask], y_pred[mask])),
                "f1_macro": float(f1_score(y_true[mask], y_pred[mask], average="macro", zero_division=0)),
            }
        )
    return rows


def save_json(data: dict[str, object], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2, ensure_ascii=True), encoding="utf-8")


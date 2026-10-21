"""Classical HRV baseline for WESAD-style ECG classification.

The module accepts tabular HRV features produced elsewhere and trains two
classical classifiers:

- Logistic Regression with balanced class weights
- Random Forest with balanced subsampling

It keeps the implementation dependency-light and returns structured artifacts
that can be serialized with standard library `pickle` or `json`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import pickle
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ecg_hci.hrv import HRV_FEATURE_NAMES, batch_extract_hrv_features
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
    plot_model_comparison,
    plot_per_subject_metrics,
    save_figure,
)
from ecg_hci.wesad import CHEST_ECG_FS, collect_windowed_dataset, task_target_names


MetricFn = Callable[[Sequence[Any], Sequence[Any]], dict[str, float]]


@dataclass(slots=True)
class BaselineResult:
    model_name: str
    model: Pipeline
    val_metrics: dict[str, float]
    test_metrics: dict[str, float]
    val_predictions: np.ndarray
    test_predictions: np.ndarray


def _as_dataframe(
    X: pd.DataFrame | np.ndarray | Sequence[Sequence[float]],
    feature_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        frame = X.copy()
    else:
        array = np.asarray(X)
        if array.ndim == 1:
            array = array.reshape(-1, 1)
        if array.ndim != 2:
            raise ValueError(f"Expected a 2D feature matrix, got shape {array.shape}")
        if feature_names is None:
            feature_names = [f"x{i}" for i in range(array.shape[1])]
        frame = pd.DataFrame(array, columns=list(feature_names))

    if feature_names is not None:
        missing = [name for name in feature_names if name not in frame.columns]
        if missing:
            raise ValueError(f"Missing requested feature columns: {missing}")
        frame = frame.loc[:, list(feature_names)]

    return frame


def compute_classification_metrics(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
) -> dict[str, float]:
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    return {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "precision_macro": float(precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)),
    }


def _build_model_pipelines(random_state: int = 42) -> dict[str, Pipeline]:
    logistic = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=random_state,
                    solver="lbfgs",
                ),
            ),
        ]
    )

    forest = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=400,
                    class_weight="balanced_subsample",
                    random_state=random_state,
                    n_jobs=1,
                ),
            ),
        ]
    )

    return {"logistic_regression": logistic, "random_forest": forest}


def fit_and_evaluate_model(
    model_name: str,
    model: Pipeline,
    X_train: pd.DataFrame,
    y_train: Sequence[Any],
    X_val: pd.DataFrame,
    y_val: Sequence[Any],
    X_test: pd.DataFrame,
    y_test: Sequence[Any],
    metric_fn: MetricFn = compute_classification_metrics,
) -> BaselineResult:
    model.fit(X_train, np.asarray(y_train))
    val_predictions = model.predict(X_val)
    test_predictions = model.predict(X_test)
    return BaselineResult(
        model_name=model_name,
        model=model,
        val_metrics=metric_fn(y_val, val_predictions),
        test_metrics=metric_fn(y_test, test_predictions),
        val_predictions=np.asarray(val_predictions),
        test_predictions=np.asarray(test_predictions),
    )


def train_hrv_baseline(
    X_train: pd.DataFrame | np.ndarray | Sequence[Sequence[float]],
    y_train: Sequence[Any],
    X_val: pd.DataFrame | np.ndarray | Sequence[Sequence[float]],
    y_val: Sequence[Any],
    X_test: pd.DataFrame | np.ndarray | Sequence[Sequence[float]],
    y_test: Sequence[Any],
    *,
    feature_names: Sequence[str] | None = HRV_FEATURE_NAMES,
    metric_fn: MetricFn = compute_classification_metrics,
    random_state: int = 42,
    save_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Train and evaluate the classical HRV baseline.

    Parameters
    ----------
    X_train, X_val, X_test:
        Feature matrices as dataframes or array-likes.
    y_train, y_val, y_test:
        Labels for the respective splits.
    feature_names:
        Optional subset/order of columns to use. For numpy arrays this also
        defines the generated feature names.
    metric_fn:
        Callable used to compute validation/test metrics.
    save_dir:
        If provided, artifacts are serialized to this directory.
    """

    X_train_df = _as_dataframe(X_train, feature_names=feature_names)
    X_val_df = _as_dataframe(X_val, feature_names=feature_names)
    X_test_df = _as_dataframe(X_test, feature_names=feature_names)

    pipelines = _build_model_pipelines(random_state=random_state)
    results: dict[str, BaselineResult] = {}
    model_artifacts: dict[str, Pipeline] = {}

    for model_name, pipeline in pipelines.items():
        result = fit_and_evaluate_model(
            model_name,
            pipeline,
            X_train_df,
            y_train,
            X_val_df,
            y_val,
            X_test_df,
            y_test,
            metric_fn=metric_fn,
        )
        results[model_name] = result
        model_artifacts[model_name] = result.model

    best_model_name = max(results, key=lambda name: results[name].val_metrics["f1_macro"])
    best_result = results[best_model_name]

    payload: dict[str, Any] = {
        "feature_names": list(X_train_df.columns),
        "best_model_name": best_model_name,
        "best_model": best_result.model,
        "models": model_artifacts,
        "results": {
            name: {
                "val_metrics": result.val_metrics,
                "test_metrics": result.test_metrics,
                "val_predictions": result.val_predictions,
                "test_predictions": result.test_predictions,
            }
            for name, result in results.items()
        },
    }

    if save_dir is not None:
        output_dir = Path(save_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "baseline_results.pkl").open("wb") as handle:
            pickle.dump(payload, handle)
        with (output_dir / "baseline_results.json").open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "best_model_name": best_model_name,
                    "results": {
                        name: {
                            "val_metrics": result.val_metrics,
                            "test_metrics": result.test_metrics,
                        }
                        for name, result in results.items()
                    },
                },
                handle,
                indent=2,
                ensure_ascii=True,
            )

    return payload


def build_hrv_feature_table(
    dataset_dir: str | Path,
    subject_ids: Sequence[str],
    *,
    task_mode: str = "binary_stress",
    window_config: WindowConfig | None = None,
    prefer_wfdb: bool = False,
) -> pd.DataFrame:
    """Create a subject-aware HRV feature table from WESAD ECG windows."""

    dataset = collect_windowed_dataset(
        dataset_dir=dataset_dir,
        subject_ids=list(subject_ids),
        task_mode=task_mode,
        config=window_config,
        target_fs=None,
        normalize=False,
    )
    feature_rows = batch_extract_hrv_features(
        dataset.x,
        fs=dataset.input_fs,
        prefer_wfdb=prefer_wfdb,
        apply_filter=False,
    )
    frame = pd.DataFrame(feature_rows)
    frame["label"] = dataset.y.astype(int)
    frame["subject_id"] = dataset.subjects.astype(str)
    frame["window_start"] = [window.start for window in dataset.windows]
    frame["window_end"] = [window.end for window in dataset.windows]
    return frame


def _split_subject_lists(split: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    validate_subject_split(split)
    train_subjects = list(split["train"])
    val_subjects = list(split["val"])
    test_subjects = list(split["test"])
    return train_subjects, val_subjects, test_subjects


def _evaluate_split_predictions(
    frame: pd.DataFrame,
    predictions: np.ndarray,
    *,
    labels: list[int],
    target_names: list[str],
) -> dict[str, Any]:
    y_true = frame["label"].to_numpy()
    y_pred = np.asarray(predictions)
    return {
        "metrics": compute_full_classification_metrics(
            y_true,
            y_pred,
            labels=labels,
            target_names=target_names,
        ),
        "per_subject": per_subject_metrics(
            y_true,
            y_pred,
            frame["subject_id"].to_numpy(),
        ),
    }


def run_baseline_experiment(
    dataset_dir: str | Path,
    split: dict[str, Any],
    *,
    task_mode: str = "binary_stress",
    window_config: WindowConfig | None = None,
    output_dir: str | Path,
    seed: int = 42,
    prefer_wfdb: bool = False,
) -> dict[str, Any]:
    """Run the end-to-end HRV baseline experiment and persist artifacts."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    train_subjects, val_subjects, test_subjects = _split_subject_lists(split)

    train_df = build_hrv_feature_table(
        dataset_dir,
        train_subjects,
        task_mode=task_mode,
        window_config=window_config,
        prefer_wfdb=prefer_wfdb,
    )
    val_df = build_hrv_feature_table(
        dataset_dir,
        val_subjects,
        task_mode=task_mode,
        window_config=window_config,
        prefer_wfdb=prefer_wfdb,
    )
    test_df = build_hrv_feature_table(
        dataset_dir,
        test_subjects,
        task_mode=task_mode,
        window_config=window_config,
        prefer_wfdb=prefer_wfdb,
    )

    train_df.to_csv(output_dir / "train_features.csv", index=False)
    val_df.to_csv(output_dir / "val_features.csv", index=False)
    test_df.to_csv(output_dir / "test_features.csv", index=False)

    feature_names = [name for name in HRV_FEATURE_NAMES if name in train_df.columns]
    baseline_payload = train_hrv_baseline(
        train_df[feature_names],
        train_df["label"],
        val_df[feature_names],
        val_df["label"],
        test_df[feature_names],
        test_df["label"],
        feature_names=feature_names,
        random_state=seed,
        save_dir=output_dir,
    )

    best_model_name = baseline_payload["best_model_name"]
    best_model = baseline_payload["best_model"]
    label_ids = list(range(len(task_target_names(task_mode))))
    class_names = task_target_names(task_mode)

    val_predictions = best_model.predict(val_df[feature_names])
    test_predictions = best_model.predict(test_df[feature_names])

    val_metrics = compute_full_classification_metrics(
        val_df["label"].to_numpy(),
        np.asarray(val_predictions),
        labels=label_ids,
        target_names=class_names,
    )
    test_metrics = compute_full_classification_metrics(
        test_df["label"].to_numpy(),
        np.asarray(test_predictions),
        labels=label_ids,
        target_names=class_names,
    )
    train_predictions = best_model.predict(train_df[feature_names])
    train_probabilities = best_model.predict_proba(train_df[feature_names]) if hasattr(best_model, "predict_proba") else None
    val_probabilities = best_model.predict_proba(val_df[feature_names]) if hasattr(best_model, "predict_proba") else None
    test_probabilities = best_model.predict_proba(test_df[feature_names]) if hasattr(best_model, "predict_proba") else None

    np.savez(
        output_dir / "predictions.npz",
        train_true=train_df["label"].to_numpy(),
        train_pred=np.asarray(train_predictions),
        train_prob=np.asarray(train_probabilities) if train_probabilities is not None else np.empty((0, 0)),
        val_true=val_df["label"].to_numpy(),
        val_pred=np.asarray(val_predictions),
        val_prob=np.asarray(val_probabilities) if val_probabilities is not None else np.empty((0, 0)),
        test_true=test_df["label"].to_numpy(),
        test_pred=np.asarray(test_predictions),
        test_prob=np.asarray(test_probabilities) if test_probabilities is not None else np.empty((0, 0)),
    )

    split_metrics = {
        "train": _evaluate_split_predictions(
            train_df,
            np.asarray(train_predictions),
            labels=label_ids,
            target_names=class_names,
        ),
        "val": _evaluate_split_predictions(
            val_df,
            np.asarray(val_predictions),
            labels=label_ids,
            target_names=class_names,
        ),
        "test": _evaluate_split_predictions(
            test_df,
            np.asarray(test_predictions),
            labels=label_ids,
            target_names=class_names,
        ),
    }
    for split_name, payload in split_metrics.items():
        save_json(payload, output_dir / f"{split_name}_metrics.json")
        save_figure(
            plot_confusion_matrix(
                payload["metrics"]["confusion_matrix"],
                class_names,
                title=f"Baseline {split_name}: confusion matrix",
            ),
            plots_dir / f"{split_name}_confusion_matrix.png",
        )
        save_figure(
            plot_per_subject_metrics(
                payload["per_subject"],
                title=f"Baseline {split_name}: per-subject macro F1",
                metric_key="f1_macro",
            ),
            plots_dir / f"{split_name}_per_subject_f1.png",
        )
        save_figure(
            plot_per_subject_metrics(
                payload["per_subject"],
                title=f"Baseline {split_name}: per-subject accuracy",
                metric_key="accuracy",
            ),
            plots_dir / f"{split_name}_per_subject_accuracy.png",
        )

    comparison_rows = [
        {
            "model_name": model_name,
            "val_f1_macro": model_result["val_metrics"]["f1_macro"],
            "test_f1_macro": model_result["test_metrics"]["f1_macro"],
        }
        for model_name, model_result in baseline_payload["results"].items()
    ]
    save_figure(
        plot_model_comparison(comparison_rows, title="Baseline model comparison"),
        plots_dir / "model_comparison.png",
    )

    train_errors = build_error_table(
        subjects=train_df["subject_id"].to_numpy(),
        y_true=train_df["label"].to_numpy(),
        y_pred=np.asarray(train_predictions),
        probabilities=np.asarray(train_probabilities) if train_probabilities is not None else None,
        class_names=class_names,
        start_sec=train_df["window_start"].to_numpy() / CHEST_ECG_FS,
        end_sec=train_df["window_end"].to_numpy() / CHEST_ECG_FS,
    )
    val_errors = build_error_table(
        subjects=val_df["subject_id"].to_numpy(),
        y_true=val_df["label"].to_numpy(),
        y_pred=np.asarray(val_predictions),
        probabilities=np.asarray(val_probabilities) if val_probabilities is not None else None,
        class_names=class_names,
        start_sec=val_df["window_start"].to_numpy() / CHEST_ECG_FS,
        end_sec=val_df["window_end"].to_numpy() / CHEST_ECG_FS,
    )
    test_errors = build_error_table(
        subjects=test_df["subject_id"].to_numpy(),
        y_true=test_df["label"].to_numpy(),
        y_pred=np.asarray(test_predictions),
        probabilities=np.asarray(test_probabilities) if test_probabilities is not None else None,
        class_names=class_names,
        start_sec=test_df["window_start"].to_numpy() / CHEST_ECG_FS,
        end_sec=test_df["window_end"].to_numpy() / CHEST_ECG_FS,
    )
    train_errors.to_csv(output_dir / "train_errors.csv", index=False)
    val_errors.to_csv(output_dir / "val_errors.csv", index=False)
    test_errors.to_csv(output_dir / "test_errors.csv", index=False)

    summary = {
        "task_mode": task_mode,
        "class_names": class_names,
        "best_model": best_model_name,
        "feature_names": feature_names,
        "splits": {
            "train_subjects": train_subjects,
            "val_subjects": val_subjects,
            "test_subjects": test_subjects,
        },
        "num_windows": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "models": {
            model_name: {
                "val_metrics": model_result["val_metrics"],
                "test_metrics": model_result["test_metrics"],
            }
            for model_name, model_result in baseline_payload["results"].items()
        },
        "plots_dir": str(plots_dir),
        "best_model_metrics": split_metrics,
        "quick_metrics": {
            "val": val_metrics,
            "test": test_metrics,
        },
        "error_tables": {
            "train": str(output_dir / "train_errors.csv"),
            "val": str(output_dir / "val_errors.csv"),
            "test": str(output_dir / "test_errors.csv"),
        },
    }
    save_json(summary, output_dir / "baseline_summary.json")
    save_json(summary, output_dir / "summary.json")
    return summary

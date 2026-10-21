"""Reproducible, subject-disjoint model selection, calibration and outer evaluation."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ecg_hci.bundle import export_bundle
from ecg_hci.cache import SubjectCache
from ecg_hci.calibration import BinaryCalibration, calibration_metrics, selective_metrics
from ecg_hci.environment import environment_manifest
from ecg_hci.hrv import HRV_FEATURE_NAMES
from ecg_hci.metrics import compute_classification_metrics, save_json
from ecg_hci.preprocessing import WindowConfig
from ecg_hci.splits import validate_subject_split
from ecg_hci.wesad import list_subject_ids


def evaluation_splits(subjects, protocol="loso", seeds=(42, 43, 44)) -> list[dict]:
    subjects = list(subjects)
    if len(subjects) < 6 or len(set(subjects)) != len(subjects):
        raise ValueError("Evaluation needs at least six unique subjects")
    if protocol not in {"loso", "repeated_holdout"} or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Choose loso or repeated_holdout and unique nonempty seeds")
    folds = []
    for seed in seeds:
        tests = [[s] for s in subjects] if protocol == "loso" else [None]
        for outer in tests:
            shuffled = [s for s in subjects if outer is None or s not in outer]
            np.random.default_rng(seed).shuffle(shuffled)
            test = outer or shuffled[:max(1, round(len(subjects) * 0.2))]
            development = [s for s in shuffled if s not in test]
            size = max(1, round(len(subjects) * 0.13))
            split = {"test": test, "val": development[:size],
                     "calibration": development[size:2 * size], "train": development[2 * size:]}
            validate_subject_split(split)
            folds.append({"seed": int(seed), "id": f"{protocol}_s{seed}_{'-'.join(test)}", "split": split})
    return folds


def subject_bootstrap(rows, *, seed=42, draws=2000) -> dict:
    """Resample subjects, averaging seeds within each subject before resampling."""
    frame = pd.DataFrame(rows)
    if frame.empty:
        return {"mean": None, "ci95": None, "subjects": 0}
    values = frame.groupby("subject_id")["value"].mean().to_numpy()
    result = {"mean": float(values.mean()), "std_between_subjects": float(values.std(ddof=1)) if len(values) > 1 else None,
              "subjects": len(values), "ci95": None, "method": "subject-cluster percentile bootstrap"}
    if len(values) > 1:
        estimates = np.random.default_rng(seed).choice(values, (draws, len(values)), replace=True).mean(axis=1)
        result["ci95"] = np.percentile(estimates, [2.5, 97.5]).tolist()
    return result


def baseline_candidates(seed=42) -> dict:
    candidates = {}
    for c in (0.1, 1.0, 10.0):
        candidates[f"logistic_C{c}"] = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=2000, random_state=seed))
    for depth in (4, 8, None):
        candidates[f"forest_depth{depth}"] = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
            RandomForestClassifier(n_estimators=200, max_depth=depth, min_samples_leaf=3,
                                   class_weight="balanced_subsample", random_state=seed, n_jobs=2))
    return candidates


def select_baseline(x_train, y_train, x_val, y_val, *, seed=42):
    """Test arrays are deliberately absent from the selection interface."""
    results, best_model, best_name, best_score = {}, None, None, -1.0
    for name, estimator in baseline_candidates(seed).items():
        model = clone(estimator).fit(x_train, y_train)
        score = float(f1_score(y_val, model.predict(x_val), labels=[0, 1], average="macro", zero_division=0))
        results[name] = {"validation_macro_f1": score}
        if score > best_score:
            best_model, best_name, best_score = model, name, score
    return best_model, best_name, results


def _gather(cache, subjects):
    entries = [cache.prepare(s) for s in subjects]
    y = np.concatenate([e.y for e in entries])
    refs = np.concatenate([np.repeat(e.subject_id, len(e)) for e in entries])
    quality = np.array([row["signal_quality"]["acceptable"] for e in entries for row in e.metadata["quality"]])
    return {"features": pd.DataFrame(np.concatenate([e.features for e in entries]), columns=HRV_FEATURE_NAMES),
            "y": y, "subjects": refs, "quality": quality, "entries": entries,
            "start_sample": np.array([row["start"] for e in entries for row in e.metadata["quality"]]),
            "end_sample": np.array([row["end"] for e in entries for row in e.metadata["quality"]])}


def _signals(data):
    x = np.concatenate([entry.x for entry in data["entries"]]).astype(np.float32)
    mean, std = x.mean(axis=1, keepdims=True), x.std(axis=1, keepdims=True)
    return (x - mean) / np.maximum(std, 1e-8)


def _fit_cnn(data, *, seed, epochs, batch_size, target_fs, device, output):
    import torch
    from ecg_hci.neural import (ECGAugmentation, ECG1DCNN, ECGWindowDataset, build_class_weights,
                                evaluate_model, fit_model, make_dataloader, set_seed)
    set_seed(seed)
    torch.set_num_threads(2)
    resolved = "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
    windows = {name: _signals(d) for name, d in data.items()}
    train_mask = data["train"]["quality"]
    train = ECGWindowDataset(windows["train"][train_mask], data["train"]["y"][train_mask], transform=ECGAugmentation())
    val = ECGWindowDataset(windows["val"], data["val"]["y"])
    model = ECG1DCNN(num_classes=2)
    fitted = fit_model(model, make_dataloader(train, batch_size=batch_size, shuffle=True),
                       make_dataloader(val, batch_size=batch_size), device=resolved, epochs=epochs,
                       patience=4, class_weights=build_class_weights(train.labels, num_classes=2),
                       checkpoint_path=output / "best_model.pt")
    save_json({**fitted["history"], "best_epoch": fitted["best_epoch"],
               "best_score": fitted["best_score"], "balancing": "class_weights_only",
               "augmentation": "train_only"}, output / "training_history.json")
    probabilities = {}
    for name in ("val", "calibration", "test"):
        dataset = ECGWindowDataset(windows[name], data[name]["y"])
        probabilities[name] = evaluate_model(fitted["model"], make_dataloader(dataset, batch_size=batch_size),
                                             device=resolved)["y_prob"]
    from ecg_hci.visualization import plot_history_curves, save_figure
    loss, score = plot_history_curves(fitted["history"])
    save_figure(loss, output / "plots/training_loss.png")
    save_figure(score, output / "plots/training_macro_f1.png")
    return fitted["model"], probabilities, {"best_epoch": fitted["best_epoch"], "device": resolved}


def _save_result(name, raw_prob, data, *, model, kind, config, target_fs, output, fold, source, extra):
    calibration = BinaryCalibration().fit(raw_prob["calibration"], data["calibration"]["y"])
    calibrated = calibration.transform(raw_prob["test"])
    predictions = (calibrated[:, 1] >= calibration.threshold).astype(int)
    test = data["test"]
    raw_predictions = raw_prob["test"].argmax(axis=1)
    metrics = compute_classification_metrics(test["y"], predictions, labels=[0, 1], target_names=["non_stress", "stress"])
    raw_metrics = compute_classification_metrics(test["y"], raw_predictions, labels=[0, 1], target_names=["non_stress", "stress"])
    accepted = (calibrated[np.arange(len(predictions)), predictions] >= 0.65) & test["quality"]
    errors = pd.DataFrame({"subject_id": test["subjects"], "true_label": test["y"], "prediction": predictions,
                          "stress_probability": calibrated[:, 1], "quality_acceptable": test["quality"],
                          "accepted": accepted, "start_sample": test["start_sample"], "end_sample": test["end_sample"]})
    per_subject = []
    for subject in sorted(set(test["subjects"])):
        mask = test["subjects"] == subject
        per_subject.append({"subject_id": subject, "seed": fold["seed"], "model": name,
                            "accuracy": float(np.mean(predictions[mask] == test["y"][mask])),
                            "f1_macro": float(f1_score(test["y"][mask], predictions[mask], labels=[0, 1], average="macro", zero_division=0)),
                            "coverage": float(accepted[mask].mean())})
    out = output / name
    out.mkdir(parents=True, exist_ok=True)
    errors.to_csv(out / "predictions.csv", index=False)
    errors[errors.prediction != errors.true_label].to_csv(out / "errors.csv", index=False)
    np.savez_compressed(out / "predictions.npz", y_true=test["y"], y_pred=predictions,
                        y_prob=calibrated, raw_prob=raw_prob["test"], subjects=test["subjects"].astype(str),
                        accepted=accepted, start_sample=test["start_sample"], end_sample=test["end_sample"])
    np.savez_compressed(out / "calibration_predictions.npz", y_true=data["calibration"]["y"],
                        y_prob=raw_prob["calibration"], subjects=data["calibration"]["subjects"].astype(str))
    metadata = {"data_source": source, "fold_id": fold["id"], "seed": fold["seed"],
                **{f"{key}_subjects": values for key, values in fold["split"].items()}}
    if model is not None:
        export_bundle(out / "bundle", model=model, model_kind=kind, calibration=calibration,
                      window_config=config, target_fs=target_fs, metadata=metadata)
    selected = selective_metrics(test["y"][test["quality"]], calibrated[test["quality"]],
                                 threshold=calibration.threshold) if test["quality"].any() else {}
    selected["coverage_over_all_windows"] = float(accepted.mean())
    result = {"model": name, "metrics": metrics, "raw_metrics": raw_metrics,
              "calibration": calibration.to_dict(), "calibration_before": calibration_metrics(test["y"], raw_prob["test"]),
              "calibration_after": calibration_metrics(test["y"], calibrated), "selective_metrics": selected,
              "per_subject": per_subject, "details": extra}
    save_json(result, out / "summary.json")
    from ecg_hci.visualization import plot_confusion_matrix, save_figure
    save_figure(plot_confusion_matrix(metrics["confusion_matrix"], ["Без стресса", "Стресс"],
                                     title=f"{name}: тестовые испытуемые"), out / "plots/confusion_matrix.png")
    _reliability_plot(result, out / "plots/calibration.png")
    return result


def _reliability_plot(result, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#777777")
    for key, label in (("calibration_before", "До калибровки"), ("calibration_after", "После калибровки")):
        rows = [row for row in result[key]["bins"] if row["count"]]
        ax.plot([row["mean_probability"] for row in rows], [row["stress_fraction"] for row in rows], marker="o", label=label)
    ax.set(xlabel="Прогнозируемая вероятность стресса", ylabel="Доля стрессовых окон", xlim=(0, 1), ylim=(0, 1))
    ax.legend()
    from ecg_hci.visualization import save_figure
    save_figure(fig, path)


def run_evaluation(dataset_dir, output_dir, *, protocol="loso", seeds=(42, 43, 44), include_cnn=True,
                   epochs=12, batch_size=32, target_fs=256, device="auto", window_config=None,
                   max_folds=None) -> dict:
    root, output = Path(dataset_dir), Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config = window_config or WindowConfig()
    subjects = list_subject_ids(root)
    folds = evaluation_splits(subjects, protocol, seeds)
    if max_folds is not None and (max_folds < 1 or max_folds > len(folds)):
        raise ValueError("max_folds must be within the planned fold count")
    provenance_path = root / "provenance.json"
    provenance = json.loads(provenance_path.read_text()) if provenance_path.exists() else {"source": "unverified_local"}
    source = provenance.get("source", "unverified_local")
    sources = {s: (root / s / f"{s}.npz" if (root / s / f"{s}.npz").exists() else root / s / f"{s}.pkl") for s in subjects}
    cache = SubjectCache(output.parent / "cache", sources, window_config=config, target_fs=target_fs, dataset_dir=root)
    print(f"Preparing {len(subjects)} subjects ({source})", flush=True)
    for subject in subjects:
        entry = cache.prepare(subject)
        print(f"Cached {subject}: {len(entry)} windows", flush=True)
    settings = {"protocol": protocol, "seeds": list(seeds), "epochs": epochs, "batch_size": batch_size,
                "target_fs": target_fs, "include_cnn": include_cnn, "device": device,
                "window_config": asdict(config), "provenance": provenance,
                "cache_keys": {s: cache.prepare(s).path.name for s in subjects},
                "implementation": {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                                   for name in ("evaluation.py", "neural.py", "calibration.py", "bundle.py", "quality.py")}}
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    manifest = output / "run_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())["configuration_sha256"] != digest:
        raise ValueError("Output belongs to a different experiment; choose a fresh output directory")
    save_json({"configuration_sha256": digest, "settings": settings, "environment": environment_manifest()}, manifest)
    results = []
    for fold in folds[:max_folds]:
        folder = output / "folds" / fold["id"]
        completed = folder / "summary.json"
        if completed.exists():
            results.append(json.loads(completed.read_text()))
            print(f"Resume: {fold['id']} already complete", flush=True)
            continue
        print(f"Starting {fold['id']}", flush=True)
        data = {key: _gather(cache, values) for key, values in fold["split"].items()}
        training = data["train"]
        keep = training["quality"]
        if len(np.unique(training["y"][keep])) != 2:
            raise ValueError(f"Training data after quality checks lacks two classes: {fold['id']}")
        model, selected, grid = select_baseline(training["features"].loc[keep], training["y"][keep],
                                                data["val"]["features"], data["val"]["y"], seed=fold["seed"])
        models = {}
        probabilities = {key: model.predict_proba(data[key]["features"]) for key in ("val", "calibration", "test")}
        models["baseline"] = _save_result("baseline", probabilities, data, model=model, kind="baseline", config=config,
            target_fs=target_fs, output=folder, fold=fold, source=source, extra={"selected": selected, "candidates": grid})
        dummy = DummyClassifier(strategy="most_frequent").fit(training["features"], training["y"])
        dummy_predictions = dummy.predict(data["test"]["features"])
        models["majority"] = {"metrics": compute_classification_metrics(data["test"]["y"], dummy_predictions,
            labels=[0, 1], target_names=["non_stress", "stress"]), "per_subject": []}
        for subject in fold["split"]["test"]:
            mask = data["test"]["subjects"] == subject
            models["majority"]["per_subject"].append({"subject_id": subject, "seed": fold["seed"], "model": "majority",
                "accuracy": float(np.mean(dummy_predictions[mask] == data["test"]["y"][mask])),
                "f1_macro": float(f1_score(data["test"]["y"][mask], dummy_predictions[mask], labels=[0, 1], average="macro", zero_division=0))})
        if include_cnn:
            print(f"Training CNN: {fold['id']}", flush=True)
            cnn, probabilities, details = _fit_cnn(data, seed=fold["seed"], epochs=epochs, batch_size=batch_size,
                target_fs=target_fs, device=device, output=folder / "cnn")
            models["cnn"] = _save_result("cnn", probabilities, data, model=cnn, kind="cnn", config=config,
                target_fs=target_fs, output=folder, fold=fold, source=source, extra=details)
            del cnn
        result = {**fold, "models": models, "configuration_sha256": digest,
                  "windows": {key: len(value["y"]) for key, value in data.items()}}
        save_json(result, completed)
        results.append(result)
        print(f"Finished {fold['id']}: " + ", ".join(f"{name} F1={row['metrics']['f1_macro']:.3f}" for name, row in models.items()), flush=True)
        _write_summary(results, output, folds, settings)
    return _write_summary(results, output, folds, settings)


def _write_summary(results, output, planned, settings):
    rows = [row for fold in results for model in fold["models"].values() for row in model["per_subject"]]
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "per_subject.csv", index=False)
    aggregated = {}
    for name, group in frame.groupby("model"):
        aggregated[name] = {metric: subject_bootstrap([{"subject_id": r.subject_id, "value": getattr(r, metric)}
                                                     for r in group.itertuples()]) for metric in ("f1_macro", "accuracy")}
    comparisons = {}
    pivot = frame.pivot_table(index=["subject_id", "seed"], columns="model", values="f1_macro")
    for candidate in ("baseline", "cnn"):
        if candidate in pivot and "majority" in pivot:
            delta = (pivot[candidate] - pivot["majority"]).dropna()
            comparisons[f"{candidate}_minus_majority"] = subject_bootstrap([
                {"subject_id": subject, "value": float(value)} for (subject, _), value in delta.items()])
    summary = {"data_source": settings["provenance"]["source"], "protocol": settings["protocol"],
               "planned_folds": len(planned), "completed_folds": len(results),
               "complete": len(results) == len(planned), "models": aggregated, "paired_comparisons": comparisons,
               "human_study": "not_conducted", "settings": settings,
               "interpretation": "Outer test subjects never used for model selection or calibration; CI clusters subjects, not overlapping windows."}
    save_json(summary, output / "summary.json")
    text = ["# Проверка моделей ЭКГ", "", f"Данные: {summary['data_source']}. Протокол: {summary['protocol']}.",
            f"Завершено {len(results)} из {len(planned)} внешних проверок.", "",
            "| Модель | Средний macro F1 по испытуемым | 95% ДИ |", "|---|---:|---| "]
    for name, model in aggregated.items():
        measure = model["f1_macro"]
        text.append(f"| {name} | {measure['mean']:.4f} | {measure['ci95']} |")
    text += ["", "Границы ДИ получены бутстрэпом испытуемых после усреднения запусков; окна не считаются независимыми.",
             "Калибровка и порог подбираются по отдельным испытуемым. Test не участвует в подборе.",
             "Селективные метрики оцениваются вместе с долей принятых окон. Отказ не считается верным прогнозом.",
             "Пользовательское исследование влияния адаптации интерфейса не проводилось."]
    (output / "report.md").write_text("\n".join(text), encoding="utf-8")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    names = list(aggregated)
    means = [aggregated[n]["f1_macro"]["mean"] for n in names]
    ax.bar(names, means, color=["#26736d", "#d38b35", "#777777"][:len(names)])
    ax.set(ylabel="Macro F1: среднее по испытуемым", ylim=(0, 1), title="Внешняя проверка по испытуемым")
    from ecg_hci.visualization import save_figure
    save_figure(fig, output / "plots/model_comparison.png")
    return summary

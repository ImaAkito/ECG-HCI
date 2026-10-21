"""Publication plots derived from completed outer checks, never test-set tuning."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ecg_hci.visualization import save_figure


def export_analysis(run_dir) -> dict:
    root = Path(run_dir)
    summary = json.loads((root / "summary.json").read_text())
    if not summary["complete"]:
        raise ValueError("Wait for all planned folds before producing final publication figures")
    frame = pd.read_csv(root / "per_subject.csv")
    plots = root / "plots"
    grouped = frame.groupby(["subject_id", "model"])["f1_macro"].mean().unstack()
    grouped = grouped.reindex(sorted(grouped.index, key=lambda item: int(item[1:])))
    fig, ax = plt.subplots(figsize=(11, 4))
    grouped.plot.bar(ax=ax, color=["#26736d", "#d38b35", "#7b858c"], rot=0)
    ax.set(xlabel="Испытуемый", ylabel="Macro F1: среднее по seed", ylim=(0, 1), title="Перенос на новых испытуемых")
    save_figure(fig, plots / "per_subject_comparison.png")
    names = list(summary["models"])
    mean = np.array([summary["models"][n]["f1_macro"]["mean"] for n in names])
    intervals = [summary["models"][n]["f1_macro"]["ci95"] for n in names]
    errors = np.array([[value - interval[0], interval[1] - value] if interval else [0, 0]
                       for value, interval in zip(mean, intervals)]).T
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(names, mean, yerr=errors, capsize=5, color=["#26736d", "#d38b35", "#7b858c"][:len(names)])
    ax.set(ylabel="Macro F1 и 95% ДИ по испытуемым", ylim=(0, 1), title="Сравнение моделей")
    save_figure(fig, plots / "model_comparison_ci.png")
    seed_scores = frame.groupby(["seed", "model"])["f1_macro"].mean().unstack()
    fig, ax = plt.subplots(figsize=(7, 4))
    seed_scores.plot.bar(ax=ax, color=["#26736d", "#d38b35", "#7b858c"], rot=0)
    ax.set(xlabel="Seed", ylabel="Macro F1: среднее по тестовым испытуемым", ylim=(0, 1))
    save_figure(fig, plots / "seed_stability.png")
    seed_scores.to_csv(root / "per_seed.csv")
    calibration_rows = []
    for folder in (root / "folds").iterdir():
        if not (folder / "summary.json").exists():
            continue
        fold = json.loads((folder / "summary.json").read_text())
        for model_name, model in fold["models"].items():
            if model_name == "majority":
                continue
            calibration_rows.append({"fold": fold["id"], "seed": fold["seed"], "model": model_name,
                "test_macro_f1_raw": model["raw_metrics"]["f1_macro"],
                "test_macro_f1_calibrated": model["metrics"]["f1_macro"],
                "brier_before": model["calibration_before"]["brier_score"],
                "brier_after": model["calibration_after"]["brier_score"],
                "ece_before": model["calibration_before"]["ece"], "ece_after": model["calibration_after"]["ece"],
                "coverage": model["selective_metrics"]["coverage_over_all_windows"]})
    pd.DataFrame(calibration_rows).to_csv(root / "calibration_comparison.csv", index=False)
    result = {"complete": True, "source": summary["data_source"], "folds": summary["completed_folds"],
              "figures": [str(p) for p in plots.glob("*.png")], "per_seed": seed_scores.reset_index().to_dict("records")}
    (root / "analysis_manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result

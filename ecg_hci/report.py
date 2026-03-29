from __future__ import annotations

from pathlib import Path


def _winner_name(baseline_macro_f1: float, cnn_macro_f1: float) -> str:
    if baseline_macro_f1 > cnn_macro_f1:
        return "HRV baseline"
    if cnn_macro_f1 > baseline_macro_f1:
        return "1D CNN"
    return "tie"


def write_markdown_report(
    *,
    output_path: str | Path,
    baseline_summary: dict[str, object],
    cnn_summary: dict[str, object],
    split: dict[str, object],
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    baseline_test = baseline_summary["best_model_metrics"]["test"]["metrics"]
    cnn_test = cnn_summary["metrics"]["test"]["metrics"]
    winner = _winner_name(baseline_test["f1_macro"], cnn_test["f1_macro"])

    baseline_subjects = baseline_summary["best_model_metrics"]["test"]["per_subject"]
    cnn_subjects = cnn_summary["metrics"]["test"]["per_subject"]
    baseline_subjects = sorted(baseline_subjects, key=lambda row: row["f1_macro"])
    cnn_subjects = sorted(cnn_subjects, key=lambda row: row["f1_macro"])

    report = f"""# ECG-HCI experiment report

## Task

Binary ECG classification on WESAD: `stress` vs `non_stress`.

## Split

- Train subjects: {", ".join(split["train"])}
- Validation subjects: {", ".join(split["val"])}
- Test subjects: {", ".join(split["test"])}

## Model comparison

- Best baseline model: {baseline_summary["best_model"]}
- Baseline test macro F1: {baseline_test["f1_macro"]:.4f}
- CNN test macro F1: {cnn_test["f1_macro"]:.4f}
- Better model on the test split: {winner}

## Error analysis

- Weakest baseline test subject: {baseline_subjects[0]["subject_id"]} with macro F1={baseline_subjects[0]["f1_macro"]:.4f}
- Weakest CNN test subject: {cnn_subjects[0]["subject_id"]} with macro F1={cnn_subjects[0]["f1_macro"]:.4f}
- Subject-wise variation remains noticeable, which is expected for cross-subject physiological modeling.

## HCI interpretation

- The HRV baseline is easier to explain and lighter for real-time integration.
- The CNN can exploit waveform morphology and may generalize better if more training data is available.
- A practical HCI system can run sliding-window ECG inference and adapt the interface when predicted stress increases.

## Limitations

- WESAD is a laboratory dataset with a limited number of subjects.
- Protocol labels are proxies for state and are not perfect ground truth.
- Results are sensitive to window length, subject split, and noisy transitions between protocol stages.
"""
    output_path.write_text(report, encoding="utf-8")
    return output_path

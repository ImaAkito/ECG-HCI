# ECG-HCI on WESAD

This project implements the practical part of an ECG-based HCI experiment on top of the WESAD dataset.

The repository contains the source code, reports, and lightweight experiment artifacts. The raw WESAD dataset is intentionally not stored in Git because of its size.

Implemented priorities:

- WESAD loading from `*.pkl`
- ECG filtering, normalization, and windowing
- Subject-wise `train/val/test` split
- HRV baseline features and classical ML models
- Raw ECG 1D CNN model
- Unified evaluation with accuracy, precision, recall, F1, macro F1, and confusion matrix

Default task:

- Binary classification: `stress` vs `non-stress`
- WESAD labels are interpreted as:
  - `0`: transient / undefined, ignored
  - `1`: baseline
  - `2`: stress
  - `3`: amusement
  - `4`: meditation
  - `5/6/7`: ignored

Default experiment choices:

- Window length: `30` seconds
- Overlap: `50%`
- Chest ECG sampling rate: `700 Hz`
- Neural branch resampling: `256 Hz`

## Structure

- `ecg_hci/wesad.py` - dataset loading and window preparation
- `ecg_hci/preprocessing.py` - ECG filtering, resampling, normalization
- `ecg_hci/splits.py` - subject-wise data splitting
- `ecg_hci/metrics.py` - metric computation and reporting
- `ecg_hci/hrv.py` - HRV features and R-peak handling
- `ecg_hci/baseline.py` - Logistic Regression and Random Forest baseline
- `ecg_hci/neural.py` - PyTorch 1D CNN pipeline
- `ecg_hci/cli.py` - runnable experiment entry points

## Quick Start

1. Download WESAD separately and unpack it into a local `WESAD/` folder in the project root.
2. Install dependencies from `requirements.txt` or `pyproject.toml`.
3. Run the commands below from the project root.

Describe the dataset:

```bash
python -m ecg_hci.cli describe --dataset-dir WESAD
```

Run the full pipeline:

```bash
python -m ecg_hci.cli run-all --dataset-dir WESAD --output-dir artifacts
```

Run only the baseline:

```bash
python -m ecg_hci.cli train-baseline --dataset-dir WESAD --output-dir artifacts/baseline
```

Run only the neural model:

```bash
python -m ecg_hci.cli train-cnn --dataset-dir WESAD --output-dir artifacts/cnn
```

Both baseline and CNN runs save metrics, predictions, and plots automatically.

- Metrics: `summary.json`, `train_metrics.json`, `val_metrics.json`, `test_metrics.json`
- Predictions: `*.npz`
- Error tables: `*_errors.csv`
- Plots: `artifacts/<run>/plots/`
  - confusion matrices
  - per-subject macro F1
  - per-subject accuracy
  - CNN training loss and macro F1 curves

Open the local viewer for real ECG windows and CNN predictions:

```bash
streamlit run ecg_hci/viewer_app.py -- --dataset-dir WESAD --run-dir artifacts/cnn
```

The viewer lets you:

- choose `train`, `val`, or `test`
- inspect windows for a concrete subject
- filter incorrect predictions
- see predicted stress probability over time
- view the filtered real ECG window and the normalized model input used by the CNN

## Included Results

The repository keeps a compact set of experiment outputs that are useful for review:

- final practical report: `reports/experiment_report.md`
- article-ready practical section in Russian: `reports/practical_section_for_article.md`
- compact verification run with plots: `artifacts/visual_check/`
- dataset summaries: `artifacts/dataset_summary.json`, `artifacts/verification_dataset_summary.json`

Main stored visualizations:

- baseline vs CNN comparison: `artifacts/visual_check/baseline/plots/model_comparison.png`
- CNN training loss: `artifacts/visual_check/cnn/plots/training_loss.png`
- CNN test confusion matrix: `artifacts/visual_check/cnn/plots/test_confusion_matrix.png`

## Notes

- The implementation intentionally uses already installed dependencies only: `numpy`, `scipy`, `pandas`, `scikit-learn`, `torch`, and `wfdb`.
- The binary task is the most reliable starting point for the practical part because it aligns well with the project goal and the available WESAD protocol labels.

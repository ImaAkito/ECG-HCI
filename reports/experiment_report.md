# Practical Report: ECG-HCI on WESAD

## Goal

Build and evaluate a model that estimates user state from ECG for potential HCI usage.

## Task Formulation

- Primary task: binary classification `stress` vs `non-stress`
- Dataset: WESAD
- Label mapping:
  - `1 -> non_stress` (baseline)
  - `2 -> stress`
  - `3 -> non_stress` (amusement)
  - `4 -> non_stress` (meditation)
  - `0, 5, 6, 7 -> ignored`

## Data

- Subjects used: `15`
- Total duration: about `24.13 hours`
- ECG source: chest-worn RespiBAN
- Sampling rate: `700 Hz`
- Split strategy: subject-wise `train / val / test`
- Split used in experiments:
  - Train: `S4, S7, S8, S9, S10, S11, S15, S16, S17`
  - Validation: `S5, S6, S14`
  - Test: `S2, S3, S13`

## Preprocessing

- Band-pass ECG filtering: `0.5-40 Hz`
- Windowing:
  - Main setup: `30 s`, `50% overlap`
  - Additional analysis: `10 s`, `50% overlap`
- Window labeling:
  - Only windows with strong label majority are kept
  - Transitional and ignored segments are discarded
- Neural branch:
  - Resampling to `256 Hz`
  - Per-window normalization

## Models

### Baseline

- HRV features:
  - `RR`
  - `mean_rr_ms`
  - `mean_hr_bpm`
  - `SDNN`
  - `RMSSD`
  - `pNN50`
  - `nn50`
  - `rr_count`
- Classifiers:
  - Logistic Regression
  - Random Forest

### Neural Model

- Raw ECG input
- Compact `1D CNN`
- Weighted loss and early stopping

## Main Results

### 30-second windows

| Model | Validation macro F1 | Test macro F1 | Test accuracy |
|---|---:|---:|---:|
| Logistic Regression | 0.827 | 0.622 | 0.706 |
| Random Forest | 0.786 | 0.672 | 0.788 |
| 1D CNN | 0.794 | 0.550 | 0.632 |

Interpretation:

- By the validation criterion, the selected baseline model was `Logistic Regression`.
- On the held-out test split, `Random Forest` produced the strongest macro F1 among the trained models.
- The neural model underperformed the classical HRV baseline in cross-subject generalization.

### Effect of Window Length

| Baseline setup | Validation macro F1 | Test macro F1 | Test accuracy |
|---|---:|---:|---:|
| 30 s window | 0.827 | 0.622 | 0.706 |
| 10 s window | 0.724 | 0.622 | 0.708 |

Interpretation:

- `30 s` windows were more stable on validation.
- On test, `10 s` did not materially improve macro F1.
- For HRV-based modeling, `30 s` looks like the safer default in this implementation.

## Error Analysis

- Stress recognition is notably weaker than non-stress recognition across all tested models.
- For the selected 30-second Logistic Regression baseline:
  - Non-stress test F1: `0.800`
  - Stress test F1: `0.444`
- This indicates a consistent bias toward the non-stress class despite balancing.
- Subject variability is substantial:
  - Baseline struggled most on `S13` with test macro F1 about `0.466`
  - CNN struggled most on `S2` with test macro F1 about `0.176`
- The results suggest cross-subject transfer is the main difficulty, not within-subject fitting.

## HCI Interpretation

- ECG is informative enough to support user-state estimation, especially in a simplified `stress / non-stress` setup.
- The HRV baseline is promising for HCI because:
  - it is interpretable
  - it is computationally light
  - it is realistic for near-real-time use with sliding windows
- The current CNN does not yet justify replacing the baseline for deployment, because its cross-subject robustness is weaker.
- A practical HCI scenario would be adaptive interfaces that:
  - reduce cognitive load under detected stress
  - postpone secondary notifications
  - change pacing or visual complexity

## Limitations

- Only `15` valid WESAD subjects are available.
- The experiment currently uses one fixed subject-wise split rather than repeated cross-validation.
- The target task is simplified to binary stress detection.
- HRV features on short windows remain noisy by design.
- Psychological state cannot be inferred from ECG with perfect certainty.

## Conclusion

- The project goal was achieved: the repository now contains a working ECG pipeline, baseline models, a neural model, evaluation, and saved artifacts.
- ECG is usable for HCI-oriented stress classification, but generalization remains sensitive to the subject.
- In the current implementation, the most practical choice is the HRV baseline, with `30 s` windows as the default operating point.

## Artifact Pointers

- Dataset summary: `artifacts/dataset_summary.json`
- Baseline 30 s: `artifacts/baseline/summary.json`
- Baseline 10 s: `artifacts/baseline_w10/summary.json`
- CNN: `artifacts/cnn/summary.json`

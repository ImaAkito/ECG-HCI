# ECG-HCI experiment report

## Task

Binary ECG classification on WESAD: `stress` vs `non_stress`.

## Split

- Train subjects: S4, S7, S8, S9, S10, S11, S15, S16, S17
- Validation subjects: S5, S6, S14
- Test subjects: S2, S3, S13

## Model comparison

- Best baseline model: logistic_regression
- Baseline test macro F1: 0.6225
- CNN test macro F1: 0.5504
- Better model on the test split: HRV baseline

## Error analysis

- Weakest baseline test subject: S2 with macro F1=0.4400
- Weakest CNN test subject: S2 with macro F1=0.1765
- Subject-wise variation remains noticeable, which is expected for cross-subject physiological modeling.

## HCI interpretation

- The HRV baseline is easier to explain and lighter for real-time integration.
- The CNN can exploit waveform morphology and may generalize better if more training data is available.
- A practical HCI system can run sliding-window ECG inference and adapt the interface when predicted stress increases.

## Limitations

- WESAD is a laboratory dataset with a limited number of subjects.
- Protocol labels are proxies for state and are not perfect ground truth.
- Results are sensitive to window length, subject split, and noisy transitions between protocol stages.

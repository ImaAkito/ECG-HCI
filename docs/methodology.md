# Methodology

## Dataset

- Dataset: WESAD
- Signal used in the experiments: chest ECG from the RespiBAN device
- Chest ECG sampling rate: `700 Hz`

## Binary task

- `stress`: WESAD label `2`
- `non_stress`: WESAD labels `1`, `3`, `4`
- ignored: `0`, `5`, `6`, `7`

This mapping is the most practical starting point for HCI stress detection.

## Preprocessing

- bandpass ECG filtering: `0.5-40 Hz`
- normalization at the window level for the CNN branch
- sliding windows with overlap
- window filtering based on valid-label fraction and majority-label fraction

## Models

- Baseline: HRV features + Logistic Regression / Random Forest
- Neural: 1D CNN on raw ECG windows

## Evaluation

- subject-wise `train / val / test` split
- accuracy
- precision
- recall
- F1
- macro F1
- confusion matrix

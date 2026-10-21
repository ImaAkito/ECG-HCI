import numpy as np
import pytest

from ecg_hci.evaluation import evaluation_splits, select_baseline, subject_bootstrap
from ecg_hci.splits import validate_subject_split


def test_loso_covers_every_subject_in_every_seed_without_leakage():
    subjects = [f"S{i}" for i in range(2, 10)]
    folds = evaluation_splits(subjects, seeds=[42, 43, 44])
    assert len(folds) == 24
    for seed in (42, 43, 44):
        assert sorted(f["split"]["test"][0] for f in folds if f["seed"] == seed) == sorted(subjects)
    for fold in folds:
        validate_subject_split(fold["split"])
        assert set().union(*map(set, fold["split"].values())) == set(subjects)


def test_bootstrap_clusters_subjects_instead_of_counting_seeds_as_independent():
    rows = [{"subject_id": "S2", "value": 0.2}, {"subject_id": "S3", "value": 0.8}]
    first = subject_bootstrap(rows)
    assert first == subject_bootstrap(rows * 20)
    assert first["mean"] == pytest.approx(0.5)
    assert subject_bootstrap(rows[:1])["ci95"] is None


def test_model_selection_uses_validation_only():
    import pandas as pd
    x = pd.DataFrame({"a": [0.0, 0.1, 0.9, 1.0]})
    y = np.array([0, 0, 1, 1])
    model, name, scores = select_baseline(x, y, x, y)
    assert name in scores
    assert set(model.classes_) == {0, 1}
    assert max(row["validation_macro_f1"] for row in scores.values()) == 1

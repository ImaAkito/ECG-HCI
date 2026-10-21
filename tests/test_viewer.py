import json

import numpy as np

from ecg_hci.preprocessing import WindowConfig
from ecg_hci.synthetic import synthetic_ecg
from ecg_hci.viewer import build_prediction_table, load_cnn_run_context
from ecg_hci.wesad import collect_windowed_dataset


def test_new_cnn_results_are_readable_with_truth_and_abstentions(tmp_path):
    root = tmp_path / "dataset"
    subject = root / "S2"
    subject.mkdir(parents=True)
    np.savez_compressed(subject / "S2.npz", ecg=synthetic_ecg(60), labels=np.ones(60 * 700), fs=700)
    config = WindowConfig()
    data = collect_windowed_dataset(root, ["S2"], config=config)
    cnn = tmp_path / "fold" / "cnn"
    (cnn / "bundle").mkdir(parents=True)
    (cnn / "summary.json").write_text(json.dumps({"model": "cnn"}))
    (cnn.parent / "summary.json").write_text(json.dumps({"split": {"test": ["S2"]}}))
    (cnn / "bundle/manifest.json").write_text(json.dumps({"target_fs": 256,
        "window_config": {"window_seconds": 30, "overlap": 0.5, "min_valid_fraction": 0.95, "majority_fraction": 0.95},
        "calibration": {"threshold": 0.55}}))
    np.savez_compressed(cnn / "predictions.npz", y_true=data.y, y_pred=np.zeros(len(data.y), dtype=int),
        y_prob=np.tile([0.6, 0.4], (len(data.y), 1)), subjects=data.subjects.astype(str), accepted=np.zeros(len(data.y), dtype=bool))
    context = load_cnn_run_context(root, cnn)
    frame = build_prediction_table(context, "test")
    assert len(frame) == 3
    assert not frame["accepted"].any()
    assert frame["correct"].all()
    assert context.decision_threshold == 0.55

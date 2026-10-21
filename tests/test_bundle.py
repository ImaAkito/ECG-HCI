import json

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import pandas as pd

from ecg_hci.bundle import ModelBundle, export_bundle
from ecg_hci.calibration import BinaryCalibration
from ecg_hci.hrv import HRV_FEATURE_NAMES, extract_hrv_features
from ecg_hci.preprocessing import WindowConfig, bandpass_filter
from ecg_hci.preprocessing import prepare_ecg_window
from ecg_hci.synthetic import synthetic_ecg


def test_export_reload_matches_training_and_rejects_corruption(tmp_path):
    signals = [synthetic_ecg(30, seed=i, stress=i >= 4) for i in range(8)]
    features = pd.DataFrame([extract_hrv_features(bandpass_filter(x, 700), 700,
                             prefer_wfdb=False, apply_filter=False) for x in signals], columns=HRV_FEATURE_NAMES)
    y = np.array([0] * 4 + [1] * 4)
    model = make_pipeline(StandardScaler(), LogisticRegression()).fit(features, y)
    calibration = BinaryCalibration().fit(model.predict_proba(features), y)
    output = export_bundle(tmp_path, model=model, model_kind="baseline", calibration=calibration,
                           window_config=WindowConfig(), metadata={"data_source": "synthetic"})
    bundle = ModelBundle.load(output)
    actual = bundle.predict_window(signals[0], 700)
    expected = calibration.transform(model.predict_proba(features.iloc[:1]))[0, 1]
    assert actual["stress_probability"] == pytest.approx(expected, abs=1e-6)
    assert bundle.predict_window(np.zeros(21000), 700)["status"] == "poor_signal"
    manifest = json.loads((output / "manifest.json").read_text())
    (output / manifest["model_file"]).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum"):
        ModelBundle.load(output)


def test_cnn_bundle_uses_identical_input_and_reload_weights(tmp_path):
    import torch
    from ecg_hci.neural import ECG1DCNN
    torch.set_num_threads(2)
    torch.manual_seed(4)
    model = ECG1DCNN(num_classes=2).eval()
    calibration = BinaryCalibration().fit(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1]))
    raw = synthetic_ecg(30, seed=2)
    prepared = prepare_ecg_window(bandpass_filter(raw, 700), 700, 256)
    with torch.inference_mode():
        probability = torch.softmax(model(torch.from_numpy(prepared[None, None, :])), dim=1).numpy()
    output = export_bundle(tmp_path, model=model, model_kind="cnn", calibration=calibration,
                           window_config=WindowConfig(), metadata={"data_source": "synthetic"})
    prediction = ModelBundle.load(output).predict_window(raw, 700)
    assert prediction["stress_probability"] == pytest.approx(calibration.transform(probability)[0, 1], abs=1e-6)

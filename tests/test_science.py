import numpy as np
import pytest

from ecg_hci.calibration import BinaryCalibration, binary_probabilities, calibration_metrics, selective_metrics
from ecg_hci.hrv import compute_hrv_features, compute_rr_intervals
from ecg_hci.hrv import detect_r_peaks
from ecg_hci.synthetic import synthetic_ecg
from ecg_hci.splits import validate_subject_split
from ecg_hci.preprocessing import WindowConfig, bandpass_filter
from ecg_hci.quality import assess_ecg_quality
from ecg_hci.wesad import build_labeled_windows


def test_rejected_rr_does_not_bridge_rmssd():
    features = compute_hrv_features([0.8, 0.81, np.nan, 1.2, 1.21])
    assert features["rmssd_ms"] == pytest.approx(10)
    assert np.isnan(compute_rr_intervals([0, 700, 2800], 700, preserve_gaps=True)[1])


def test_protocol_transitions_are_not_mixed():
    config = WindowConfig(window_seconds=5, overlap=0, majority_fraction=0.95)
    labels = np.r_[np.ones(3500), np.full(3500, 2)]
    windows = build_labeled_windows("S2", labels, 700, "binary_stress", config)
    assert [w.label for w in windows] == [0, 1]
    assert not build_labeled_windows("S2", np.tile([1, 2], 3500), 700, "binary_stress", config)


def test_calibration_contract_and_abstention():
    scores = np.array([0.01, 0.05, 0.3, 0.4, 0.6, 0.7, 0.95, 0.99])
    y = np.array([0, 1, 0, 0, 1, 1, 0, 1])
    calibrator = BinaryCalibration().fit(scores, y)
    calibrated = calibrator.transform(scores)
    assert calibrated.shape == (8, 2)
    assert np.allclose(calibrated.sum(axis=1), 1)
    assert calibration_metrics(y, calibrated)["log_loss"] <= calibration_metrics(y, scores)["log_loss"] + 1e-5
    assert BinaryCalibration.from_dict(calibrator.to_dict()).to_dict() == calibrator.to_dict()
    assert selective_metrics(y, np.full(8, 0.5), min_confidence=0.65)["accuracy"] is None
    with pytest.raises(ValueError):
        BinaryCalibration().fit(scores, np.zeros(8))
    with pytest.raises(ValueError):
        binary_probabilities([[0.5, 0.8]])


def test_bad_signal_is_rejected_before_inference():
    assert not assess_ecg_quality(np.zeros(21000), 700)["acceptable"]
    assert not assess_ecg_quality(np.full(21000, np.nan), 700)["acceptable"]
    with pytest.raises(ValueError):
        bandpass_filter(np.full(21000, np.nan), 700)
    with pytest.raises(ValueError):
        WindowConfig(overlap=1)


def test_r_peak_detector_rejects_t_waves_and_supports_negative_polarity():
    signal = synthetic_ecg(30, seed=0)
    positive = detect_r_peaks(signal, 700, prefer_wfdb=False)
    negative = detect_r_peaks(-signal, 700, prefer_wfdb=False)
    assert 31 <= len(positive) <= 37
    assert np.array_equal(positive, negative)
    assert assess_ecg_quality(signal, 700)["acceptable"]


def test_split_overlap_fails_before_training():
    with pytest.raises(ValueError, match="leakage"):
        validate_subject_split({"train": ["S2"], "val": ["S3"], "test": ["S2"]})

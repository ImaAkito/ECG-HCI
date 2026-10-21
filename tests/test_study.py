import pytest

from ecg_hci.study import DIMENSIONS, StudyRecorder, analyze_study


def test_balanced_allocation_and_consent(tmp_path):
    recorder = StudyRecorder(tmp_path / "study.sqlite")
    with pytest.raises(ValueError):
        recorder.register("anon", consent=False)
    assignments = [recorder.register(f"test-{i}", consent=True, test_data=True)["sequence"] for i in range(4)]
    assert sorted(assignments) == [1, 2, 3, 4]
    assert recorder.register("test-0", consent=True, test_data=True)["sequence"] == assignments[0]
    recorder.close()


def test_synthetic_trials_never_become_human_evidence(tmp_path):
    path = tmp_path / "study.sqlite"
    now = [10.0]
    recorder = StudyRecorder(path, monotonic=lambda: now[0])
    recorder.register("automated-test", consent=True, test_data=True)
    context = {"model": "fixed", "source": "fixture"}
    for block in (0, 1):
        recorder.begin_block("automated-test", block, context)
        for _ in range(12):
            task = recorder.next_task("automated-test", block)
            now[0] += 2
            recorder.answer("automated-test", block, task["id"], task["a"] + task["b"] >= 50)
        recorder.questionnaire("automated-test", block, dict.fromkeys(DIMENSIONS, 50))
    recorder.close()
    summary = analyze_study(path, tmp_path / "report")
    assert summary["study_status"] == "not_conducted"
    assert summary["complete_pairs"] == 0

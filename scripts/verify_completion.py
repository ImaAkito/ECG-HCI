"""Audit concrete engineering evidence after experiments; human study is deferred."""
from pathlib import Path
import json
import xml.etree.ElementTree as ET
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ecg_hci.bundle import ModelBundle
from ecg_hci.splits import validate_subject_split


def main():
    root = Path(__file__).resolve().parent.parent
    checks = {}
    for run_name, expected in (("loso_v2", 45), ("holdout_v2", 3), ("window10_v2", 15)):
        run = root / "artifacts" / run_name
        if not (run / "summary.json").is_file():
            checks[run_name] = {"passed": False, "reason": "summary missing"}
            continue
        summary = json.loads((run / "summary.json").read_text())
        paths = list((run / "folds").glob("*/summary.json"))
        valid = summary["complete"] and summary["completed_folds"] == expected and len(paths) == expected
        loaded_bundles = 0
        for path in paths:
            fold = json.loads(path.read_text())
            validate_subject_split(fold["split"])
            for model in ("baseline", "cnn"):
                if model not in fold["models"]:
                    continue
                bundle = ModelBundle.load(path.parent / model / "bundle")
                assert bundle.calibration.fitted
                assert bundle.manifest["metadata"]["data_source"] == "WESAD"
                assert (path.parent / model / "predictions.npz").is_file()
                assert (path.parent / model / "plots/confusion_matrix.png").is_file()
                loaded_bundles += 1
        checks[run_name] = {"passed": bool(valid), "folds": len(paths), "bundles_reloaded": loaded_bundles}
    for name in ("test-results.xml", "clean-test-results.xml"):
        path = root / "reports" / name
        if path.exists():
            suites = ET.parse(path).getroot().findall(".//testsuite")
            checks[name] = {"passed": bool(suites) and all(int(s.get("failures", 0)) == 0 and int(s.get("errors", 0)) == 0 for s in suites),
                            "tests": sum(int(s.get("tests", 0)) for s in suites)}
        else:
            checks[name] = {"passed": False, "reason": "test evidence missing"}
    ui_path = root / "artifacts/ui_check/report.json"
    ui = json.loads(ui_path.read_text()) if ui_path.exists() else {}
    checks["ui"] = {"passed": bool(ui) and not ui.get("browser_errors") and not ui.get("streamlit_exceptions")
                    and ui.get("processed_signal_seconds", 0) >= 30}
    viewer_path = root / "artifacts/viewer_check/report.json"
    viewer = json.loads(viewer_path.read_text()) if viewer_path.exists() else {}
    checks["offline_viewer"] = {"passed": bool(viewer) and not viewer.get("browser_errors")
                                and not viewer.get("streamlit_exceptions") and viewer.get("format") == "evaluation_v2"}
    for kind in ("baseline", "cnn"):
        try:
            bundle = ModelBundle.load(root / "models/wesad_v2" / kind)
            checks[f"published_{kind}"] = {"passed": bundle.calibration.fitted and bundle.manifest["metadata"]["seed"] == 42}
        except (OSError, ValueError):
            checks[f"published_{kind}"] = {"passed": False}
    benchmark_path = root / "artifacts/benchmark_v2/benchmark.json"
    benchmark = json.loads(benchmark_path.read_text()) if benchmark_path.exists() else {}
    checks["benchmark"] = {"passed": len(benchmark.get("runs", [])) == 3 and
                          all(r["database_rows"]["events"] > 0 and r["chunk_latency_ms_p95"] > 0 for r in benchmark.get("runs", []))}
    noise_path = root / "artifacts/robustness_v2/robustness.json"
    noise = json.loads(noise_path.read_text()) if noise_path.exists() else {}
    checks["robustness"] = {"passed": noise.get("scenarios", {}).get("flatline", {}).get("coverage") == 0 and
                           noise.get("scenarios", {}).get("clean", {}).get("total_windows", 0) > 0}
    result = {"engineering_complete": all(c["passed"] for c in checks.values()), "checks": checks,
              "human_study": "Deferred by user; no human efficacy claims", "distributed_cluster": "Not claimed; measured single-process streaming"}
    (root / "reports/completion_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["engineering_complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

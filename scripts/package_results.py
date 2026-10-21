"""Copy completed evidence and the predeclared seed-42 holdout models for distribution."""
from pathlib import Path
import json
import shutil


def main():
    root = Path(__file__).resolve().parent.parent
    destination = root / "reports" / "validation_v2"
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("loso_v2", "holdout_v2", "window10_v2"):
        run = root / "artifacts" / name
        summary = json.loads((run / "summary.json").read_text())
        if not summary["complete"]:
            raise ValueError(f"Experiment is incomplete: {name}")
        target = destination / name
        target.mkdir(parents=True, exist_ok=True)
        for filename in ("summary.json", "report.md", "run_manifest.json", "per_subject.csv", "per_seed.csv", "calibration_comparison.csv"):
            source = run / filename
            if source.exists():
                shutil.copy2(source, target / filename)
        shutil.copytree(run / "plots", target / "plots", dirs_exist_ok=True)
    holdout = root / "artifacts" / "holdout_v2" / "folds"
    folds = [p for p in holdout.iterdir() if p.name.startswith("repeated_holdout_s42_")]
    if len(folds) != 1:
        raise ValueError("Expected exactly one predeclared seed-42 holdout model")
    for kind in ("baseline", "cnn"):
        source = folds[0] / kind / "bundle"
        shutil.copytree(source, root / "models" / "wesad_v2" / kind, dirs_exist_ok=True)
    example = destination / "example_run"
    (example / "cnn").mkdir(parents=True, exist_ok=True)
    shutil.copy2(folds[0] / "summary.json", example / "summary.json")
    for filename in ("summary.json", "predictions.npz", "predictions.csv", "errors.csv", "training_history.json"):
        shutil.copy2(folds[0] / "cnn" / filename, example / "cnn" / filename)
    shutil.copytree(folds[0] / "cnn/bundle", example / "cnn/bundle", dirs_exist_ok=True)
    shutil.copytree(folds[0] / "cnn/plots", example / "cnn/plots", dirs_exist_ok=True)
    for folder in ("benchmark_v2", "robustness_v2", "ui_check", "viewer_check"):
        source = root / "artifacts" / folder
        target = destination / folder
        target.mkdir(parents=True, exist_ok=True)
        for path in source.iterdir():
            if path.suffix in {".json", ".png"}:
                shutil.copy2(path, target / path.name)
    print(f"Packaged evidence: {destination}")


if __name__ == "__main__":
    main()

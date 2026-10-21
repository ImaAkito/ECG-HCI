"""Run the remaining GPU experiment after the verified active LOSO process exits."""
from pathlib import Path
import argparse
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait-pid", required=True, type=int)
    args = parser.parse_args()
    if args.wait_pid <= 0:
        raise ValueError("Invalid process ID")
    print(f"Waiting for existing LOSO process {args.wait_pid}", flush=True)
    subprocess.run(["powershell", "-NoProfile", "-Command",
                    f"Wait-Process -Id {args.wait_pid} -ErrorAction SilentlyContinue"], cwd=ROOT)
    existing = json.loads((ROOT / "artifacts/loso_v2/summary.json").read_text())
    if not existing["complete"] or existing["completed_folds"] != 45:
        raise RuntimeError("LOSO did not finish; refusing to call partial results complete")
    subprocess.run([sys.executable, "-m", "ecg_hci.cli", "evaluate", "--dataset-dir", "WESAD",
                    "--output-dir", "artifacts/holdout_v2", "--protocol", "repeated_holdout",
                    "--seeds", "42", "43", "44", "--epochs", "12", "--batch-size", "32"],
                   cwd=ROOT, check=True)
    from ecg_hci.analysis import export_analysis
    for run in ("loso_v2", "holdout_v2", "window10_v2"):
        export_analysis(ROOT / "artifacts" / run)
    from package_results import main as package
    package()
    print("Training and evidence packaging completed", flush=True)

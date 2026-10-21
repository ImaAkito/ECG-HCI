"""Generate a portable dependency snapshot from the verified clean environment."""
from pathlib import Path
import subprocess
import sys


if __name__ == "__main__":
    result = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True)
    lines = [line for line in result.stdout.splitlines() if not line.lower().startswith("ecg-hci")]
    lines = ["torch==2.8.0" if line.startswith("torch==2.8.0+") else line for line in lines]
    target = Path(__file__).resolve().parent.parent / "requirements-clean.lock"
    target.write_text("# Python 3.11; install torch from the official CPU/CUDA index first.\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print(target)

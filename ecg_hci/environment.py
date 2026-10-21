"""Record the runtime actually used for an experiment."""
from __future__ import annotations

import importlib.metadata
import platform
import subprocess
import sys
from pathlib import Path


def environment_manifest() -> dict:
    dependencies = ("numpy", "scipy", "pandas", "scikit-learn", "torch", "wfdb",
                    "matplotlib", "streamlit", "fastapi", "uvicorn", "pytest")
    versions = {}
    for name in dependencies:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    try:
        root = Path(__file__).resolve().parent.parent
        revision = subprocess.run(["git", "-c", f"safe.directory={root.as_posix()}", "rev-parse", "HEAD"], capture_output=True,
                                  text=True, timeout=5, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        revision = None
    return {"python": sys.version, "platform": platform.platform(), "dependencies": versions,
            "git_revision": revision}

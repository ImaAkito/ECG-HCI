"""Extract only ECG and labels from the checksum-verified official WESAD archive."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path, PurePosixPath
import pickle
import zipfile

import numpy as np

OFFICIAL_URL = "https://uni-siegen.sciebo.de/s/HGdUkoNlW1Ub0Gx/download"
OFFICIAL_SHA1 = "bae786bf599ef28e42e1c2e18da9b84d685e84e7"


def prepare_archive(archive_path, output_dir) -> dict:
    archive_path, output = Path(archive_path), Path(output_dir)
    sha1 = hashlib.sha1()
    with archive_path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            sha1.update(block)
    if sha1.hexdigest() != OFFICIAL_SHA1:
        raise ValueError("Archive checksum differs from the official WESAD download")
    output.mkdir(parents=True, exist_ok=True)
    subjects = []
    with zipfile.ZipFile(archive_path) as archive:
        members = [name for name in archive.namelist() if name.endswith(".pkl")]
        for name in sorted(members, key=lambda n: int(PurePosixPath(n).stem[1:])):
            subject = PurePosixPath(name).stem
            if not subject.startswith("S") or not subject[1:].isdigit():
                raise ValueError("Unexpected archive record name")
            target = output / subject / f"{subject}.npz"
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                with archive.open(name) as handle:
                    payload = pickle.load(handle, encoding="latin1")
                ecg = np.asarray(payload["signal"]["chest"]["ECG"]).reshape(-1).astype(np.float32)
                labels = np.asarray(payload["label"]).reshape(-1).astype(np.int16)
                if len(ecg) != len(labels) or not np.isfinite(ecg).all():
                    raise ValueError(f"Invalid recording: {subject}")
                np.savez_compressed(target, ecg=ecg, labels=labels, fs=np.int64(700))
                del payload, ecg, labels
                gc.collect()
            subjects.append(subject)
            print(f"Prepared {subject}", flush=True)
        for name in archive.namelist():
            if PurePosixPath(name).name.lower() == "wesad_readme.pdf":
                (output / "wesad_readme.pdf").write_bytes(archive.read(name))
    provenance = {"source": "WESAD", "url": OFFICIAL_URL, "archive_sha1": OFFICIAL_SHA1,
                  "subjects": subjects, "sampling_rate_hz": 700,
                  "conversion": "Chest ECG cast to float32, labels to int16; no filtering or relabeling"}
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return provenance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("WESAD"))
    args = parser.parse_args()
    prepare_archive(args.archive, args.output_dir)

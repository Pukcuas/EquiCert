"""Rebuild both LLMJudge views and both SynDL panels in a clean temporary copy."""
import gzip
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent


def files_for_replay(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for pattern in ("*.py", "*.json"):
        for item in source.glob(pattern):
            shutil.copyfile(item, destination / item.name)
    for subdir in ("sources", "results", "data"):
        (destination / subdir).mkdir(exist_ok=True)


def check_arrays(original, rebuilt):
    with np.load(original) as first, np.load(rebuilt) as second:
        assert sorted(first.files) == sorted(second.files)
        for key in first.files:
            assert np.array_equal(first[key], second[key]), (original.name, key)
        return {key: list(first[key].shape) for key in first.files}


def main():
    hashes = {}
    comparisons = {}
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp) / "replay"
        syn = work / "syn-regrade"
        grades = work / "finite-grade"
        files_for_replay(BASE.parent, work)
        files_for_replay(BASE, syn)
        files_for_replay(BASE.parent / "finite-grade", grades)
        raw = Path(temp) / "retrieval-raw"
        crowd = Path(temp) / "challenge-raw"
        for filename, target in (("syndl-originals.tar.gz", raw), ("llmjudge-originals.tar.gz", crowd)):
            path = BASE / "sources" / filename
            with path.open("rb") as stream:
                hashes[filename] = hashlib.file_digest(stream, "sha256").hexdigest()
            with tarfile.open(path) as tar:
                tar.extractall(target, filter="data")
        subprocess.run([sys.executable, "replay.py", "prepare", str(raw)], cwd=syn, check=True)
        subprocess.run([sys.executable, "prepare_paired.py", str(crowd), str(raw)], cwd=syn, check=True)
        for board in ("syndl22", "syndl23", "challenge23"):
            comparisons[board] = check_arrays(BASE / "data" / f"{board}.npz", syn / "data" / f"{board}.npz")
            name = f"{board}-used.jsonl.gz"
            with gzip.open(BASE / "sources" / name, "rt") as first, gzip.open(syn / "sources" / name, "rt") as second:
                assert [json.loads(row) for row in first] == [json.loads(row) for row in second]
            receipt = f"{board}-receipt.json"
            assert json.loads((BASE / "sources" / receipt).read_text()) == json.loads((syn / "sources" / receipt).read_text())
        name = "judgebench23.npz"
        comparisons["judgebench23"] = check_arrays(BASE.parent / "finite-grade/data" / name, grades / "data" / name)
    report = {"original_archives_sha256": hashes, "reconstructed_matrix_shapes": comparisons,
              "all_third_party_projections_equal": True}
    (BASE / "results/source-rebuild.json").write_text(json.dumps(report, indent=2))
    print("Source rebuild matched three retrieval panels and one judgment panel.")


if __name__ == "__main__":
    main()

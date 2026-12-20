"""Replay this study in a fresh directory. Python 3.13 and required package versions are in 复现说明.md."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def compare(source, target, section):
    def members(folder):
        return {p.relative_to(folder) for p in folder.rglob("*") if p.is_file()}
    left, right = source / section, target / section
    files = members(left)
    assert files == members(right), (section, files ^ members(right))
    for name in sorted(files):
        a, b = left / name, right / name
        if a.suffix == ".npz":
            with np.load(a) as aa, np.load(b) as bb:
                assert aa.files == bb.files
                assert all(np.array_equal(aa[k], bb[k]) for k in aa.files), name
        else:
            assert digest(a) == digest(b), name
    return len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inference-only", action="store_true", help="Recompute all model logits from archived weights on CPU")
    parser.add_argument("--prior", type=Path, default=None)
    parser.add_argument("--receipt", type=Path, help="Write a verification record outside the experiment output")
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    prior = (args.prior or source.parent / "rank-audit-20261205").resolve()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false",
               OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix="revision-replay-") as tmp:
        out = Path(tmp)
        (out / "sources").symlink_to(source / "sources", target_is_directory=True)
        def step(script, *params):
            subprocess.run([sys.executable, str(source / (script + ".py")), str(out),
                            *map(str, params)], check=True, env=env)
        if args.inference_only:
            models = json.loads((source / "sources/models/manifest.json").read_text())
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(lambda name: step("predict", name), models))
            sections = ["predictions"]
        else:
            (out / "predictions").symlink_to(source / "predictions", target_is_directory=True)
            (out / "refine-logs").mkdir()
            (out / "refine-logs/EXPERIMENT_PLAN.md").symlink_to(source / "refine-logs/EXPERIMENT_PLAN.md")
            step("panels", prior)
            step("reference_sensitivity", prior)
            step("mmlu_coverage", prior)
            for subset in ("old", "chaos", "harmonized"):
                step("audit_new", subset)
            step("vote_panels")
            step("partition_code")
            step("summaries")
            step("independent_check", prior)
            step("disclosures", prior)
            sections = ["prepared", "harmonized", "codes", "results", "supplement"]
        receipt = {s: compare(source, out, s) for s in sections}
        print(json.dumps(receipt))
        if args.receipt:
            args.receipt.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()

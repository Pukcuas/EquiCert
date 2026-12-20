"""Rebuild all empirical outputs offline and compare both directory membership and SHA-256."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


STUDY = Path(__file__).resolve().parent
NUMERICAL = ("prepared", "training", "results", "platinum", "robustness")
RECEIPT = Path("results/independent-replay.json")


def inventory(root, include_figures):
    directories = (*NUMERICAL, "figures") if include_figures else NUMERICAL
    files = {p.relative_to(root) for name in directories for p in (root / name).rglob("*") if p.is_file()}
    return files - {RECEIPT}


def compare(out, include_figures):
    reference = inventory(STUDY, include_figures)
    copied = inventory(out, include_figures)
    if reference != copied:
        raise ValueError(f"Missing {sorted(reference - copied)}; extra {sorted(copied - reference)}")
    matches = {}
    for name in sorted(reference):
        with (STUDY / name).open("rb") as original, (out / name).open("rb") as replayed:
            expected = hashlib.file_digest(original, "sha256").hexdigest()
            observed = hashlib.file_digest(replayed, "sha256").hexdigest()
        if observed != expected:
            raise ValueError(f"Different SHA-256 for {name}")
        matches[str(name)] = expected
    return dict(comparison="full independent file set and bytewise SHA-256", checked_files=len(matches),
                includes_vector_figures=include_figures, sha256=matches)


def rebuild(out, prior, plot_python):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Choose an empty directory for the new replay")
    for name in ("sources", "refine-logs", "audit.py", "budget_gate.py"):
        (out / name).symlink_to(STUDY / name, target_is_directory=(STUDY / name).is_dir())
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1",
               MPLCONFIGDIR=str(out / ".mplcache"))

    def run(script, *arguments, python=sys.executable):
        print(script, flush=True)
        subprocess.run([python, "-B", STUDY / (script + ".py"), *arguments], env=env, check=True)

    run("prepare", out / "sources", out / "prepared")
    run("train", out / "prepared", out / "training")
    run("audit", out / "prepared", out / "training", out / "results")
    run("decision_checks", out / "prepared", out / "training", out / "results")
    run("robust_qa", out)
    run("release_check", out)
    release = out / "robustness/redux-release"
    run("audit", release / "prepared", release / "training", release / "results")
    run("decision_checks", release / "prepared", release / "training", release / "checks")
    run("summarize", out)
    run("joint_budget", out, prior)
    run("budget_gate", out, prior)
    run("platinum", out)
    run("disagreement", out)
    run("matched_mechanism", out)
    run("verify", out)
    run("verify_additional", out, prior)
    if plot_python:
        run("plot_results", out, python=plot_python)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["run", "verify"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--previous", type=Path, default=STUDY.parent / "shared-revision-training-20261205")
    parser.add_argument("--plot-python", default=sys.executable)
    parser.add_argument("--numerical-only", action="store_true", help="Compare numerical outputs without rendered figures")
    args = parser.parse_args()
    output = args.output.resolve()
    if output == STUDY or STUDY in output.parents:
        raise ValueError("Choose a separate output directory for the independent replay")
    if args.operation == "run":
        rebuild(output, args.previous.resolve(), None if args.numerical_only else args.plot_python)
    report = compare(output, not args.numerical_only)
    (output / RECEIPT).write_text(json.dumps(report, indent=2) + "\n")
    print(f'{report["checked_files"]} files match.')

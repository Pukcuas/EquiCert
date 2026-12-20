#!/usr/bin/env python3
"""Automated repository sanity, privacy/path-leakage, and reproducibility smoke test."""

import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def check_no_leaks():
    bad_pat = re.compile(r"/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/|sk-[a-zA-Z0-9]{20,}|hf_[a-zA-Z0-9]{20,}|ghp_[a-zA-Z0-9]{20,}")
    leaks = []
    for f in sorted(REPO.rglob("*")):
        if not f.is_file():
            continue
        if f.name == ".DS_Store":
            leaks.append((str(f.relative_to(REPO)), ".DS_Store found"))
            continue
        if f.suffix in (".py", ".sh", ".md", ".txt", ".json"):
            if f.name == "verify_repo.py":
                continue
            txt = f.read_text(errors="ignore")
            m = bad_pat.findall(txt)
            if m:
                leaks.append((str(f.relative_to(REPO)), sorted(set(m))))
    assert not leaks, f"Found path/secret leaks: {leaks}"
    print("[PASS] Zero hardcoded personal paths, secrets, or .DS_Store files across entire repo.")


def check_core_api():
    sys.path.insert(0, str(REPO))
    import equicert
    # Round-trip restricted-growth partition coding
    seq = [5, 2, 5, 9, 2]
    code = equicert.encode_partition(seq, limit=4)
    dec = equicert.decode_partition(code, len(seq), limit=4)
    assert dec == [0, 1, 0, 2, 1], f"Bad decode: {dec}"
    print("[PASS] Standalone equicert restricted-growth partition encode/decode round-trip.")


def check_drop_witness():
    subprocess.run([sys.executable, str(REPO / "scripts/verify_drop_witness.py")], check=True)
    print("[PASS] PlatinumBench DROP witness (174 -> 144 -> 56 rows) verified.")


def check_experiment_imports():
    sys.path.insert(0, str(REPO / "experiments/acl2027-4pt-experiments"))
    import equicert_core as ec
    v, k, single, src = ec.load_board("mmlu-virology")
    n = v[0].arc.bits.shape[0]
    tie = ec.audit.priority("mmlu-virology", 0, n)
    ids = ec.run_planner(v, tie, (n + 1) // 2)
    ev = ec.eval_schedule(v, ids)
    assert ev["fp"] == 0 and ev["fn"] == 0 and ev["yes"] == 18, f"Unexpected mmlu-virology result: {ev}"
    print(f"[PASS] Full experiment core verified on mmlu-virology: {ev['yes']}/{ev['flips']} certified (FP=0).")


def main():
    check_no_leaks()
    check_core_api()
    check_drop_witness()
    check_experiment_imports()
    print("\nALL REPOSITORY SMOKE TESTS PASSED!")


if __name__ == "__main__":
    main()

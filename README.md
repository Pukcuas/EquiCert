# EquiCert: Certifying Rank Reversals After Grading Revisions via Equality Archives

Official code repository for **EquiCert** (*Certifying Rank Reversals After Grading Revisions via Equality Archives*).

EquiCert provides deterministic, zero-false-positive pairwise rank-reversal certification after benchmark grading revisions (key repair, reference expansion, judge updates, and item withdrawal) by archiving compact anonymous answer-equivalence partitions alongside old binary scorecards.

---

## Repository Structure

```text
EquiCert/
├── equicert/                            # Standalone pure-NumPy package (Verifier, Coding, Algorithms 1 & 2)
│   ├── __init__.py
│   └── core.py
├── experiments/
│   ├── acl2027-4pt-experiments/         # Main audit suite (exp1..exp6 + verified CSV/JSON results)
│   ├── revision-evidence-20261205/      # 74 anonymized primary benchmark boards (MMLU-Redux, PlatinumBench, ChaosNLI)
│   ├── rank-audit-20261205/             # Primary audit & data preparation scripts
│   ├── revision-closure-20261205/       # Public-key errata & margin closure verification
│   ├── foldbench-20261206-baselines/    # External baseline implementations & NQ301 board
│   ├── foldbench-20261206-budget/       # Budget ceilings, reuse, MIFE-EN & IFBench boards
│   ├── foldbench-20261206-frontier/     # Frozen pack_width, retrieval (LLMJudge, TREC DL19-23), QA & SemEval boards
│   ├── foldbench-20261208-comparison/   # SummEval & published-baseline comparisons
│   ├── foldbench-20261212-comparison/   # Exact three-tier integer ceiling proofs (B*, F*, E*) & 26 external baselines
│   ├── foldbench-20261213-depth/        # Exhaustive 40,976 one-bit encoder enumeration, WANLI, FOLIO/MALLS logic
│   └── foldbench-20261213-tables/       # Lossless packet modes, permutation invariance, bootstrap CIs
├── figures/                             # Pure-vector figure generators (Figures 1, 2, Appendix Figures 4-7)
│   ├── build_fig1.py
│   ├── build_zipbench_figs.py
│   └── build_figA4_4pt.py
├── scripts/
│   ├── verify_repo.py                   # End-to-end smoke test & witness verifier
│   ├── verify_drop_witness.py           # Standalone PlatinumBench DROP witness (174 -> 144 -> 56 rows)
│   └── download_external_data.sh        # Download public TACREV & Re-TACRED patches for exp5
├── REPRODUCIBILITY.md                   # Exact script-to-table/figure mapping & verified checkpoints
├── DATA_SOURCES.md                      # Full dataset provenance & licensing table
├── requirements.txt
└── LICENSE
```

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Run standalone smoke test & DROP witness verification (~2 seconds)
python scripts/verify_repo.py
python scripts/verify_drop_witness.py
```

### Minimal Python API Example (`equicert`)

```python
import numpy as np
from equicert import (
    encode_archive, decode_archive, build_bounds,
    plan_pack_width, plan_equicert_simple, verify_schedule,
)

data = np.load("experiments/revision-evidence-20261205/prepared/platinum-drop.npz")
old, rev, grp, keep = data["old"], data["revised"], data["choices"], data["repair_keep"]

# Encode & decode lossless Full equality archive (or tier="oneflag" / "scores")
bits = encode_archive(old, grp, k=int(data["k"]), single_old=data["single_old"], tier="full")
pub_groups = decode_archive(old, bits, k=int(data["k"]), single_old=data["single_old"], tier="full")

bounds = build_bounds(old, pub_groups, has_withdrawals=True, margin=10)
budget = (len(old) + 1) // 2  # 50% review budget

paid = plan_pack_width(bounds, rev, keep, budget=budget, seed=0)
# Or zero-tuning Algorithm 2:
# paid = plan_equicert_simple(bounds, rev, keep, budget=budget, seed=0)
print(verify_schedule(bounds, rev, keep, paid))
```

---

## Reproducing Paper Results & Figures

All bundled `.npz` benchmark boards contain strictly anonymized integer score/equivalence arrays (zero raw benchmark text and zero raw model outputs).

### 1. Core Soundness, Sensitivity, 10-Seed Stability & `EquiCert-Simple` (Table 1, Table 20)
```bash
python experiments/acl2027-4pt-experiments/exp1_soundness_and_planner_ablations.py
```

### 2. Equal-Target Cost, Threshold Law (13,544 Instances), Partial Disclosure & Sub-Roster Scaling (Table 2, Tables 18-22)
```bash
python experiments/acl2027-4pt-experiments/exp2_cost_bounds_and_mechanism.py
python experiments/acl2027-4pt-experiments/exp2_partB2_B3_and_extra.py
```

### 3. Unique-Answer Judge-Call Deduplication & Release-Permission Audit (Table 21)
```bash
python experiments/acl2027-4pt-experiments/exp3_unique_judge_cost_and_permissions.py
```

### 4. Deployment Audit & Cross-Domain Generalization Across 6 Archival External Panels (Table 4, Tables 23-24)
```bash
python experiments/acl2027-4pt-experiments/exp4_deployment_and_generalization.py
```

### 5. Pre-Registered Independent Relation-Extraction Validation: TACRED -> TACREV & Re-TACRED (Table 4, Table 24)
```bash
# Download public prediction logs (DFKI-NLP/tacrev, MIT) & label patches (gstoica27/Re-TACRED)
bash scripts/download_external_data.sh

# Audit only (~20s) or full 3-seed frozen evaluation (25%, 50%, 75%)
python experiments/acl2027-4pt-experiments/exp5_tacred_preregistered.py --audit-only
python experiments/acl2027-4pt-experiments/exp5_tacred_preregistered.py --splits test --budgets 25,50,75 --seeds 0,1,2 --tag test
python experiments/acl2027-4pt-experiments/exp5_tacred_preregistered.py --splits dev  --budgets 25,50,75 --seeds 0,1,2 --tag dev
```

### 6. Deterministic Certificates vs. Statistical Confidence Intervals & WoR-EB CS (Section 6.1, Table 25)
```bash
python experiments/acl2027-4pt-experiments/exp6_statistical_ci_comparison.py
```

### 7. Exhaustive 40,976 One-Bit Encoder Enumeration & Three-Tier Exact Integer Ceilings
```bash
python experiments/foldbench-20261213-depth/onebit.py
python experiments/foldbench-20261212-comparison/integer_proof.py
```

### 8. Regenerating Publication Vector Figures (PDF & SVG)
```bash
python figures/build_fig1.py            # Figure 1 (EquiCert workflow)
python figures/build_zipbench_figs.py   # Figure 2 & Appendix Figures 4-6
python figures/build_figA4_4pt.py       # Appendix Figure 7 (4-panel diagnostics)
```

For full script-to-table mappings and exact verified numerical checkpoints, see [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

---

## License & Data Provenance

Code is released under the MIT License (`LICENSE`). See [`DATA_SOURCES.md`](DATA_SOURCES.md) for full dataset citations, URLs, and upstream licenses.

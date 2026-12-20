# 🛡️ EquiCert: Certifying Rank Reversals After Grading Revisions via Equality Archives

Official repository for **EquiCert** (*Certifying Rank Reversals After Grading Revisions via Equality Archives*), a deterministic, zero-false-positive auditing framework that certifies pairwise leaderboard rank reversals under benchmark grading revisions (key repair, reference expansion, judge upgrades, and item withdrawal) by archiving compact anonymous answer-equivalence partitions alongside old binary scorecards.

[[💻 Code](https://github.com/Pukcuas/EquiCert)] [[📖 Reproducibility Guide](REPRODUCIBILITY.md)] [[📊 Data Provenance](DATA_SOURCES.md)] [[⚖️ MIT License](LICENSE)]

<p align="center"><img src="assets/fig1_workflow.png" width="100%" alt="EquiCert workflow overview"></p>

---

## 💥 News

- **[2026.12.20]** Public release of the standalone pure-NumPy **`equicert`** package, **74 anonymized primary benchmark boards** (MMLU-Redux, PlatinumBench, ChaosNLI), **6 external domains** plus the **pre-registered 49-model TACREV / Re-TACRED relation-extraction audit**, statistical CI comparisons, exact integer ceiling proofs, and publication figure generators.

---

## 🎯 Archive Equality Before Regrading

Benchmark grading revisions routinely reverse pairwise model rankings on fixed submissions. Yet on **contamination-protected private suites** (*Humanity's Last Exam* private split, *FrontierMath*, *LiveBench*, Scale SEAL) and **licensed corpora** (LDC-licensed TACRED), releasing raw responses or named canonical answers alongside old scores exposes plaintext accepted answers on **95.0–97.7%** of items—while holding frozen completions avoids *re-generation*, not paid expert verification or LLM-judge regrading. Meanwhile, statistical confidence intervals either suffer severe false discovery rates unadjusted (**13.2–70.3% FDR**) or collapse to **0.0–0.3** primary reversals under valid multiplicity control.

**EquiCert** resolves this bottleneck in three decoupled steps:

1. **📦 Anonymous Equality Archives (Zero Raw Text Released)** — Within each ambiguous old-score group, the custodian publishes either a **zero-FP one-bit unanimity flag** (`One-flag`, **0.30–0.50 bits/item**, proved optimal under mixture-i.i.d. priors across 40,976 enumerated encoders) or a **lossless restricted-growth partition packet** (`Full`, **311–1,564 B/suite** — **28,479×** smaller than PlatinumBench's 44.5 MB raw responses). Under any shared deterministic revised grader, equal parsed answers lock a pair's per-item score gap at zero, shrinking worst-case interval width by **200×** even under item withdrawal.
2. **🧭 Shared-Budget Replanning (`pack_width` & Zero-Tuning `EquiCert-Simple`)** — Because certifying reversals across a roster is non-submodular, upgrading only the verifier stalls (+0.67 MMLU, 0 PlatinumBench). EquiCert replans 5% batches with empirical-Bayes projections and whole-certificate packing (`Algorithm 1`), matched by the zero-tuning **`EquiCert-Simple`** (`Algorithm 2`).
3. **✅ Decoupled Exact Integer Verification** — Exact worst-case integer interval bounds certify ($L_p > 0$), abstain ($L_p \le 0 < U_p$), or exclude ($U_p \le 0$) with **0 false decisions across 5.55M conclusive decisions** (8.23M evaluated), while canonical deduplication eliminates **88.9–96.7%** of naive $M \times n$ judge calls.

---

## 📊 Key Results & Diagnostics

<p align="center"><img src="assets/fig2_main_results.png" width="100%" alt="EquiCert main empirical results"></p>

### 1. Primary Benchmarks at 50% Shared Budget (3-seed mean ± SD)

| Suite (Eligible / True Reversals $F$) | Archive / Planner | Payload | Certified Pos. ($\uparrow$) | Shared Cap ($B^*/F^*/E^*$) | False Positives |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **MMLU-Redux** (4,360 / 94) | Scores only (`pack_width`) | 0 B | 64.7 ± 1.2 | $B^* = 79$ | 0 |
| | QBC margin (Full verifier) | 1,287 B | 72.7 ± 0.6 | $E^* = 92$ | 0 |
| | **One-flag** (`0.321 b/r`) | 249 B | 78.0 ± 0.0 | $F^* = 88$ | 0 |
| | **`EquiCert-Simple`** (0-tune, 10 seeds) | 1,287 B | **80.0 ± 1.1** | $E^* = 92$ | 0 |
| | **`EquiCert (Full)`** (frozen `pack_width`) | **1,287 B** | **82.0 ± 0.0** | $E^* = 92$ | **0** |
| **PlatinumBench** (2,389 / 104) | Scores only (`pack_width`) | 0 B | 20.0 ± 0.0 | $B^* = 26$ ($\mathrm{Sep}B^*=28$) | 0 |
| | QBC entropy / Answer dis. (Full verifier) | 1,564 B | 29.0 ± 0.0 | $E^* = 53$ | 0 |
| | **One-flag** (`0.300 b/r`) | 122 B | 31.3 ± 0.6 | $F^* = 36$ | 0 |
| | **`EquiCert-Simple`** (0-tune, 10 seeds) | 1,564 B | **43.2 ± 0.6** | $E^* = 53$ | 0 |
| | **`EquiCert (Full)`** (frozen `pack_width`) | **1,564 B** | **43.0 ± 0.0** | $E^* = 53$ | **0** |
| **ChaosNLI** (23 / 2) | Scores / One-flag / **Full** | 0 / 191 / **311 B** | 0.0 / **2.0** / **2.0** | 2 / 2 / 2 | **0** |

### 2. Equal-Target Cost Savings, Transfer & Statistical CI Comparison

- **Beating the Scores-only separate-pair oracle ($\mathrm{Sep}B^*$)**: On PlatinumBench at 50% budget, EquiCert certifies **43/104** reversals on one shared schedule vs. at most **28/104** individually certifiable from scorecards alone ($B^*=26$ shared). Reaching $K=43$ saves **23.2%** review rows vs. online Scores (1,532 vs. 1,994 rows) and **16.7%** vs. QBC margin (1,839 rows). Under any real-valued common per-task budget fraction $b$ ($R(b)=\sum_j\lceil b n_j\rceil$), Scores-only requires **$\ge 1{,}673$** allocated rows for any 43 reversals (**$\ge 8.4\%$** saved; $\approx 9.2\%$ on a 1% grid) and **$\ge 2{,}189$** rows for Full's exact seed-0 43 set (**$\ge 30.0\%$** saved; $\ge 72\%$ / $\ge 2{,}207$ / $\approx 30.6\%$ on a 1% grid). On MMLU-Redux, $K=60$ saves **39.5%** vs. online Scores ($\ge 19.5\%$ under any common fraction).
- **Judge-call deduplication**: Averaging 1.55–1.83 unique canonical answers per row eliminates **88.9%** (MMLU-Redux), **92.4%** (PlatinumBench), and **96.6–96.7%** (TACRED) of naive $M \times n$ judge calls, preserving a **+13.0–14.3** reversal lead even at strictly matched unique-call budgets.
- **Cross-domain generalization (31 positive tasks/panels, 745 reversals)**: At 50% budget vs. QBC entropy, frozen `pack_width` records **13W / 18T / 0L** ($p=0.00024$) and `EquiCert-Simple` **12W / 19T / 0L** ($p=0.00049$), with zero losses on any task or panel. In post-hoc sensitivity analysis, omitting TREC DL20 leaves a micro-average gain of **+8.28 pp** (95% CI `[+3.07, +19.05]`, macro **+10.33 pp** vs. `+12.17 pp` overall); omitting all five retrieval panels leaves **+10.74 pp** (`[+3.85, +16.93]`, macro `+8.90 pp`).
- **Pre-registered 49-model relation extraction (TACRED → TACREV & Re-TACRED, 13.5% real withdrawals)**: Scores-only's separate-pair oracle $\mathrm{Sep}B^*$ stays **0/19** through 75% budget, while Full certifies **15/19** at 50% and **17/19** at 75%; in the budget-constrained 25% regime on Re-TACRED-dev, `pack_width` (**6.0**) and `EquiCert-Simple` (**7.0**) beat QBC-E (`0.0`), QBC-M (`0.3`), and Answer disagreement (`0.0`).
- **Deterministic certificates vs. statistical CIs**: Valid multiplicity-controlled statistical CIs (BH-FDR, Bonferroni FPC-normal, without-replacement Hoeffding–Serfling, and Waudby-Smith & Ramdas WoR-EB confidence sequences) certify only **0.0/94** (MMLU), **0.0–0.3/104** (PlatinumBench), and **0.0–3.7/18** even at $n=22{,}631$ on Re-TACRED-dev.

<p align="center"><img src="assets/figA4_4pt_diagnostics.png" width="100%" alt="EquiCert mechanism, sub-roster scaling, sensitivity plateau, and equal judge-call diagnostics"></p>

---

## 📦 What's in This Repo

```text
EquiCert/
├── equicert/                            # Standalone pure-NumPy package (Verifier, Coding, Algorithms 1 & 2)
│   ├── __init__.py
│   └── core.py
├── assets/                              # High-resolution overview & diagnostic figures for README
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
├── figures/                             # Pure-vector figure generators (Figures 1, 2, Appendix Figures 4–7)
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

## 🚀 Quickstart

```bash
git clone https://github.com/Pukcuas/EquiCert.git
cd EquiCert
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run standalone smoke test & PlatinumBench DROP witness verification (~2 seconds)
python scripts/verify_repo.py
python scripts/verify_drop_witness.py
```

### Minimal Python API (`equicert`)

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

## ⚙️ Reproducing Paper Results & Figures

All primary EquiCert planner runs execute locally on single-threaded CPUs in **0.22–1.63 s/seed** across all 74 primary tasks. See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for the complete script-to-table/figure mapping and exact numerical checkpoints.

```bash
# 1. Soundness, 20-config sensitivity, 10-seed stability & EquiCert-Simple
python experiments/acl2027-4pt-experiments/exp1_soundness_and_planner_ablations.py

# 2. Equal-target cost bounds, threshold law (13,544 instances), partial disclosure & sub-roster scaling
python experiments/acl2027-4pt-experiments/exp2_cost_bounds_and_mechanism.py
python experiments/acl2027-4pt-experiments/exp2_partB2_B3_and_extra.py

# 3. Unique-answer judge-call deduplication & release-permission matrix
python experiments/acl2027-4pt-experiments/exp3_unique_judge_cost_and_permissions.py

# 4. Deployment audit & 6-domain cross-suite generalization meta-analysis
python experiments/acl2027-4pt-experiments/exp4_deployment_and_generalization.py

# 5. Pre-registered 49-model relation extraction (TACRED -> TACREV & Re-TACRED)
bash scripts/download_external_data.sh
python experiments/acl2027-4pt-experiments/exp5_tacred_preregistered.py --audit-only
python experiments/acl2027-4pt-experiments/exp5_tacred_preregistered.py --splits test --budgets 25,50,75 --seeds 0,1,2 --tag test
python experiments/acl2027-4pt-experiments/exp5_tacred_preregistered.py --splits dev  --budgets 25,50,75 --seeds 0,1,2 --tag dev

# 6. Deterministic certificates vs. statistical CIs & WoR-EB confidence sequences
python experiments/acl2027-4pt-experiments/exp6_statistical_ci_comparison.py

# 7. Exhaustive 40,976 one-bit encoder enumeration & three-tier exact integer ceilings
python experiments/foldbench-20261213-depth/onebit.py
python experiments/foldbench-20261212-comparison/integer_proof.py

# 8. Regenerate publication vector figures (PDF & SVG)
python figures/build_fig1.py
python figures/build_zipbench_figs.py
python figures/build_figA4_4pt.py
```

---

## 🗺️ Roadmap

- [x] Standalone pure-NumPy `equicert` package (exact integer verifier, restricted-growth coding, `pack_width`, `EquiCert-Simple`)
- [x] 74 anonymized primary benchmark boards + 6 external archival domains + pre-registered 49-model TACREV / Re-TACRED suite
- [x] Complete reproducibility suite (`exp1`–`exp6`, 40,976-encoder enumeration, exact integer ceiling proofs, vector figure generators)
- [ ] arXiv preprint link & final BibTeX update

---

## 🛡️ Scope, Privacy & Ethics Statements

- **Scope & Determinism Assumption**: EquiCert certifies finite-population rank reversals on **fixed submission matrices** under a **shared deterministic revised grader**. Settings with independent human raters (e.g., WMT23 MQM), stochastic model re-runs, parser shifts, partial-credit/multi-turn rubrics, or free-form open generation where literal strings form near-singletons (e.g., MIFE-EN, IFBench) violate equality or yield safe abstention and require statistical inference. Any determinism violation on paid rows is detected immediately by the decoupled verifier.
- **Privacy & Anonymity Notice**: Publishing anonymous equivalence partitions prevents direct plaintext accepted-answer exposure on 95.0–97.7% of items when old scores are public, **but does not provide a formal privacy guarantee (such as differential privacy)** and can reveal agreement clusters on small model rosters. Maintainers must verify corpus redistribution rights before publishing either partitions or named canonical answers.
- **Data Redistribution & Licensing Statement**: All `.npz` benchmark boards bundled in this repository contain **strictly anonymized integer arrays** (old binary scores, revised binary scores, anonymous per-row equivalence group IDs, and item retention masks). No raw benchmark questions, copyrighted LDC-TACRED texts, or raw model text completions are redistributed in this repository. All upstream datasets remain governed by their respective licenses (see [`DATA_SOURCES.md`](DATA_SOURCES.md)).
- **Compute & Reproducibility Statement**: All primary planner and verification experiments run on standard CPUs (0.22–1.63 s/seed across all 74 primary tasks; lightweight external inference on Colab A100; zero paid API cost).

---

## 📄 License

All code in this repository is released under the [MIT License](LICENSE). Upstream benchmark metadata and external patches remain subject to their original licenses documented in [`DATA_SOURCES.md`](DATA_SOURCES.md).

# Reproducibility Guide

This document maps every main-paper and appendix result in **EquiCert** (*Certifying Rank Reversals After Grading Revisions via Equality Archives*) to its exact script, input artifacts, runtime, and verified numerical checkpoints.

## Hardware & Runtime

- All primary EquiCert planner runs (`pack_width` and `EquiCert-Simple`) execute on single-threaded CPUs in **0.22–1.63 s/seed** across all 74 primary tasks (MMLU-Redux, PlatinumBench, ChaosNLI) with zero API cost.
- Python 3.10+ with `numpy>=1.24`, `scipy>=1.10`, `matplotlib>=3.7`, and `pandas>=2.0` (`requirements.txt`).

## Script-to-Result Mapping

| Paper Artifact | Primary Script | Key Verified Checkpoints |
| :--- | :--- | :--- |
| **§1 DROP Witness** (174 → 144 → 56) | `scripts/verify_drop_witness.py` | Old diff `-25/250`, revised `+5/209` (41 withdrawn), integer surplus `+2910 > 0`; min single-pair rows `174` (Scores) → `144` (One-flag) → `56` (Full). |
| **§3.1 One-Bit Enumeration (Table 5)** | `experiments/foldbench-20261213-depth/onebit.py` | Exhaustive exact rational check over `40,976` symmetry-reduced one-bit encoders: `0` dual-useful encoders. |
| **§5.1 / Table 2 / Table 20** | `experiments/acl2027-4pt-experiments/exp1_soundness_and_planner_ablations.py` | 50% budget: `pack_width` **82.0/94** (MMLU-Redux), **43.0/104** (PlatinumBench), **2.0/2** (ChaosNLI); `EquiCert-Simple` **80.0 ± 1.05 / 43.2 ± 0.63** over 10 seeds; 0 determinism violations across 74 tasks (174,539 cells). |
| **§5.2 / Table 3 / Table 6 / Table 18** | `experiments/acl2027-4pt-experiments/exp2_cost_bounds_and_mechanism.py` & `experiments/foldbench-20261212-comparison/integer_proof.py` | PlatinumBench 50% ceilings: `SepB* = 28`, shared `B* = 26`, `E* = 53`. Equal-target `K = 43` on PlatinumBench: Full `1,532` rows (50%) vs. online Scores `1,994` (65%, **23.2%** saved) and QBC margin `1,839` (60%, **16.7%**). Under any real-valued common fraction `b` (`R(b) = sum ceil(b * n_j)`): Scores requires `>= 1,673` rows (`>= 8.4%` saved) for any 43 pairs and `>= 2,189` (`>= 30.0%` saved, `b > 178/250`) for Full's exact seed-0 43 set (`>= 72%` / `>= 2,207` / `~30.6%` on 1% integer grid). |
| **§5.2 Partial Disclosure & Sub-Roster (Fig. 7a–b, Table 22)** | `experiments/acl2027-4pt-experiments/exp2_partB2_B3_and_extra.py` | Full beats online Scores at every tested roster size `M` on both suites (`+22.1–70.1 pp` PlatinumBench; `+13.4–19.1 pp` MMLU-Redux), and exceeds `SepB*` at every `M` on PlatinumBench (on MMLU-Redux, `SepB* = 100%` at all `M`). 15 random draws per reduced `M` (13/15 non-zero-reversal draws at `M=4` PlatinumBench); complete rosters (`M=24, 14`) evaluated once. |
| **§5.3 Judge Deduplication & Release Matrix (Fig. 7d, Table 21)** | `experiments/acl2027-4pt-experiments/exp3_unique_judge_cost_and_permissions.py` | Deduplicating identical canonical answers cuts naive `M x n` judge calls by **88.9%** (MMLU) and **92.4%** (PlatinumBench); matched-call advantage `+13.0–14.3` reversals over Scores-only. |
| **§6.2 Archival External & Meta-Analysis (Table 4, Tables 23–24)** | `experiments/acl2027-4pt-experiments/exp4_deployment_and_generalization.py` | 50% budget vs. QBC entropy across 31 positive tasks/panels (745 reversals): `pack_width` **13W/18T/0L** (`p = 0.00024`), `EquiCert-Simple` **12W/19T/0L** (`p = 0.00049`), micro `+27.47 / +28.95 pp`, macro `+12.17 / +11.35 pp`. Post-hoc sensitivity omitting TREC DL20 (`N = 30, F = 503`): micro `+8.28 pp [3.07, 19.05]`, macro `+10.33 pp`; omitting all 5 retrieval panels (`N = 26, F = 239`): micro `+10.74 pp [3.85, 16.93]`, macro `+8.90 pp`. |
| **§6.2 Pre-Registered Relation Extraction (Table 4, Table 24)** | `experiments/acl2027-4pt-experiments/exp5_tacred_preregistered.py` | 49 models, 42 classes (TACREV & Re-TACRED, 13.5% real withdrawals): `SepB* = 0/19` through 75%, Full certifies `15/19` at 50% and `17/19` at 75%; at 25% budget on Re-TACRED-dev, `pack_width` (6.0) and `Simple` (7.0) beat QBC-E/M (0.0/0.3). |
| **§6.1 Statistical CI Comparison (Table 25)** | `experiments/acl2027-4pt-experiments/exp6_statistical_ci_comparison.py` | Unadjusted 95% FPC-normal CIs incur 70.3% FDR (MMLU) and 13.2–14.0% FDR (PlatinumBench), while valid BH-FDR / Bonferroni FPC / Hoeffding–Serfling / Waudby-Smith & Ramdas WoR-EB CS certify `0.0–0.3` primary reversals and `0.0–3.7` at `n = 22,631` Re-TACRED-dev. |

## Verification Checklist

Run the bundled smoke test to verify package integrity, zero leaked local paths/secrets, exact partition coding round-trips, and the DROP witness:

```bash
python scripts/verify_repo.py
```

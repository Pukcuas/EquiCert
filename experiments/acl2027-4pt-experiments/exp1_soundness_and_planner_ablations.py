#!/usr/bin/env python3
"""Experiment 1 (4.0-Score Push):
  1. Complete soundness & binary-k=2 parse-failure audit across all 74 primary tasks + WANLI.
  2. Zero-tuning / simplified planner ablations (pack_simple, pack_unit_exp) to eliminate
     any concern about magic-number overfitting in pack_width.
  3. Complete 1D hyperparameter sensitivity sweeps (pool size, deficit exp, cost exp,
     packing bonus, batch size) with runtime measurement.
  4. 10-seed stability verification (seeds 0..9) on core archive tiers & baselines.
All outputs saved as CSV/JSON in experiments/acl2027-4pt-experiments/results/.
"""

import csv
import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
QA = ROOT / "revision-evidence-20261205" / "prepared"
DEPTH = ROOT / "foldbench-20261213-depth"
OUT = ROOT / "acl2027-4pt-experiments" / "results"
OUT.mkdir(parents=True, exist_ok=True)

from equicert_core import (
    QA, DEPTH, audit, load_board, build_tier_view, eval_schedule,
    run_planner, qbc_margin_order, answers_order,
)


def main():
    boards = sorted(p.stem for p in QA.glob("*.npz"))
    loaded = {}
    for b in boards:
        loaded[b] = load_board(b)

    # ------------------------------------------------------------------
    # PART 1: COMPLETE SOUNDNESS & DETERMINISM AUDIT (74 PRIMARY TASKS)
    # ------------------------------------------------------------------
    audit_stats = dict(total_tasks=len(boards), k2_tasks=[], total_cells=0,
                       det_violations=0, k2_multi_wrong=0, open_tasks=0, multi_ref_items=0)
    for b in boards:
        v, k, single, src = loaded[b]
        pub, y, rev, keep = v
        a = pub.arc
        n, m = a.bits.shape
        audit_stats["total_cells"] += n * m
        if k == 2:
            audit_stats["k2_tasks"].append(b)
            for i in range(n):
                idx0 = np.flatnonzero(a.bits[i] == 0)
                if len(idx0) >= 2 and len(set(a.groups[i, idx0].tolist())) > 1:
                    audit_stats["k2_multi_wrong"] += 1
        if k == 0:
            audit_stats["open_tasks"] += 1
        audit_stats["multi_ref_items"] += int((~single).sum())
        # Check deterministic grader property across all kept rows
        for i in range(n):
            if not keep[i]:
                continue
            by_g = {}
            for j in range(m):
                gv = int(a.groups[i, j])
                rv = int(rev[i, j])
                if gv in by_g and by_g[gv] != rv:
                    audit_stats["det_violations"] += 1
                by_g[gv] = rv
    print("=== PART 1: SOUNDNESS AUDIT ===")
    print(json.dumps(audit_stats, indent=2))
    (OUT / "exp1_soundness_audit.json").write_text(json.dumps(audit_stats, indent=2))

    # ------------------------------------------------------------------
    # PART 2: SIMPLIFIED / ZERO-TUNING PLANNER + 1D SENSITIVITY SWEEPS
    # ------------------------------------------------------------------
    configs = [
        # Core reference & zero-tuning simplified variants (Neon P0!)
        ("pack_width_frozen",   dict(pool_k=48, def_exp=1.6, cost_exp=1.3, bonus=3.0, batch_pct=5)),
        ("pack_unit_exponents", dict(pool_k=None, def_exp=1.0, cost_exp=1.0, bonus=1.0, batch_pct=5, tie_blend=0.0, prob_shift=0.0, excess_floor=0.0)),
        ("pack_simple_all",     dict(pool_k=None, def_exp=1.0, cost_exp=1.0, bonus=1.0, batch_pct=5, simple_prior=True, simple_blend=True, tie_blend=0.0, prob_shift=0.0, excess_floor=0.0)),
        # 1D sweep: pool_k (16, 24, 48, 96, all)
        ("sweep_pool_16",       dict(pool_k=16, def_exp=1.6, cost_exp=1.3, bonus=3.0, batch_pct=5)),
        ("sweep_pool_24",       dict(pool_k=24, def_exp=1.6, cost_exp=1.3, bonus=3.0, batch_pct=5)),
        ("sweep_pool_96",       dict(pool_k=96, def_exp=1.6, cost_exp=1.3, bonus=3.0, batch_pct=5)),
        ("sweep_pool_all",      dict(pool_k=None, def_exp=1.6, cost_exp=1.3, bonus=3.0, batch_pct=5)),
        # 1D sweep: priority deficit exponent (1.0, 1.3, 1.6, 2.0)
        ("sweep_def_1.0",       dict(pool_k=48, def_exp=1.0, cost_exp=1.3, bonus=3.0, batch_pct=5)),
        ("sweep_def_1.3",       dict(pool_k=48, def_exp=1.3, cost_exp=1.3, bonus=3.0, batch_pct=5)),
        ("sweep_def_2.0",       dict(pool_k=48, def_exp=2.0, cost_exp=1.3, bonus=3.0, batch_pct=5)),
        # 1D sweep: packing cost exponent (1.0, 1.3, 1.6, 2.0)
        ("sweep_cost_1.0",      dict(pool_k=48, def_exp=1.6, cost_exp=1.0, bonus=3.0, batch_pct=5)),
        ("sweep_cost_1.6",      dict(pool_k=48, def_exp=1.6, cost_exp=1.6, bonus=3.0, batch_pct=5)),
        ("sweep_cost_2.0",      dict(pool_k=48, def_exp=1.6, cost_exp=2.0, bonus=3.0, batch_pct=5)),
        # 1D sweep: packing bonus (0, 1, 2, 3, 5)
        ("sweep_bonus_0",       dict(pool_k=48, def_exp=1.6, cost_exp=1.3, bonus=0.0, batch_pct=5)),
        ("sweep_bonus_1",       dict(pool_k=48, def_exp=1.6, cost_exp=1.3, bonus=1.0, batch_pct=5)),
        ("sweep_bonus_2",       dict(pool_k=48, def_exp=1.6, cost_exp=1.3, bonus=2.0, batch_pct=5)),
        ("sweep_bonus_5",       dict(pool_k=48, def_exp=1.6, cost_exp=1.3, bonus=5.0, batch_pct=5)),
        # 1D sweep: batch size (1%, 2%, 5%, 10%)
        ("sweep_batch_1",       dict(pool_k=48, def_exp=1.6, cost_exp=1.3, bonus=3.0, batch_pct=1)),
        ("sweep_batch_2",       dict(pool_k=48, def_exp=1.6, cost_exp=1.3, bonus=3.0, batch_pct=2)),
        ("sweep_batch_10",      dict(pool_k=48, def_exp=1.6, cost_exp=1.3, bonus=3.0, batch_pct=10)),
    ]

    print("\n=== PART 2: ZERO-TUNING & 1D HYPERPARAMETER SENSITIVITY (50% budget, seeds 0..2) ===")
    sweep_rows = []
    for cname, kw in configs:
        t0 = time.perf_counter()
        by_src = {"mmlu": [], "platinum": [], "chaos": []}
        dec_src = {"mmlu": [], "platinum": [], "chaos": []}
        for seed in (0, 1, 2):
            tot_y = {"mmlu": 0, "platinum": 0, "chaos": 0}
            tot_d = {"mmlu": 0, "platinum": 0, "chaos": 0}
            for b in boards:
                v, k, single, src = loaded[b]
                n = len(v[1])
                lim = (n + 1) // 2
                tie = audit.priority(b, seed, n)
                ids = run_planner(v, tie, lim, **kw)
                res = eval_schedule(v, ids)
                tot_y[src] += res["yes"]
                tot_d[src] += res["decided"]
            for s in ("mmlu", "platinum", "chaos"):
                by_src[s].append(tot_y[s])
                dec_src[s].append(tot_d[s])
        dt = time.perf_counter() - t0
        row = dict(
            config=cname,
            mmlu_pos=round(float(np.mean(by_src["mmlu"])), 2),
            mmlu_sd=round(float(np.std(by_src["mmlu"], ddof=1)), 2),
            mmlu_all=round(float(np.mean(dec_src["mmlu"])), 1),
            plat_pos=round(float(np.mean(by_src["platinum"])), 2),
            plat_sd=round(float(np.std(by_src["platinum"], ddof=1)), 2),
            plat_all=round(float(np.mean(dec_src["platinum"])), 1),
            chaos_pos=round(float(np.mean(by_src["chaos"])), 2),
            runtime_s=round(dt / 3.0, 2),
        )
        sweep_rows.append(row)
        print(f"  {cname:22s} | MMLU={row['mmlu_pos']:5.2f}±{row['mmlu_sd']:.2f} ({row['mmlu_all']:6.1f}) "
              f"| Plat={row['plat_pos']:5.2f}±{row['plat_sd']:.2f} ({row['plat_all']:6.1f}) "
              f"| Chaos={row['chaos_pos']:.1f} | {row['runtime_s']:.2f}s/seed", flush=True)

    with (OUT / "exp1_sensitivity_and_simple.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep_rows[0]))
        w.writeheader()
        w.writerows(sweep_rows)

    # ------------------------------------------------------------------
    # PART 3: 10-SEED STABILITY VERIFICATION (SEEDS 0..9, Astra §6)
    # ------------------------------------------------------------------
    print("\n=== PART 3: 10-SEED STABILITY (seeds 0..9, 50% budget) ===")
    # Prebuild tier views
    views = {b: {"bits": build_tier_view(*loaded[b][:3], "bits"),
                 "unanimous": build_tier_view(*loaded[b][:3], "unanimous"),
                 "full": loaded[b][0]} for b in boards}

    methods_10 = ["pack_full", "pack_simple", "pack_unanimous", "pack_bits", "qbc_margin", "answers"]
    seed10_rows = []
    for mname in methods_10:
        per_src = {"mmlu": [], "platinum": [], "chaos": []}
        uniq_schedules = {"mmlu": 0, "platinum": 0, "chaos": 0}
        seen_sets = {b: set() for b in boards}
        for seed in range(10):
            tot = {"mmlu": 0, "platinum": 0, "chaos": 0}
            for b in boards:
                v, k, single, src = loaded[b]
                n = len(v[1])
                lim = (n + 1) // 2
                tie = audit.priority(b, seed, n)
                if mname == "pack_full":
                    ids = run_planner(views[b]["full"], tie, lim)
                    res = eval_schedule(views[b]["full"], ids)
                elif mname == "pack_simple":
                    ids = run_planner(views[b]["full"], tie, lim, pool_k=None, def_exp=1.0,
                                      cost_exp=1.0, bonus=1.0, simple_prior=True, simple_blend=True,
                                      tie_blend=0.0, prob_shift=0.0, excess_floor=0.0)
                    res = eval_schedule(views[b]["full"], ids)
                elif mname == "pack_unanimous":
                    ids = run_planner(views[b]["unanimous"], tie, lim)
                    res = eval_schedule(views[b]["unanimous"], ids)
                elif mname == "pack_bits":
                    ids = run_planner(views[b]["bits"], tie, lim)
                    res = eval_schedule(views[b]["bits"], ids)
                elif mname == "qbc_margin":
                    ids = qbc_margin_order(views[b]["full"][0].arc, k, tie)[:lim]
                    res = eval_schedule(views[b]["full"], ids)
                elif mname == "answers":
                    ids = answers_order(views[b]["full"][0].arc, tie)[:lim]
                    res = eval_schedule(views[b]["full"], ids)
                tot[src] += res["yes"]
                seen_sets[b].add(tuple(sorted(ids.tolist())))
            for s in ("mmlu", "platinum", "chaos"):
                per_src[s].append(tot[s])
        for b in boards:
            src = loaded[b][3]
            if len(seen_sets[b]) > 1:
                uniq_schedules[src] += 1
        row = dict(
            method=mname,
            mmlu_mean=round(float(np.mean(per_src["mmlu"])), 2),
            mmlu_sd=round(float(np.std(per_src["mmlu"], ddof=1)), 2),
            mmlu_min=min(per_src["mmlu"]),
            mmlu_max=max(per_src["mmlu"]),
            mmlu_var_tasks=uniq_schedules["mmlu"],
            plat_mean=round(float(np.mean(per_src["platinum"])), 2),
            plat_sd=round(float(np.std(per_src["platinum"], ddof=1)), 2),
            plat_min=min(per_src["platinum"]),
            plat_max=max(per_src["platinum"]),
            plat_var_tasks=uniq_schedules["platinum"],
            chaos_mean=round(float(np.mean(per_src["chaos"])), 2),
        )
        seed10_rows.append(row)
        print(f"  {mname:16s} | MMLU={row['mmlu_mean']:5.2f}±{row['mmlu_sd']:.2f} [{row['mmlu_min']},{row['mmlu_max']}] "
              f"| Plat={row['plat_mean']:5.2f}±{row['plat_sd']:.2f} [{row['plat_min']},{row['plat_max']}] "
              f"| Chaos={row['chaos_mean']:.1f}", flush=True)

    with (OUT / "exp1_10seed_stability.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(seed10_rows[0]))
        w.writeheader()
        w.writerows(seed10_rows)
    print("\nSaved all Exp 1 results to", OUT)


if __name__ == "__main__":
    main()

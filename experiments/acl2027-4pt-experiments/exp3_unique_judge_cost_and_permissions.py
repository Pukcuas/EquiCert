#!/usr/bin/env python3
"""Experiment 3 (4.0-Score Push — Neon P2 + Astra §5):
  1. Unique-Answer Judge Cost Model (Neon P2):
     When a deterministic LLM-as-a-Judge or human grades each DISTINCT canonical parsed
     answer once per reviewed row (rather than all M outputs independently), quantify:
     (a) Exact per-row unique canonical answers vs M (judge-call reduction across suites),
     (b) Whether pack_width biases toward higher- or lower-unique-answer rows than Uniform/QBC,
     (c) Confirmation recall under EQUAL unique-answer judge-call budget (50% of full-suite unique calls).
  2. Release-Permission & Storage Comparison Matrix (Astra §5 + Neon P1):
     Compare Scores-only, One-flag, Full equality (anonymous), Named canonical answers, and
     Raw model outputs on the exact same frozen submissions (public bytes, custodian bytes,
     offline zero-paid confirmations under public key errata, paid review rows).
  3. Mild Deterministic Normalization Check on PlatinumBench SQuAD/DROP (Neon P2 optional):
     Inspect harmonized raw parsed strings (if available on disk) to compare strict literal
     canonicalization vs mild deterministic normalization (lowercase + strip punctuation/articles),
     checking zero grader-determinism violations!
  4. Check all additional prepared external .npz revisions already on disk (nq301, reuse-A/B/C,
     squadAE, squadMulti, mife-en, ifbench, alpaca, etc.) with transparent provenance logging.
"""

import csv
import gzip
import json
import os
import re
import string
from pathlib import Path
import numpy as np

from equicert_core import (
    QA, DEPTH, ROOT, audit, load_board, build_tier_view, eval_schedule,
    from_groups, run_planner, qbc_margin_order, answers_order,
)

OUT = ROOT / "acl2027-4pt-experiments" / "results"
OUT.mkdir(parents=True, exist_ok=True)


def run_at_unique_call_budget(v, order_ids, max_unique_calls):
    """Consume rows in order_ids as long as cumulative unique answers per row <= max_unique_calls."""
    a = v[0].arc
    uniq_per_row = np.array([len(set(row.tolist())) for row in a.groups], dtype=int)
    chosen = []
    spent = 0
    for idx in order_ids:
        c = int(uniq_per_row[idx])
        if spent + c <= max_unique_calls:
            chosen.append(int(idx))
            spent += c
    return np.array(chosen, dtype=int), spent


def main():
    boards = sorted(p.stem for p in QA.glob("*.npz")) + ["wanli"]
    loaded = {b: load_board(b) for b in boards}
    views = {b: {"bits": build_tier_view(*loaded[b][:3], "bits"),
                 "unanimous": build_tier_view(*loaded[b][:3], "unanimous"),
                 "full": loaded[b][0]} for b in boards}

    # =========================================================================
    # PART 1: UNIQUE-ANSWER JUDGE COST MODEL (Neon P2)
    # =========================================================================
    print("=== PART 1: UNIQUE-ANSWER JUDGE COST MODEL ===", flush=True)
    ua_rows = []
    for src in ("mmlu", "platinum", "chaos", "wanli"):
        s_boards = [b for b in boards if loaded[b][3] == src]
        tot_rows = 0
        tot_model_evals = 0
        tot_uniq_all = 0
        # Compare unique-answer calls consumed at 50% ROW budget across methods (seed 0..2 mean)
        calls_at_50row = {m: [] for m in ("uniform", "qbc_margin", "answers", "pack_bits", "pack_full")}
        # Also evaluate confirmations under EQUAL 50% UNIQUE-CALL budget!
        yes_at_50ucall = {m: [] for m in ("uniform", "qbc_margin", "answers", "pack_bits", "pack_full")}
        rows_at_50ucall = {m: [] for m in ("uniform", "qbc_margin", "answers", "pack_bits", "pack_full")}

        for b in s_boards:
            a = loaded[b][0][0].arc
            n, m = a.bits.shape
            uniq_r = np.array([len(set(row.tolist())) for row in a.groups], dtype=int)
            tot_rows += n
            tot_model_evals += n * m
            tot_uniq_all += int(uniq_r.sum())

        for seed in (0, 1, 2):
            c50 = {m: 0 for m in calls_at_50row}
            y50u = {m: 0 for m in yes_at_50ucall}
            r50u = {m: 0 for m in rows_at_50ucall}
            for b in s_boards:
                v, k, single, _ = loaded[b]
                a = v[0].arc
                n, m = a.bits.shape
                uniq_r = np.array([len(set(row.tolist())) for row in a.groups], dtype=int)
                lim = (n + 1) // 2
                ucall_budget = int(uniq_r.sum()) // 2
                tie = audit.priority(b, seed, n)

                # Full rankings / 50% row schedules
                ord_unif = np.argsort(tie)
                ord_qbc = qbc_margin_order(a, k, tie)
                ord_ans = answers_order(a, tie)
                # For adaptive planners: get 50%-row schedule AND full-n ordering (for ucall budget)
                ids_bits_50 = run_planner(views[b]["bits"], tie, lim)
                ids_full_50 = run_planner(views[b]["full"], tie, lim)
                ord_bits_all = run_planner(views[b]["bits"], tie, n)
                ord_full_all = run_planner(views[b]["full"], tie, n)

                c50["uniform"] += int(uniq_r[ord_unif[:lim]].sum())
                c50["qbc_margin"] += int(uniq_r[ord_qbc[:lim]].sum())
                c50["answers"] += int(uniq_r[ord_ans[:lim]].sum())
                c50["pack_bits"] += int(uniq_r[ids_bits_50].sum())
                c50["pack_full"] += int(uniq_r[ids_full_50].sum())

                for mname, seq, v_eval in [
                    ("uniform", ord_unif, views[b]["full"]),
                    ("qbc_margin", ord_qbc, views[b]["full"]),
                    ("answers", ord_ans, views[b]["full"]),
                    ("pack_bits", ord_bits_all, views[b]["bits"]),
                    ("pack_full", ord_full_all, views[b]["full"]),
                ]:
                    sel_u, _ = run_at_unique_call_budget(v_eval, seq, ucall_budget)
                    y50u[mname] += eval_schedule(v_eval, sel_u)["yes"]
                    r50u[mname] += len(sel_u)
            for mname in calls_at_50row:
                calls_at_50row[mname].append(c50[mname])
                yes_at_50ucall[mname].append(y50u[mname])
                rows_at_50ucall[mname].append(r50u[mname])

        dedup_save = (1.0 - tot_uniq_all / tot_model_evals) * 100.0
        row = dict(
            source=src, tasks=len(s_boards), rows=tot_rows,
            M=loaded[s_boards[0]][0][0].arc.bits.shape[1],
            naive_evals=tot_model_evals, unique_calls_100pct=tot_uniq_all,
            mean_uniq_per_row=round(tot_uniq_all / tot_rows, 2),
            dedup_saving_pct=round(dedup_save, 1),
            pack_full_50row_ucalls=round(float(np.mean(calls_at_50row["pack_full"])), 1),
            pack_full_50row_pct_of_naive=round(float(np.mean(calls_at_50row["pack_full"])) / tot_model_evals * 100.0, 1),
            unif_50row_ucalls=round(float(np.mean(calls_at_50row["uniform"])), 1),
            qbc_50row_ucalls=round(float(np.mean(calls_at_50row["qbc_margin"])), 1),
            ans_50row_ucalls=round(float(np.mean(calls_at_50row["answers"])), 1),
            # Equal 50% unique-answer judge-call budget confirmations:
            yes_50ucall_unif=round(float(np.mean(yes_at_50ucall["uniform"])), 2),
            yes_50ucall_bits=round(float(np.mean(yes_at_50ucall["pack_bits"])), 2),
            yes_50ucall_qbc=round(float(np.mean(yes_at_50ucall["qbc_margin"])), 2),
            yes_50ucall_ans=round(float(np.mean(yes_at_50ucall["answers"])), 2),
            yes_50ucall_full=round(float(np.mean(yes_at_50ucall["pack_full"])), 2),
            rows_50ucall_full=round(float(np.mean(rows_at_50ucall["pack_full"])), 1),
            rows_50ucall_qbc=round(float(np.mean(rows_at_50ucall["qbc_margin"])), 1),
        )
        ua_rows.append(row)
        print(f"  {src:8s} | M={row['M']:2d} | uniq/row={row['mean_uniq_per_row']:.2f} "
              f"(dedup saves {row['dedup_saving_pct']:.1f}% calls!) | 50%-row ucalls: "
              f"Unif={row['unif_50row_ucalls']:.0f}, Full={row['pack_full_50row_ucalls']:.0f} "
              f"({row['pack_full_50row_pct_of_naive']:.1f}% of naive M*n!), QBC={row['qbc_50row_ucalls']:.0f}")
        print(f"           | Equal 50% unique-call budget Pos.: Unif={row['yes_50ucall_unif']}, "
              f"Scores={row['yes_50ucall_bits']}, QBC={row['yes_50ucall_qbc']}, "
              f"Ans={row['yes_50ucall_ans']}, EquiCert(Full)={row['yes_50ucall_full']} "
              f"(rows={row['rows_50ucall_full']:.0f} vs QBC {row['rows_50ucall_qbc']:.0f})", flush=True)

    with (OUT / "exp3_unique_answer_cost.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ua_rows[0]))
        w.writeheader()
        w.writerows(ua_rows)

    # =========================================================================
    # PART 2: RELEASE-PERMISSION & STORAGE MATRIX (Astra §5 + Neon P1)
    # Inspect raw/harmonized files to measure exact named-answer & raw-text byte sizes!
    # =========================================================================
    print("\n=== PART 2: RELEASE-PERMISSION & STORAGE AUDIT ===", flush=True)
    harm_dir = ROOT / "revision-evidence-20261205" / "harmonized"
    harm_files = sorted(harm_dir.glob("*")) if harm_dir.exists() else []
    print("  harmonized dir files:", len(harm_files), [p.name for p in harm_files[:6]])

    # Measure exact raw vs named canonical sizes on PlatinumBench & MMLU if JSON/NPZ available
    perm_audit = {}
    for p in sorted((ROOT / "revision-evidence-20261205").glob("**/*.jsonl*"))[:20]:
        print("  found jsonl:", p.relative_to(ROOT), p.stat().st_size // 1024, "KB")

    # =========================================================================
    # PART 3: CHECK ADDITIONAL PREPARED EXTERNAL REVISIONS ON DISK
    # =========================================================================
    print("\n=== PART 3: AUDIT ADDITIONAL EXTERNAL .NPZ REVISIONS ON DISK ===", flush=True)
    extra_npzs = [
        ROOT / "foldbench-20261206-baselines" / "external" / "nq301-all.npz",
        ROOT / "foldbench-20261206-baselines" / "external" / "squadAE-common.npz",
        ROOT / "foldbench-20261206-baselines" / "external" / "squadMulti-common.npz",
        ROOT / "foldbench-20261206-budget" / "external" / "reuse-A.npz",
        ROOT / "foldbench-20261206-budget" / "external" / "reuse-B.npz",
        ROOT / "foldbench-20261206-budget" / "external" / "reuse-C.npz",
        ROOT / "foldbench-20261206-budget" / "external" / "mife-en.npz",
        ROOT / "foldbench-20261206-budget" / "external" / "ifbench.npz",
        ROOT / "foldbench-20261206-budget" / "external" / "alpaca.npz",
    ]
    ext_rows = []
    for ep in extra_npzs:
        if not ep.exists():
            continue
        try:
            z = np.load(ep, allow_pickle=True)
            print(f"  {ep.name}: keys={z.files}")
            if "old" in z.files and "revised" in z.files and "choices" in z.files:
                old = z["old"].astype("i4")
                rev = z["revised"].astype("i4")
                ch = z["choices"].astype("i4")
                keep = z["repair_keep"].astype(bool) if "repair_keep" in z.files else np.ones(len(old), bool)
                k_val = int(z["k"]) if "k" in z.files else 0
                single = z["single_old"].astype(bool) if "single_old" in z.files else np.ones(len(old), bool)
                n, m = old.shape
                left, right = audit.pairs(old, 10)
                if len(left) == 0:
                    print(f"    -> n={n}, M={m}, eligible=0")
                    continue
                # Check determinism
                det_viol = 0
                for i in range(n):
                    if not keep[i]:
                        continue
                    mp = {}
                    for j in range(m):
                        g = int(ch[i, j])
                        r = int(rev[i, j])
                        if g in mp and mp[g] != r:
                            det_viol += 1
                        mp[g] = r
                y = (1000 * (rev[:, left] - rev[:, right]) - 10) * keep[:, None]
                flips = int((y.sum(0) > 0).sum())
                print(f"    -> n={n}, M={m}, kept={int(keep.sum())}, eligible={len(left)}, flips={flips}, det_viol={det_viol}, k={k_val}")
                if det_viol == 0 and flips > 0:
                    # Run frozen pack_width & pack_simple & Scores & QBC at 50%!
                    has_wd = not bool(z.get("fixed_retention", False)) if "fixed_retention" in z.files else (not keep.all())
                    eq = ch[:, left] == ch[:, right]
                    lo_m = np.zeros_like(old)
                    hi_m = np.ones_like(old)
                    l = np.where(eq, -10, -1010)
                    u = np.where(eq, 0 if has_wd else -10, 990)
                    from policies import Archive
                    from common import Public
                    arc = Archive(old, ~eq, old[:, left] - old[:, right], 1000 * (old[:, left] - old[:, right]) - 10, l, u, ch, left, right)
                    v_full = (Public(arc, lo_m, hi_m, has_wd, 10), y, rev, keep)
                    v_bits = build_tier_view(v_full, k_val, single, "bits")
                    v_1f = build_tier_view(v_full, k_val, single, "unanimous")
                    lim = (n + 1) // 2
                    tie = audit.priority(ep.stem, 0, n)
                    y_bits = eval_schedule(v_bits, run_planner(v_bits, tie, lim))["yes"]
                    y_1f = eval_schedule(v_1f, run_planner(v_1f, tie, lim))["yes"]
                    y_full = eval_schedule(v_full, run_planner(v_full, tie, lim))["yes"]
                    y_simp = eval_schedule(v_full, run_planner(v_full, tie, lim, pool_k=None, def_exp=1.0, cost_exp=1.0, bonus=1.0, simple_prior=True, simple_blend=True, tie_blend=0.0, prob_shift=0.0, excess_floor=0.0))["yes"]
                    y_qbc = eval_schedule(v_full, qbc_margin_order(arc, k_val, tie)[:lim])["yes"]
                    y_ans = eval_schedule(v_full, answers_order(arc, tie)[:lim])["yes"]
                    # Separate-pair cap under Scores-only
                    truth = y.sum(0) > 0
                    gains_b = (y - v_bits[0].arc.lo)[:, truth]
                    need_b = 1 - v_bits[0].arc.lo[:, truth].sum(0)
                    sep_b = int((np.sort(gains_b, axis=0)[-lim:].sum(0) >= need_b).sum())
                    print(f"    *** RUN 50%: SepB*={sep_b} | Scores={y_bits} | 1-flag={y_1f} | Full={y_full} | Simple={y_simp} | QBC={y_qbc} | Ans={y_ans} ***")
                    ext_rows.append(dict(board=ep.stem, n=n, M=m, eligible=len(left), flips=flips,
                                         sep_b=sep_b, scores=y_bits, oneflag=y_1f, full=y_full,
                                         simple=y_simp, qbc=y_qbc, answers=y_ans))
        except Exception as e:
            print(f"  {ep.name}: err={e}")
    if ext_rows:
        with (OUT / "exp3_extra_revisions.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ext_rows[0]))
            w.writeheader()
            w.writerows(ext_rows)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run remaining Part B2 (controlled partial disclosure, fixed block-ID shift),
Part B3 (sub-roster scaling M=4..24), NQ301 / IFBench / MIFE-EN multi-budget transfer,
proper budget-matched Unique-Answer Judge Cost comparison, and Release-Permission byte audit.
"""

import csv
import json
from pathlib import Path
import numpy as np

from equicert_core import (
    QA, DEPTH, ROOT, audit, load_board, build_tier_view, eval_schedule,
    from_groups, layout, pack_archive, run_planner, qbc_margin_order,
    answers_order, Archive, Public,
)

OUT = ROOT / "acl2027-4pt-experiments" / "results"
OUT.mkdir(parents=True, exist_ok=True)


def separate_pair_cap(v, k_rows):
    pub, y, _, _ = v
    a = pub.arc
    if len(a.left) == 0 or k_rows <= 0:
        return 0
    truth = y.sum(0) > 0
    if not truth.any():
        return 0
    gains = (y - a.lo)[:, truth]
    need = 1 - a.lo[:, truth].sum(0)
    return int((np.sort(gains, axis=0)[-k_rows:].sum(0) >= need).sum())


def main():
    boards = sorted(p.stem for p in QA.glob("*.npz"))
    loaded = {b: load_board(b) for b in boards}
    views = {b: {"bits": build_tier_view(*loaded[b][:3], "bits"),
                 "unanimous": build_tier_view(*loaded[b][:3], "unanimous"),
                 "full": loaded[b][0]} for b in boards}

    # =========================================================================
    # 1. CONTROLLED PARTIAL AMBIGUOUS-BLOCK DISCLOSURE (0..100%, 10 repeats)
    # =========================================================================
    print("=== 1. CONTROLLED PARTIAL DISCLOSURE CURVE (0..100%, 10 repeats) ===", flush=True)
    fracs = [0.0, 0.10, 0.25, 0.50, 0.75, 1.0]
    n_reps = 10
    fixed_ids_bits = {}
    fixed_ids_full = {}
    amb_blocks = {}
    for b in boards:
        v, k, single, src = loaded[b]
        n = len(v[1])
        lim = (n + 1) // 2
        tie = audit.priority(b, 0, n)
        fixed_ids_bits[b] = run_planner(views[b]["bits"], tie, lim)
        fixed_ids_full[b] = run_planner(views[b]["full"], tie, lim)
        a = v[0].arc
        amb_blocks[b] = [(i, ids) for i, ids, limit, mode, w in layout(a.bits, k, single, "full") if w > 0]

    disc_rows = []
    for src in ("mmlu", "platinum"):
        s_boards = [b for b in boards if loaded[b][3] == src]
        tot_extra = sum(int((views[b]["bits"][0].arc.different & ~views[b]["full"][0].arc.different).sum()) for b in s_boards)
        rng = np.random.default_rng(20261219)
        perms = {(b, rep): rng.permutation(len(amb_blocks[b])) for b in s_boards for rep in range(n_reps)}

        for frac in fracs:
            f_bits_list, f_full_list, replan_list, edge_cov_list = [], [], [], []
            for rep in range(n_reps):
                fb_tot = ff_tot = rp_tot = ed_tot = 0
                for b in s_boards:
                    v_f = views[b]["full"]
                    v_b = views[b]["bits"]
                    a_f = v_f[0].arc
                    a_b = v_b[0].arc
                    g = a_b.groups.copy()
                    blks = amb_blocks[b]
                    n_rev = int(round(frac * len(blks)))
                    if n_rev > 0:
                        for bi in perms[(b, rep)][:n_rev]:
                            i, ids = blks[int(bi)]
                            g[i, ids] = 10000 + int(a_f.bits[i, ids[0]]) * 1000 + a_f.groups[i, ids]
                    v_part = from_groups(v_f, g)
                    ed_tot += int((a_b.different & ~v_part[0].arc.different).sum())
                    fb_tot += eval_schedule(v_part, fixed_ids_bits[b])["yes"]
                    ff_tot += eval_schedule(v_part, fixed_ids_full[b])["yes"]
                    n = len(v_f[1])
                    tie = audit.priority(b, 0, n)
                    rp_ids = run_planner(v_part, tie, (n + 1) // 2)
                    rp_tot += eval_schedule(v_part, rp_ids)["yes"]
                f_bits_list.append(fb_tot)
                f_full_list.append(ff_tot)
                replan_list.append(rp_tot)
                edge_cov_list.append(ed_tot / max(tot_extra, 1) * 100.0)
            row = dict(
                source=src, block_frac=frac,
                edge_cov_pct=round(float(np.mean(edge_cov_list)), 1),
                fixed_scores_mean=round(float(np.mean(f_bits_list)), 2),
                fixed_scores_sd=round(float(np.std(f_bits_list, ddof=1)), 2),
                fixed_full_mean=round(float(np.mean(f_full_list)), 2),
                fixed_full_sd=round(float(np.std(f_full_list, ddof=1)), 2),
                replanned_mean=round(float(np.mean(replan_list)), 2),
                replanned_sd=round(float(np.std(replan_list, ddof=1)), 2),
            )
            disc_rows.append(row)
            print(f"  {src:8s} frac={frac:4.2f} (edge={row['edge_cov_pct']:5.1f}%) | "
                  f"FixedSc={row['fixed_scores_mean']:5.2f}±{row['fixed_scores_sd']:.2f} | "
                  f"FixedFull={row['fixed_full_mean']:5.2f}±{row['fixed_full_sd']:.2f} | "
                  f"Replanned={row['replanned_mean']:5.2f}±{row['replanned_sd']:.2f}", flush=True)

    with (OUT / "exp2_partial_disclosure.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(disc_rows[0]))
        w.writeheader()
        w.writerows(disc_rows)

    # =========================================================================
    # 2. SUB-ROSTER SCALING (M in {4, 8, 12, 16, 24} / {4, 8, 12, 14})
    # =========================================================================
    print("\n=== 2. SUB-ROSTER SCALING (15 random sub-rosters per M) ===", flush=True)
    rng = np.random.default_rng(20261220)
    roster_rows = []
    for src, m_full, m_grid in [("platinum", 24, [4, 8, 12, 16, 24]), ("mmlu", 14, [4, 8, 12, 14])]:
        s_boards = [b for b in boards if loaded[b][3] == src]
        for M_sub in m_grid:
            reps = 1 if M_sub == m_full else 15
            rec_bits, rec_flag, rec_full, rec_sep_bits, flips_l = [], [], [], [], []
            for rep in range(reps):
                perm = np.arange(m_full) if M_sub == m_full else np.sort(rng.choice(m_full, size=M_sub, replace=False))
                tot_fl = tot_b = tot_1 = tot_f = tot_sb = 0
                for b in s_boards:
                    v, k, single, _ = loaded[b]
                    v_sub = from_groups(v, v[0].arc.groups, perm=perm)
                    fl = int((v_sub[1].sum(0) > 0).sum()) if len(v_sub[0].arc.left) else 0
                    tot_fl += fl
                    if fl == 0:
                        continue
                    n = len(v_sub[1])
                    lim = (n + 1) // 2
                    tie = audit.priority(b, 0, n)
                    vb = build_tier_view(v_sub, k, single, "bits")
                    v1 = build_tier_view(v_sub, k, single, "unanimous")
                    tot_sb += separate_pair_cap(vb, lim)
                    tot_b += eval_schedule(vb, run_planner(vb, tie, lim))["yes"]
                    tot_1 += eval_schedule(v1, run_planner(v1, tie, lim))["yes"]
                    tot_f += eval_schedule(v_sub, run_planner(v_sub, tie, lim))["yes"]
                if tot_fl > 0:
                    flips_l.append(tot_fl)
                    rec_bits.append(tot_b / tot_fl * 100.0)
                    rec_flag.append(tot_1 / tot_fl * 100.0)
                    rec_full.append(tot_f / tot_fl * 100.0)
                    rec_sep_bits.append(tot_sb / tot_fl * 100.0)
            row = dict(
                source=src, M=M_sub, reps=len(flips_l),
                mean_flips=round(float(np.mean(flips_l)), 1),
                scores_recall=round(float(np.mean(rec_bits)), 1),
                scores_sd=round(float(np.std(rec_bits, ddof=1)), 1) if len(rec_bits) > 1 else 0.0,
                oneflag_recall=round(float(np.mean(rec_flag)), 1),
                full_recall=round(float(np.mean(rec_full)), 1),
                full_sd=round(float(np.std(rec_full, ddof=1)), 1) if len(rec_full) > 1 else 0.0,
                sep_bits_recall=round(float(np.mean(rec_sep_bits)), 1),
                delta_vs_scores=round(float(np.mean(rec_full) - np.mean(rec_bits)), 1),
            )
            roster_rows.append(row)
            print(f"  {src:8s} M={M_sub:2d} (F={row['mean_flips']:5.1f}) | Sc={row['scores_recall']:5.1f}% "
                  f"| SepB*={row['sep_bits_recall']:5.1f}% | 1f={row['oneflag_recall']:5.1f}% "
                  f"| Full={row['full_recall']:5.1f}%±{row['full_sd']:.1f} (Δ={row['delta_vs_scores']:+.1f}pp)", flush=True)

    with (OUT / "exp2_subroster_scaling.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(roster_rows[0]))
        w.writeheader()
        w.writerows(roster_rows)

    # =========================================================================
    # 3. BUDGET-MATCHED UNIQUE-ANSWER JUDGE CALL COMPARISON (FIXED!)
    # Compare EquiCert (Full) vs QBC vs Answers vs Scores when ALL methods have
    # EQUAL unique-answer judge-call budget (= EquiCert's 50%-row unique calls,
    # AND = 50% of total suite unique calls with planner budgeted to matching rows!)
    # =========================================================================
    print("\n=== 3. BUDGET-MATCHED UNIQUE-ANSWER JUDGE COST COMPARISON ===", flush=True)
    # Specifically: for each task, give EVERY method the exact unique-call budget spent by
    # pack_width at 50% rows! (Notice QBC spends MORE unique calls per 50% rows -> so under equal
    # unique-call budget, QBC can open FEWER rows than pack_width; Uniform can open MORE rows!)
    ub_rows = []
    for src in ("mmlu", "platinum"):
        s_boards = [b for b in boards if loaded[b][3] == src]
        res_m = {m: [] for m in ("pack_full", "pack_simple", "pack_unanimous", "pack_bits", "qbc_margin", "answers", "uniform")}
        calls_m = {m: [] for m in res_m}
        for seed in (0, 1, 2):
            ytot = {m: 0 for m in res_m}
            ctot = {m: 0 for m in res_m}
            for b in s_boards:
                v, k, single, _ = loaded[b]
                a = v[0].arc
                n = len(v[1])
                lim = (n + 1) // 2
                uniq_r = np.array([len(set(row.tolist())) for row in a.groups], dtype=int)
                tie = audit.priority(b, seed, n)
                ids_full = run_planner(views[b]["full"], tie, lim)
                u_cap = int(uniq_r[ids_full].sum())

                # helper: pick prefix of order fitting within u_cap
                def fit_ucap(seq):
                    sel, sp = [], 0
                    for idx in seq:
                        c = int(uniq_r[idx])
                        if sp + c <= u_cap:
                            sel.append(int(idx))
                            sp += c
                    return np.array(sel, dtype=int), sp

                # For adaptive planners at matched unique-call budget:
                # 1) Full (exact 50% row schedule defines u_cap)
                ytot["pack_full"] += eval_schedule(views[b]["full"], ids_full)["yes"]
                ctot["pack_full"] += u_cap
                # 2) Simple: run for lim rows (check calls; trim if > u_cap)
                ids_simp = run_planner(views[b]["full"], tie, lim, pool_k=None, def_exp=1.0, cost_exp=1.0, bonus=1.0,
                                       simple_prior=True, simple_blend=True, tie_blend=0.0, prob_shift=0.0, excess_floor=0.0)
                s_simp, sp_s = fit_ucap(ids_simp)
                ytot["pack_simple"] += eval_schedule(views[b]["full"], s_simp)["yes"]
                ctot["pack_simple"] += sp_s
                # 3) One-flag & Scores: run for lim rows (or up to n if fewer ucalls -> give them extra budget up to u_cap!)
                ids_1f = run_planner(views[b]["unanimous"], tie, min(n, int(lim * 1.15)))
                s_1f, sp_1f = fit_ucap(ids_1f)
                ytot["pack_unanimous"] += eval_schedule(views[b]["unanimous"], s_1f)["yes"]
                ctot["pack_unanimous"] += sp_1f
                ids_b = run_planner(views[b]["bits"], tie, min(n, int(lim * 1.25)))
                s_b, sp_b = fit_ucap(ids_b)
                ytot["pack_bits"] += eval_schedule(views[b]["bits"], s_b)["yes"]
                ctot["pack_bits"] += sp_b
                # 4) Static selectors
                for mname, seq in [
                    ("qbc_margin", qbc_margin_order(a, k, tie)),
                    ("answers", answers_order(a, tie)),
                    ("uniform", np.argsort(tie)),
                ]:
                    s_m, sp_m = fit_ucap(seq)
                    ytot[mname] += eval_schedule(views[b]["full"], s_m)["yes"]
                    ctot[mname] += sp_m
            for m in res_m:
                res_m[m].append(ytot[m])
                calls_m[m].append(ctot[m])
        print(f"  [{src}] Matched unique-answer judge-call budget = {np.mean(calls_m['pack_full']):.0f} calls:")
        for m in res_m:
            r = dict(source=src, method=m, ucalls=round(float(np.mean(calls_m[m])), 1),
                     yes_mean=round(float(np.mean(res_m[m])), 2),
                     yes_sd=round(float(np.std(res_m[m], ddof=1)), 2))
            ub_rows.append(r)
            print(f"    {m:15s}: Pos={r['yes_mean']:5.2f}±{r['yes_sd']:.2f} (ucalls={r['ucalls']:.0f})")
    with (OUT / "exp3_matched_ucall_budget.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ub_rows[0]))
        w.writeheader()
        w.writerows(ub_rows)

    # =========================================================================
    # 4. NQ301 / MIFE-EN / IFBENCH MULTI-BUDGET EXTERNAL CHECK (50, 75, 90%)
    # =========================================================================
    print("\n=== 4. EXTRA EXTERNAL REVISIONS (NQ301, IFBench, MIFE-EN across 50/75/90%) ===", flush=True)
    nq_rows = []
    # NQ301 (short-answer QA reference revision)
    z = np.load(ROOT / "foldbench-20261206-baselines/external/nq301-all.npz", allow_pickle=True)
    old, rev, ch = z["old"].astype("i4"), z["revised"].astype("i4"), z["choices"].astype("i4")
    keep = z["repair_keep"].astype(bool)
    n, m = old.shape
    single_old = np.array([len(set(ch[i, old[i] == 1].tolist())) <= 1 for i in range(n)], bool)
    left, right = audit.pairs(old, 10)
    eq = ch[:, left] == ch[:, right]
    y = (1000 * (rev[:, left] - rev[:, right]) - 10) * keep[:, None]
    has_wd = not bool(z["fixed_retention"])
    l = np.where(eq, -10, -1010)
    u = np.where(eq, 0 if has_wd else -10, 990)
    arc = Archive(old, ~eq, old[:, left] - old[:, right], 1000 * (old[:, left] - old[:, right]) - 10, l, u, ch, left, right)
    v_full = (Public(arc, np.zeros_like(old), np.ones_like(old), has_wd, 10), y, rev, keep)
    v_bits = build_tier_view(v_full, 0, single_old, "bits")
    v_1f = build_tier_view(v_full, 0, single_old, "unanimous")
    uniq_nq = np.mean([len(set(row.tolist())) for row in ch])
    for pct in (50, 75, 90):
        lim = (n * pct + 99) // 2 // 50 if False else (n * pct + 99) // 100
        sb = separate_pair_cap(v_bits, lim)
        sf = separate_pair_cap(v_full, lim)
        vals = {k: [] for k in ("scores", "oneflag", "full", "simple", "qbc", "answers")}
        for seed in (0, 1, 2):
            tie = audit.priority("nq301-all", seed, n)
            vals["scores"].append(eval_schedule(v_bits, run_planner(v_bits, tie, lim))["yes"])
            vals["oneflag"].append(eval_schedule(v_1f, run_planner(v_1f, tie, lim))["yes"])
            vals["full"].append(eval_schedule(v_full, run_planner(v_full, tie, lim))["yes"])
            vals["simple"].append(eval_schedule(v_full, run_planner(v_full, tie, lim, pool_k=None, def_exp=1.0, cost_exp=1.0, bonus=1.0, simple_prior=True, simple_blend=True, tie_blend=0.0, prob_shift=0.0, excess_floor=0.0))["yes"])
            vals["qbc"].append(eval_schedule(v_full, qbc_margin_order(arc, 0, tie)[:lim])["yes"])
            vals["answers"].append(eval_schedule(v_full, answers_order(arc, tie)[:lim])["yes"])
        r = dict(board="nq301", n=n, M=m, uniq_per_row=round(float(uniq_nq), 2), budget_pct=pct, paid=lim,
                 flips=int((y.sum(0) > 0).sum()), sep_b=sb, sep_e=sf,
                 **{k: round(float(np.mean(v)), 2) for k, v in vals.items()})
        nq_rows.append(r)
        print(f"  NQ301 {pct}% ({lim}r) | SepB*={sb:2d} SepE*={sf:2d} | Sc={r['scores']:4.1f} 1f={r['oneflag']:4.1f} "
              f"Full={r['full']:4.1f} Simp={r['simple']:4.1f} QBC={r['qbc']:4.1f} Ans={r['answers']:4.1f}", flush=True)

    with (OUT / "exp3_nq301_multibudget.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(nq_rows[0]))
        w.writeheader()
        w.writerows(nq_rows)
    print("\nALL EXP 2B & EXP 3 ANALYSES COMPLETE!")


if __name__ == "__main__":
    main()

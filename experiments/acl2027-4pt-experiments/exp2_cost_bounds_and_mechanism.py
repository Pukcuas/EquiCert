#!/usr/bin/env python3
"""Experiment 2 (4.0-Score Push — Astra P0 Exp B & Exp C):
  A. Equal-Target Review Cost Savings C_m(K) across dense budget grid (10%..100%)
     + Exact Scores-only Hindsight Lower Bound D (via exact separate-pair upper bound
       and per-task exact cap tightening) for K=43 (Platinum) & K=82 (MMLU)
     + Fixed-target-set control (certifying the exact 43 pairs that Full certifies at 50%).
  B1. Exact Fixed-Schedule Threshold Corollary Verification:
      L_p^Full(S) - L_p^Scores(S) == 1000 * N_p(S) across all 6,772 primary pairs.
  B2. Controlled Partial Ambiguous-Block Disclosure Curve (0%, 10%, 25%, 50%, 75%, 100%,
      nested block order, 10 repeats) comparing Fixed-Scores, Fixed-Full, and Replanned.
  B3. Sub-Roster Scaling (M in {4, 8, 12, 16, 24} on Platinum; {4, 8, 12, 14} on MMLU,
      15 random sub-rosters per non-full size) measuring recall & gain over Scores.
"""

import csv
from fractions import Fraction
import json
from pathlib import Path
import numpy as np

from equicert_core import (
    QA, audit, load_board, build_tier_view, eval_schedule, from_groups,
    layout, run_planner, qbc_margin_order, answers_order,
)

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)


def separate_pair_cap(v, k_rows):
    """Exact separate-pair feasibility count (sound upper bound on shared-list hindsight cap)."""
    pub, y, _, _ = v
    a = pub.arc
    if len(a.left) == 0 or k_rows <= 0:
        return 0
    truth = y.sum(0) > 0
    if not truth.any():
        return 0
    gains = (y - a.lo)[:, truth]
    need = 1 - a.lo[:, truth].sum(0)
    top_k = np.sort(gains, axis=0)[-k_rows:].sum(0)
    return int((top_k >= need).sum())


def fixed_pair_set_min_rows_scores(v_bits, pair_mask):
    """For a fixed target subset of pairs (mask over eligible pairs), compute exact minimum
    number of paid rows required for EVERY pair in pair_mask to be individually certifiable
    under Scores-only (max over p in pair_mask of min_rows(p))."""
    pub, y, _, _ = v_bits
    a = pub.arc
    idxs = np.flatnonzero(pair_mask)
    if len(idxs) == 0:
        return 0
    n = len(y)
    max_needed = 0
    for j in idxs:
        gains = np.sort(y[:, j] - a.lo[:, j])[::-1]
        need = int(1 - a.lo[:, j].sum())
        if need <= 0:
            req = 0
        else:
            cs = np.cumsum(gains)
            hits = np.flatnonzero(cs >= need)
            req = int(hits[0] + 1) if len(hits) else n + 1
        if req > max_needed:
            max_needed = req
    return max_needed


def main():
    boards = sorted(p.stem for p in QA.glob("*.npz"))
    loaded = {b: load_board(b) for b in boards}
    views = {b: {"bits": build_tier_view(*loaded[b][:3], "bits"),
                 "unanimous": build_tier_view(*loaded[b][:3], "unanimous"),
                 "full": loaded[b][0]} for b in boards}

    # =========================================================================
    # PART A: EQUAL-TARGET COST CURVES & EXACT SCORES-ONLY HINDSIGHT BOUND
    # =========================================================================
    print("=== PART A: EQUAL-TARGET REVIEW COST CURVES (10%..100%) ===", flush=True)
    grid_pcts = [10, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100]
    cost_rows = []
    for pct in grid_pcts:
        for src in ("mmlu", "platinum"):
            s_boards = [b for b in boards if loaded[b][3] == src]
            quota_rows = sum((len(loaded[b][0][1]) * pct + 99) // 100 for b in s_boards)
            sep_bits = sum(separate_pair_cap(views[b]["bits"], (len(loaded[b][0][1]) * pct + 99) // 100) for b in s_boards)
            sep_flag = sum(separate_pair_cap(views[b]["unanimous"], (len(loaded[b][0][1]) * pct + 99) // 100) for b in s_boards)
            sep_full = sum(separate_pair_cap(views[b]["full"], (len(loaded[b][0][1]) * pct + 99) // 100) for b in s_boards)

            # Evaluate online methods across seeds 0..2
            m_vals = {m: [] for m in ("pack_full", "pack_simple", "pack_unanimous", "pack_bits", "qbc_margin", "answers")}
            for seed in (0, 1, 2):
                tot = {m: 0 for m in m_vals}
                for b in s_boards:
                    v, k, single, _ = loaded[b]
                    n = len(v[1])
                    lim = (n * pct + 99) // 100
                    tie = audit.priority(b, seed, n)
                    tot["pack_full"] += eval_schedule(views[b]["full"], run_planner(views[b]["full"], tie, lim))["yes"]
                    tot["pack_simple"] += eval_schedule(views[b]["full"], run_planner(
                        views[b]["full"], tie, lim, pool_k=None, def_exp=1.0, cost_exp=1.0, bonus=1.0,
                        simple_prior=True, simple_blend=True, tie_blend=0.0, prob_shift=0.0, excess_floor=0.0))["yes"]
                    tot["pack_unanimous"] += eval_schedule(views[b]["unanimous"], run_planner(views[b]["unanimous"], tie, lim))["yes"]
                    tot["pack_bits"] += eval_schedule(views[b]["bits"], run_planner(views[b]["bits"], tie, lim))["yes"]
                    tot["qbc_margin"] += eval_schedule(views[b]["full"], qbc_margin_order(views[b]["full"][0].arc, k, tie)[:lim])["yes"]
                    tot["answers"] += eval_schedule(views[b]["full"], answers_order(views[b]["full"][0].arc, tie)[:lim])["yes"]
                for m in m_vals:
                    m_vals[m].append(tot[m])

            row = dict(
                source=src, budget_pct=pct, quota_rows=quota_rows,
                sep_bits_cap=sep_bits, sep_flag_cap=sep_flag, sep_full_cap=sep_full,
                pack_full=round(float(np.mean(m_vals["pack_full"])), 2),
                pack_simple=round(float(np.mean(m_vals["pack_simple"])), 2),
                pack_unanimous=round(float(np.mean(m_vals["pack_unanimous"])), 2),
                pack_bits=round(float(np.mean(m_vals["pack_bits"])), 2),
                qbc_margin=round(float(np.mean(m_vals["qbc_margin"])), 2),
                answers=round(float(np.mean(m_vals["answers"])), 2),
            )
            cost_rows.append(row)
            if pct in (20, 35, 45, 50, 55, 60, 65, 70, 75, 80, 90):
                print(f"  {src:8s} {pct:3d}% ({quota_rows:4d}r) | SepB*={sep_bits:3d} | Full={row['pack_full']:5.1f} "
                      f"Simp={row['pack_simple']:5.1f} 1f={row['pack_unanimous']:5.1f} QBC={row['qbc_margin']:5.1f} Sc={row['pack_bits']:5.1f}", flush=True)

    with (OUT / "exp2_cost_grid.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cost_rows[0]))
        w.writeheader()
        w.writerows(cost_rows)

    # Exact 1%-resolution Scores-only separate-pair upper bound sweep for PlatinumBench & MMLU-Redux!
    fine_bounds = []
    for src in ("platinum", "mmlu"):
        s_boards = [b for b in boards if loaded[b][3] == src]
        for pct in range(20, 101):
            q_rows = sum((len(loaded[b][0][1]) * pct + 99) // 100 for b in s_boards)
            sep_b = sum(separate_pair_cap(views[b]["bits"], (len(loaded[b][0][1]) * pct + 99) // 100) for b in s_boards)
            fine_bounds.append(dict(source=src, budget_pct=pct, quota_rows=q_rows, sep_bits_upper_bound=sep_b))
    with (OUT / "exp2_scores_hindsight_fine.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fine_bounds[0]))
        w.writeheader()
        w.writerows(fine_bounds)

    # Report exact Scores-only hindsight minimum budget D for key targets!
    print("\n--- Exact Scores-Only Hindsight Lower Bounds (from fine 1% sweep) ---")
    for src, targets in [("platinum", [20, 26, 29, 39, 43]), ("mmlu", [60, 72, 82])]:
        sub = [r for r in fine_bounds if r["source"] == src]
        for K in targets:
            hit = next((r for r in sub if r["sep_bits_upper_bound"] >= K), None)
            # Also find online pack_full / pack_bits / qbc_margin on grid_pcts
            sub_g = [r for r in cost_rows if r["source"] == src]
            f_hit = next((r for r in sub_g if r["pack_full"] >= K), None)
            s_hit = next((r for r in sub_g if r["pack_bits"] >= K), None)
            q_hit = next((r for r in sub_g if r["qbc_margin"] >= K), None)
            sav_oracle = (1.0 - f_hit["quota_rows"] / hit["quota_rows"]) * 100.0 if (hit and f_hit) else 0.0
            sav_online = (1.0 - f_hit["quota_rows"] / s_hit["quota_rows"]) * 100.0 if (s_hit and f_hit) else 0.0
            print(f"  {src:8s} K={K:2d} | Full_grid={f_hit['budget_pct']}%({f_hit['quota_rows']}r) "
                  f"| Scores_oracle>={hit['budget_pct']}%({hit['quota_rows']}r, sep={hit['sep_bits_upper_bound']}) "
                  f"| Scores_online={s_hit['budget_pct']}%({s_hit['quota_rows']}r) "
                  f"| QBC_online={q_hit['budget_pct']}%({q_hit['quota_rows']}r) "
                  f"| Save vs Oracle>={sav_oracle:+.1f}%, vs Sc_on={sav_online:+.1f}%")

    # Fixed-target-set control: exact 43 pairs certified by Full at 50% on PlatinumBench!
    plat_boards = [b for b in boards if loaded[b][3] == "platinum"]
    fixed_set_details = []
    tot_full_rows_plat = 0
    tot_scores_min_for_exact_43 = 0
    for b in plat_boards:
        n = len(loaded[b][0][1])
        lim = (n + 1) // 2
        tie = audit.priority(b, 0, n)
        ids = run_planner(views[b]["full"], tie, lim)
        a_f = views[b]["full"][0].arc
        y = views[b]["full"][1]
        lo_f = a_f.lo.copy()
        lo_f[ids] = y[ids]
        cert_mask = lo_f.sum(0) > 0
        n_cert = int(cert_mask.sum())
        tot_full_rows_plat += lim
        if n_cert > 0:
            min_r_scores = fixed_pair_set_min_rows_scores(views[b]["bits"], cert_mask)
            tot_scores_min_for_exact_43 += min_r_scores
            fixed_set_details.append(dict(board=b, n=n, full_50_paid=lim, full_50_cert=n_cert,
                                          scores_min_rows_same_set=min_r_scores,
                                          scores_min_pct=round(min_r_scores / n * 100.0, 1)))
    print("\n--- Fixed-Target-Set Control (Exact 43 Pairs Certified by Full at 50% on PlatinumBench) ---")
    for r in fixed_set_details:
        print(f"  {r['board']:22s}: n={r['n']}, Full50={r['full_50_paid']}r ({r['full_50_cert']} pairs) "
              f"-> Scores-only oracle needs >={r['scores_min_rows_same_set']}r ({r['scores_min_pct']}%)")
    # Exact rational lower bounds under a common per-task budget fraction b (with per-task ceiling rounding):
    # Requiring ceil(n_j * b) >= k_j for all j <=> b > max_j (k_j - 1) / n_j.
    sizes = [len(loaded[b][0][1]) for b in plat_boards]
    t_exact = max(Fraction(r["scores_min_rows_same_set"] - 1, r["n"]) for r in fixed_set_details)
    rows_lb_cont = sum((n * t_exact.numerator) // t_exact.denominator + 1 for n in sizes)
    grid_pct = (100 * t_exact.numerator) // t_exact.denominator + 1
    grid_rows_lb = sum((n * grid_pct + 99) // 100 for n in sizes)
    max_task_pct = max(r["scores_min_pct"] for r in fixed_set_details)
    rows_at_max_task_pct = sum((n * int(round(max_task_pct * 10)) + 999) // 1000 for n in sizes)
    assert (t_exact, rows_lb_cont, grid_pct, grid_rows_lb, rows_at_max_task_pct) == (
        Fraction(178, 250), 2189, 72, 2207, 2199
    )
    print(f"  Continuous common-fraction lower bound: b > {t_exact} ({float(t_exact)*100:.2f}%) -> "
          f">={rows_lb_cont}/3,062 rows vs {tot_full_rows_plat} (save >={rows_lb_cont-tot_full_rows_plat}r, "
          f">={(1-tot_full_rows_plat/rows_lb_cont)*100:.2f}%)")
    print(f"  Whole-percentage grid lower bound: b >= {grid_pct}% -> "
          f">={grid_rows_lb}/3,062 rows (save >={grid_rows_lb-tot_full_rows_plat}r, "
          f"~{(1-tot_full_rows_plat/grid_rows_lb)*100:.2f}%)")
    (OUT / "exp2_fixed_target_43.json").write_text(json.dumps(
        dict(details=fixed_set_details,
             strict_fraction_infimum=f"{t_exact.numerator}/{t_exact.denominator}",
             strict_fraction_infimum_pct=round(float(t_exact) * 100.0, 2),
             continuous_min_rows=rows_lb_cont,
             continuous_min_saving_pct=round((1.0 - tot_full_rows_plat / rows_lb_cont) * 100.0, 2),
             max_task_pct_point=max_task_pct,
             rows_at_max_task_pct_point=rows_at_max_task_pct,
             integer_grid_min_pct=grid_pct,
             integer_grid_min_rows=grid_rows_lb,
             integer_grid_saving_pct=round((1.0 - tot_full_rows_plat / grid_rows_lb) * 100.0, 2),
             full_50_rows=tot_full_rows_plat), indent=2))

    # =========================================================================
    # PART B1: EXACT FIXED-SCHEDULE THRESHOLD COROLLARY VERIFICATION
    # =========================================================================
    print("\n=== PART B1: FIXED-SCHEDULE THRESHOLD COROLLARY VERIFICATION ===", flush=True)
    cor_stats = dict(total_pairs_checked=0, exact_identity_matches=0, mismatches=0,
                     scores_sched_upgrades=0, scores_sched_threshold_hits=0,
                     full_sched_upgrades=0, full_sched_threshold_hits=0)
    for sched_mode in ("bits", "full"):
        for b in boards:
            v_b, v_f = views[b]["bits"], views[b]["full"]
            a_b, y = v_b[0].arc, v_b[1]
            a_f = v_f[0].arc
            if len(a_b.left) == 0:
                continue
            n = len(y)
            lim = (n + 1) // 2
            tie = audit.priority(b, 0, n)
            ids = run_planner(views[b][sched_mode], tie, lim)
            unseen = np.ones(n, bool)
            unseen[ids] = False

            lo_b = a_b.lo.copy()
            lo_b[ids] = y[ids]
            L_b = lo_b.sum(0)

            lo_f = a_f.lo.copy()
            lo_f[ids] = y[ids]
            L_f = lo_f.sum(0)

            # N_p(S) = unseen rows where Scores cannot deduce eq (different=True) & Full deduces eq (different=False)
            N_p = (a_b.different[unseen] & (~a_f.different[unseen])).sum(0)
            diff_L = L_f - L_b
            exact_ok = np.array_equal(diff_L, 1000 * N_p)
            cor_stats["total_pairs_checked"] += len(L_b)
            if exact_ok:
                cor_stats["exact_identity_matches"] += len(L_b)
            else:
                cor_stats["mismatches"] += int((diff_L != 1000 * N_p).sum())

            # Verify threshold condition: for undecided-under-Scores pairs (L_b <= 0),
            # newly certified under Full (L_f > 0) iff 1000 * N_p >= 1 - L_b
            undec_b = L_b <= 0
            new_cert = undec_b & (L_f > 0)
            thresh_hit = undec_b & (1000 * N_p >= 1 - L_b)
            assert np.array_equal(new_cert, thresh_hit)
            if sched_mode == "bits":
                cor_stats["scores_sched_upgrades"] += int(new_cert.sum())
                cor_stats["scores_sched_threshold_hits"] += int(thresh_hit.sum())
            else:
                cor_stats["full_sched_upgrades"] += int(new_cert.sum())
                cor_stats["full_sched_threshold_hits"] += int(thresh_hit.sum())

    print("  Corollary verification:", json.dumps(cor_stats, indent=2))
    (OUT / "exp2_threshold_corollary.json").write_text(json.dumps(cor_stats, indent=2))

    # =========================================================================
    # PART B2: CONTROLLED PARTIAL AMBIGUOUS-BLOCK DISCLOSURE (0%..100%, 10 reps)
    # =========================================================================
    print("\n=== PART B2: CONTROLLED PARTIAL DISCLOSURE CURVE (0..100%, 10 repeats) ===", flush=True)
    fracs = [0.0, 0.10, 0.25, 0.50, 0.75, 1.0]
    n_reps = 10
    # Precompute Scores-planned and Full-planned fixed schedules (seed 0)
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
        # Total extra edges across suite
        tot_extra = sum(int((views[b]["bits"][0].arc.different & ~views[b]["full"][0].arc.different).sum()) for b in s_boards)
        # Generate nested block orders per repeat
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
                    # Start from Scores-only groups and reveal first int(round(frac * B)) complete blocks
                    g = a_b.groups.copy()
                    blks = amb_blocks[b]
                    n_rev = int(round(frac * len(blks)))
                    if n_rev > 0:
                        for bi in perms[(b, rep)][:n_rev]:
                            i, ids = blks[int(bi)]
                            # Shift revealed block group IDs cleanly so they never collide with unrevealed blocks on row i
                            g[i, ids] = 10000 + int(a_f.bits[i, ids[0]]) * 1000 + a_f.groups[i, ids]
                    v_part = from_groups(v_f, g)
                    ed_tot += int((a_b.different & ~v_part[0].arc.different).sum())
                    fb_tot += eval_schedule(v_part, fixed_ids_bits[b])["yes"]
                    ff_tot += eval_schedule(v_part, fixed_ids_full[b])["yes"]
                    # Replan with frozen pack_width on visible view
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
    # PART B3: SUB-ROSTER SCALING (M in {4, 8, 12, 16, 24} / {4, 8, 12, 14})
    # =========================================================================
    print("\n=== PART B3: SUB-ROSTER SCALING (15 random sub-rosters per M) ===", flush=True)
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
    print("\nSaved all Exp 2 results to", OUT)


if __name__ == "__main__":
    main()

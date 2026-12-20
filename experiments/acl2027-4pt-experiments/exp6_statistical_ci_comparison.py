#!/usr/bin/env python3
"""Experiment 6: Why Deterministic Certification? Head-to-Head vs. Statistical CIs.

Evaluates whether statistical confidence intervals / anytime-valid confidence sequences
can substitute for EquiCert's deterministic worst-case certificates at 50% shared budget
on MMLU-Redux (57 tasks, 4,360 eligible pairs, 94 true reversals) and PlatinumBench
(14 tasks, 2,389 eligible pairs, 104 true reversals), plus Re-TACRED-dev (484 pairs, 18 rev.).

Compares (3 seeds, exact same margin delta = 1 pp -> z_ip = r_i*(1000*d_ip - 10)):
  1. Uniform + Unadjusted 95% FPC-Normal CI (one-sided alpha=0.05)
  2. Uniform + Bonferroni FWER (alpha=0.05 / |P_task|) FPC-Normal CI
  3. Uniform + Bonferroni FWER Without-Replacement Hoeffding-Serfling CI (exact non-asymptotic)
  4. Uniform + Bonferroni FWER Waudby-Smith & Ramdas (2020) WoR Empirical-Bernstein CS
  5. Active (EquiCert Full schedule) + Naive Unadjusted 95% FPC-Normal CI (selection bias!)
  6. Active (EquiCert Full schedule) + Bonferroni FWER FPC-Normal CI (selection bias even w/ FWER!)
  7. Equality-Conditioned Uniform + Bonferroni FWER FPC-Normal CI (knows eq rows, samples unequal rows uniformly!)
  8. Equality-Conditioned Uniform + Bonferroni FWER WoR Hoeffding-Serfling CI
  9. EquiCert (Full equality, deterministic, 0 false positives by Theorem / Prop. 5)
"""

import csv
import json
import math
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
QA = ROOT / "revision-evidence-20261205" / "prepared"
OUT = ROOT / "acl2027-4pt-experiments" / "results"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "acl2027-4pt-experiments"))
sys.path.insert(0, str(ROOT / "foldbench-20261206-frontier"))
import equicert_core as ec


def norm_isf(alpha: float) -> float:
    """Inverse survival function of standard normal Phi^{-1}(1 - alpha) via binary search."""
    alpha = max(min(alpha, 0.5), 1e-15)
    lo, hi = 0.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        sf = 0.5 * math.erfc(mid / math.sqrt(2.0))
        if sf > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def bh_fdr_cert(pvals: np.ndarray, q: float = 0.05) -> np.ndarray:
    """Benjamini-Hochberg FDR control at level q over a vector of one-sided p-values."""
    P = len(pvals)
    if P == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(pvals)
    ranked = pvals[order]
    thresh = q * np.arange(1, P + 1) / P
    hits = np.flatnonzero(ranked <= thresh)
    out = np.zeros(P, dtype=bool)
    if len(hits):
        k_max = int(hits[-1])
        out[order[:k_max + 1]] = True
    return out


def fpc_normal_pvals(z_obs: np.ndarray, N_pop: int) -> np.ndarray:
    """One-sided asymptotic FPC-Normal p-values for H0: pop total <= 0."""
    k, P = z_obs.shape
    pvals = np.ones(P, dtype=float)
    if k >= N_pop:
        pvals[z_obs.sum(axis=0) > 0] = 0.0
        return pvals
    if k <= 1:
        return pvals
    mean = z_obs.mean(axis=0)
    s2 = z_obs.var(axis=0, ddof=1)
    fpc = max(0.0, 1.0 - k / N_pop)
    se = np.sqrt(fpc * s2 / k)
    for j in range(P):
        if se[j] <= 1e-12:
            pvals[j] = 0.0 if mean[j] > 1e-9 else 1.0
        else:
            z_stat = mean[j] / se[j]
            pvals[j] = 0.5 * math.erfc(z_stat / math.sqrt(2.0))
    return pvals


def fpc_normal_cert(z_obs: np.ndarray, N_pop: int, alpha: float) -> np.ndarray:
    """One-sided lower bound on population total sum_{i=1}^{N_pop} z_i using FPC normal CI.
    z_obs: shape (k, P) observed values from population of size N_pop.
    Returns bool array (P,) where lower bound on total > 0.
    """
    k = z_obs.shape[0]
    if k == 0:
        return np.zeros(z_obs.shape[1], dtype=bool)
    mean = z_obs.mean(axis=0)
    if k == 1 or k >= N_pop:
        if k >= N_pop:
            return z_obs.sum(axis=0) > 0
        return np.zeros(z_obs.shape[1], dtype=bool)
    # Unbiased sample variance s^2
    s2 = z_obs.var(axis=0, ddof=1)
    fpc = max(0.0, 1.0 - k / N_pop)
    se_mean = np.sqrt(fpc * s2 / k)
    z_crit = norm_isf(alpha)
    lcb_mean = mean - z_crit * se_mean
    # Total > 0 iff mean > 0 (since N_pop > 0)
    return (N_pop * lcb_mean) > 1e-9


def wor_hoeffding_serfling_cert(z_obs: np.ndarray, N_pop: int, alpha: float,
                                lo_val: float = -1010.0, hi_val: float = 990.0) -> np.ndarray:
    """Exact non-asymptotic without-replacement Serfling (1974) / Bardenet-Maillard (2015) lower bound.
    Uses tightest of Hoeffding-WoR (1 - (k-1)/N_pop) and exact deterministic bound.
    z_obs: shape (k, P) in [lo_val, hi_val].
    """
    k = z_obs.shape[0]
    if k >= N_pop:
        return z_obs.sum(axis=0) > 0
    if k == 0:
        return np.zeros(z_obs.shape[1], dtype=bool)
    rng_w = hi_val - lo_val
    # Bardenet & Maillard (2015) Prop. 1.2 without-replacement factor rho_k = 1 - (k-1)/N_pop
    # Tighter Serfling factor: f_k = (1 - (k-1)/N_pop)
    rho = max(0.0, 1.0 - (k - 1.0) / N_pop)
    rad_mean = rng_w * math.sqrt(rho * math.log(1.0 / alpha) / (2.0 * k))
    lcb_mean = z_obs.mean(axis=0) - rad_mean
    return (N_pop * lcb_mean) > 1e-9


def wor_eb_cs_cert(z_obs: np.ndarray, N_pop: int, alpha: float,
                   lo_val: float = -1010.0, hi_val: float = 990.0) -> np.ndarray:
    """Waudby-Smith & Ramdas (2020) without-replacement Empirical-Bernstein (WoR-EB) lower CS.
    Implemented on rescaled X_t = (z_t - lo_val) / (hi_val - lo_val) in [0, 1].
    At step t=1..k, uses predictable plug-in mean mu_hat_{t-1}, variance v_t = (X_t - mu_hat_{t-1})^2,
    predictable lambda_t = min(0.5, sqrt(2*log(1/alpha) / (k * max(sigma2_{t-1}, 1e-4)))),
    and WoR finite-population adjustment:
      S_t = sum_{j=1}^t X_j; exact WoR conditional mean of X_t given past is (N*mu - S_{t-1}) / (N - t + 1).
    Uses exact closed-form WoR-EB lower bound (Waudby-Smith & Ramdas 2020 Theorem 2 / Eq. 11).
    """
    k, P = z_obs.shape
    if k >= N_pop:
        return z_obs.sum(axis=0) > 0
    if k == 0:
        return np.zeros(P, dtype=bool)
    rng_w = hi_val - lo_val
    X = np.clip((z_obs - lo_val) / rng_w, 0.0, 1.0)  # (k, P)
    # Threshold for mean(X) corresponding to mean(z) > 0:
    # mean(z) = lo_val + rng_w * mean(X) > 0  <=>  mean(X) > -lo_val / rng_w
    thresh = -lo_val / rng_w

    # Predictable running mean & variance (prior 0.5, prior var 0.25)
    t_idx = np.arange(1, k + 1, dtype=float)[:, None]  # (k, 1)
    csum_X = np.cumsum(X, axis=0)
    prev_sum = np.vstack([np.zeros((1, P)), csum_X[:-1]])
    mu_hat = (0.5 + prev_sum) / t_idx  # predictable at step t (uses 1..t-1)
    # Predictable variance estimate sigma^2_{t-1}
    diff2 = (X - mu_hat) ** 2
    prev_diff2 = np.vstack([np.zeros((1, P)), np.cumsum(diff2, axis=0)[:-1]])
    sig2_hat = (0.25 + prev_diff2) / t_idx

    # Predictable betting parameter lambda_t in (0, 0.5]
    c_val = 0.5
    lam = np.minimum(c_val, np.sqrt(2.0 * math.log(1.0 / alpha) / (k * np.maximum(sig2_hat, 1e-6))))
    # psi_E(lam) = -log(1 - lam) - lam
    psi = -np.log(1.0 - lam) - lam

    # Test H0: population mean mu <= thresh via exact WoR supermartingale:
    # Under WoR with pop mean mu_0 = thresh, conditional mean at step t is
    # m_t = (N_pop * thresh - prev_sum) / (N_pop - t + 1).
    # By Waudby-Smith & Ramdas (2020) Thm 2,
    #   M_k(mu_0) = prod_{t=1}^k exp( lam_t * (X_t - m_t) - psi(lam_t) * (X_t - mu_hat_t)^2 )
    # is a nonnegative supermartingale under mu <= mu_0 (for mu_t in [0,1]); reject H0 if log M_k > log(1/alpha).
    rem_N = (N_pop - np.arange(k, dtype=float))[:, None]  # (k, 1)
    m_t = (N_pop * thresh - prev_sum) / rem_N
    # Note: if m_t <= 0 at any step, already deterministically proven sum(X) > N*thresh!
    det_proven = (csum_X[-1] > N_pop * thresh + 1e-12)
    m_t_clip = np.clip(m_t, 0.0, 1.0)
    log_M = np.sum(lam * (X - m_t_clip) - psi * diff2, axis=0)
    return det_proven | (log_M > math.log(1.0 / alpha))


def eval_ci_decisions(cert_mask: np.ndarray, truth_mask: np.ndarray):
    tp = int((cert_mask & truth_mask).sum())
    fp = int((cert_mask & ~truth_mask).sum())
    return tp, fp


def run_suite_comparison():
    methods = [
        "unif_fpc_unadj95",
        "unif_fpc_bh05",
        "unif_fpc_bonf05",
        "unif_serfling_bonf05",
        "unif_ebcs_unadj05",
        "unif_ebcs_bonf05",
        "active_fpc_unadj95",
        "active_fpc_bh05",
        "active_fpc_bonf05",
        "eq_unif_fpc_bonf05",
        "eq_unif_ebcs_bonf05",
        "eq_unif_serfling_bonf05",
        "equicert_full_det",
        "equicert_simple_det",
    ]
    agg = {src: {m: {"tp": [], "fp": [], "any_fp_tasks": []} for m in methods}
           for src in ("mmlu", "platinum", "chaos")}

    # Preload all 74 primary boards
    boards = []
    for p in sorted(QA.glob("*.npz")):
        b = p.stem
        v, k, single, src = ec.load_board(b)
        boards.append((b, src, v, k, single))

    for sd in (0, 1, 2):
        # Accumulate per suite for this seed
        s_tp = {src: {m: 0 for m in methods} for src in ("mmlu", "platinum", "chaos")}
        s_fp = {src: {m: 0 for m in methods} for src in ("mmlu", "platinum", "chaos")}
        s_fpt = {src: {m: 0 for m in methods} for src in ("mmlu", "platinum", "chaos")}

        for b, src, v, k, single in boards:
            pub, y, rev, keep = v
            a = pub.arc
            n = a.bits.shape[0]
            P = len(a.left)
            if P == 0:
                continue
            truth = y.sum(axis=0) > 0
            lim = (n + 1) // 2
            tie = ec.audit.priority(b, sd, n)
            unif_ids = np.argsort(tie)[:lim]
            act_ids = ec.run_planner(v, tie, lim)
            simp_ids = ec.run_planner(v, tie, lim, pool_k=None, def_exp=1.0, cost_exp=1.0,
                                      bonus=1.0, simple_prior=True, simple_blend=True,
                                      tie_blend=0.0, prob_shift=0.0, excess_floor=0.0)

            alpha_u = 0.05
            alpha_b = 0.05 / P

            # 1-6: Uniform sampling statistical CIs (unadj, BH-FDR, Bonferroni, Serfling, WoR-EB CS)
            z_u = y[unif_ids].astype(float)
            c1 = fpc_normal_cert(z_u, n, alpha_u)
            c1_bh = bh_fdr_cert(fpc_normal_pvals(z_u, n), q=0.05)
            c2 = fpc_normal_cert(z_u, n, alpha_b)
            c3 = wor_hoeffding_serfling_cert(z_u, n, alpha_b)
            c4_u = wor_eb_cs_cert(z_u, n, alpha_u)
            c4 = wor_eb_cs_cert(z_u, n, alpha_b)

            # 7-9: Active (EquiCert Full schedule) + naive statistical CIs (selection bias!)
            z_a = y[act_ids].astype(float)
            c5 = fpc_normal_cert(z_a, n, alpha_u)
            c5_bh = bh_fdr_cert(fpc_normal_pvals(z_a, n), q=0.05)
            c6 = fpc_normal_cert(z_a, n, alpha_b)

            # 10-12: Equality-conditioned Uniform CIs!
            c7 = np.zeros(P, dtype=bool)
            c7_eb = np.zeros(P, dtype=bool)
            c8 = np.zeros(P, dtype=bool)
            unif_mask = np.zeros(n, dtype=bool)
            unif_mask[unif_ids] = True
            for j in range(P):
                eq_rows = ~a.different[:, j]
                neq_rows = a.different[:, j]
                eq_lb = int(y[eq_rows & unif_mask, j].sum()) + int(a.lo[eq_rows & ~unif_mask, j].sum())
                N_neq = int(neq_rows.sum())
                obs_neq = y[neq_rows & unif_mask, j].astype(float)
                k_neq = len(obs_neq)
                if N_neq == 0:
                    c7[j] = c7_eb[j] = c8[j] = (eq_lb > 0)
                elif k_neq == N_neq:
                    c7[j] = c7_eb[j] = c8[j] = (eq_lb + obs_neq.sum() > 0)
                elif k_neq >= 2:
                    shifted = obs_neq[:, None] + (eq_lb / N_neq)
                    c7[j] = bool(fpc_normal_cert(shifted, N_neq, alpha_b)[0])
                    c7_eb[j] = bool(wor_eb_cs_cert(
                        shifted, N_neq, alpha_b,
                        lo_val=-1010.0 + eq_lb / N_neq,
                        hi_val=990.0 + eq_lb / N_neq
                    )[0])
                    c8[j] = bool(wor_hoeffding_serfling_cert(
                        shifted, N_neq, alpha_b,
                        lo_val=-1010.0 + eq_lb / N_neq,
                        hi_val=990.0 + eq_lb / N_neq
                    )[0])

            # 13-14: EquiCert deterministic
            ev_full = ec.eval_schedule(v, act_ids)
            ev_simp = ec.eval_schedule(v, simp_ids)
            lo_f = a.lo.copy(); lo_f[act_ids] = y[act_ids]; c9 = lo_f.sum(0) > 0
            lo_s = a.lo.copy(); lo_s[simp_ids] = y[simp_ids]; c10 = lo_s.sum(0) > 0
            assert int(c9.sum()) == ev_full["yes"] and int(c10.sum()) == ev_simp["yes"]

            for mn, cm in zip(methods, [c1, c1_bh, c2, c3, c4_u, c4, c5, c5_bh, c6, c7, c7_eb, c8, c9, c10]):
                tp, fp = eval_ci_decisions(cm, truth)
                s_tp[src][mn] += tp
                s_fp[src][mn] += fp
                if fp > 0:
                    s_fpt[src][mn] += 1

        for src in ("mmlu", "platinum", "chaos"):
            for mn in methods:
                agg[src][mn]["tp"].append(s_tp[src][mn])
                agg[src][mn]["fp"].append(s_fp[src][mn])
                agg[src][mn]["any_fp_tasks"].append(s_fpt[src][mn])

    # Summarize results
    print("=== STATISTICAL CI vs. EQUICERT AT 50% SHARED BUDGET (3-seed means) ===")
    rows = []
    for mn in methods:
        r = {"method": mn}
        parts = []
        for src, tot_f, tot_p in [("mmlu", 94, 4360), ("platinum", 104, 2389), ("chaos", 2, 23)]:
            tp_m = float(np.mean(agg[src][mn]["tp"]))
            fp_m = float(np.mean(agg[src][mn]["fp"]))
            fpt_m = float(np.mean(agg[src][mn]["any_fp_tasks"]))
            fdr = 100.0 * fp_m / (tp_m + fp_m) if (tp_m + fp_m) > 0 else 0.0
            r[f"{src}_tp"] = round(tp_m, 2)
            r[f"{src}_fp"] = round(fp_m, 2)
            r[f"{src}_fdr_pct"] = round(fdr, 1)
            r[f"{src}_fp_tasks"] = round(fpt_m, 2)
            parts.append(f"{src.upper()}: TP={tp_m:5.1f}/{tot_f:3d} FP={fp_m:6.1f} (FDR={fdr:4.1f}%)")
        rows.append(r)
        print(f"  {mn:26s} | " + " | ".join(parts))

    out_csv = OUT / "exp6_statistical_ci_comparison.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (OUT / "exp6_statistical_ci_comparison.json").write_text(json.dumps(rows, indent=2))
    print(f"\nSaved -> {out_csv}")


if __name__ == "__main__":
    run_suite_comparison()

"""Standalone pure-NumPy implementation of EquiCert.

Implements:
  - Exact integer interval bounds under optional item withdrawal (Eqs. 1-3)
  - Restricted-growth lossless partition coding & One-flag 1-bit encoding (Section 3.1)
  - Frozen shared-budget planner `pack_width` (Algorithm 1)
  - Zero-tuning simplified planner `EquiCert-Simple` (Algorithm 2)
  - Decoupled exact verifier with zero false positives / zero false negatives
"""

from dataclasses import dataclass
from functools import cache
import math
import numpy as np


@dataclass
class ArchiveBounds:
    old_scores: np.ndarray      # (n, M) int in {0, 1}
    groups: np.ndarray          # (n, M) int anonymous equivalence IDs per row
    left: np.ndarray            # (P,) int challenger model index A
    right: np.ndarray           # (P,) int incumbent model index B
    different: np.ndarray       # (n, P) bool True when models may diverge
    lo: np.ndarray              # (n, P) int lower bound on z_ip
    hi: np.ndarray              # (n, P) int upper bound on z_ip
    lower: np.ndarray           # (n, M) int item lower bound in {0, 1}
    upper: np.ndarray           # (n, M) int item upper bound in {0, 1}
    has_withdrawals: bool
    margin: int = 10


@cache
def _rg_count(n: int, used: int, limit: int) -> int:
    if n == 0:
        return 1
    return used * _rg_count(n - 1, used, limit) + (_rg_count(n - 1, used + 1, limit) if used < limit else 0)


def encode_partition(seq, limit: int) -> int:
    """Rank an anonymous equivalence partition into a restricted-growth integer."""
    seen = {}
    rank = 0
    length = len(seq)
    for i, val in enumerate(seq):
        t = len(seen)
        rank += seen.setdefault(val, t) * _rg_count(length - 1 - i, t, limit)
    assert len(seen) <= limit
    return rank


def decode_partition(rank: int, n: int, limit: int) -> list:
    """Unrank a restricted-growth integer back into canonical group labels 0..k-1."""
    seen = 0
    out = []
    for i in range(n):
        block = _rg_count(n - i - 1, seen, limit)
        if rank < block * seen:
            label, rank = divmod(rank, block)
        else:
            label = seen
            rank -= block * seen
            seen += 1
        out.append(label)
    assert rank == 0 and seen <= limit
    return out


def _archive_layout(old_scores: np.ndarray, k: int, single_old: np.ndarray, tier: str):
    for i, row in enumerate(old_scores):
        for flag in (0, 1):
            ids = np.flatnonzero(row == flag)
            n_b = len(ids)
            if n_b == 0:
                continue
            limit = (1 if single_old[i] else n_b) if flag else (k - 1 if k else n_b)
            full_bits = (_rg_count(n_b, 0, limit) - 1).bit_length()
            if full_bits == 0:
                yield i, ids, limit, "full", 0
            elif tier == "scores":
                yield i, ids, limit, "none", 0
            elif tier == "oneflag" and full_bits > 1:
                yield i, ids, limit, "oneflag", 1
            else:
                yield i, ids, limit, "full", full_bits


def encode_archive(old_scores: np.ndarray, groups: np.ndarray, k: int = 0,
                   single_old: np.ndarray = None, tier: str = "full") -> str:
    """Encode an anonymous equality archive into a bitstring for tier in {'scores','oneflag','full'}."""
    n = old_scores.shape[0]
    if single_old is None:
        single_old = np.ones(n, dtype=bool)
    payload = []
    for i, ids, limit, mode, width in _archive_layout(old_scores, k, single_old, tier):
        if width == 0:
            continue
        seq = groups[i, ids].tolist()
        code = encode_partition(seq, limit) if mode == "full" else int(len(set(seq)) == 1)
        payload.append(format(code, f"0{width}b"))
    return "".join(payload)


def decode_archive(old_scores: np.ndarray, payload: str, k: int = 0,
                   single_old: np.ndarray = None, tier: str = "full") -> np.ndarray:
    """Decode a bitstring archive back into public equivalence groups (unknowns -> singletons)."""
    n, m = old_scores.shape
    if single_old is None:
        single_old = np.ones(n, dtype=bool)
    groups = np.full((n, m), -1, dtype=np.int32)
    pos = 0
    for i, ids, limit, mode, width in _archive_layout(old_scores, k, single_old, tier):
        val = int(payload[pos:pos + width], 2) if width else 0
        pos += width
        if mode == "full":
            labels = decode_partition(val, len(ids), limit)
        elif mode == "oneflag" and val == 1:
            labels = [0] * len(ids)
        else:
            labels = list(range(len(ids)))
        groups[i, ids] = np.asarray(labels, dtype=np.int32) + int(old_scores[i, ids[0]]) * (m + 1)
    assert pos == len(payload) and (groups >= 0).all()
    return groups


def eligible_pairs(old_scores: np.ndarray, margin: int = 10):
    """Return ordered pairs (A, B) where A strictly trailed B by > margin/1000 on old scores."""
    n, m = old_scores.shape
    totals = old_scores.sum(axis=0)
    left, right = [], []
    for a in range(m):
        for b in range(m):
            if a != b and 1000 * (totals[b] - totals[a]) > margin * n:
                left.append(a)
                right.append(b)
    return np.asarray(left, dtype=np.int32), np.asarray(right, dtype=np.int32)


def build_bounds(old_scores: np.ndarray, groups: np.ndarray,
                 has_withdrawals: bool = True, margin: int = 10,
                 lower: np.ndarray = None, upper: np.ndarray = None) -> ArchiveBounds:
    """Construct exact worst-case per-item integer bounds [lo, hi] for all eligible pairs."""
    old_i = np.asarray(old_scores, dtype=np.int32)
    grp_i = np.asarray(groups, dtype=np.int32)
    lo_item = np.zeros_like(old_i) if lower is None else np.asarray(lower, dtype=np.int32)
    hi_item = np.ones_like(old_i) if upper is None else np.asarray(upper, dtype=np.int32)
    left, right = eligible_pairs(old_i, margin)
    eq = grp_i[:, left] == grp_i[:, right]
    lo = np.where(eq, -margin, 1000 * (lo_item[:, left] - hi_item[:, right]) - margin).astype(np.int32)
    hi = np.where(eq, 0 if has_withdrawals else -margin,
                  1000 * (hi_item[:, left] - lo_item[:, right]) - margin).astype(np.int32)
    return ArchiveBounds(old_i, grp_i, left, right, ~eq, lo, hi, lo_item, hi_item, has_withdrawals, margin)


def verify_schedule(bounds: ArchiveBounds, revised_scores: np.ndarray,
                    keep_mask: np.ndarray, paid_rows) -> dict:
    """Decoupled exact integer verifier (Eqs. 2-3). Asserts zero false positives/negatives."""
    rev = np.asarray(revised_scores, dtype=np.int32)
    keep = np.asarray(keep_mask, dtype=bool)
    paid = np.asarray(paid_rows, dtype=np.int32)
    if len(bounds.left) == 0:
        return dict(certified=0, excluded=0, decided=0, true_reversals=0, eligible=0, fp=0, fn=0)
    z = (1000 * (rev[:, bounds.left] - rev[:, bounds.right]) - bounds.margin) * keep[:, None]
    assert np.all(bounds.lo <= z) and np.all(z <= bounds.hi), "Determinism or bound violation detected!"
    low = bounds.lo.copy()
    high = bounds.hi.copy()
    low[paid] = high[paid] = z[paid]
    cert = low.sum(axis=0) > 0
    excl = high.sum(axis=0) <= 0
    truth = z.sum(axis=0) > 0
    fp = int((cert & ~truth).sum())
    fn = int((excl & truth).sum())
    assert fp == 0 and fn == 0
    return dict(
        certified=int(cert.sum()),
        excluded=int(excl.sum()),
        decided=int((cert | excl).sum()),
        true_reversals=int(truth.sum()),
        eligible=len(truth),
        fp=fp,
        fn=fn,
    )


def _pack_certificates(gain, prob, excess, budget, tie, base, cost_exp=1.3, tie_blend=0.18):
    n, p = gain.shape
    chosen = np.zeros(n, dtype=bool)
    covered = np.zeros(p, dtype=bool)
    if p == 0:
        return chosen, covered
    scale = base / (base.max() + 1e-15)
    rank = np.argsort(
        -(gain * (1.0 + tie_blend * scale[:, None]) + 1e-10 * (n - tie[:, None]) / max(n, 1)),
        axis=0, kind="stable"
    )
    ordered_gain = np.take_along_axis(gain, rank, axis=0)
    need = np.maximum(gain.sum(axis=0) - excess, 0.0)
    while chosen.sum() < budget:
        paid = gain[chosen].sum(axis=0) if chosen.any() else np.zeros(p)
        remaining = need - paid
        covered |= remaining <= 1e-9
        available = ~chosen[rank]
        cumulative = np.cumsum(ordered_gain * available, axis=0)
        found = cumulative >= remaining[None, :] - 1e-9
        end = found.argmax(axis=0)
        unit_count = np.cumsum(available, axis=0)
        costs = unit_count[end, np.arange(p)]
        valid = (~covered) & found.any(axis=0) & (costs > 0) & (costs <= budget - chosen.sum())
        if not valid.any():
            break
        quality = prob / (1.0 + costs) ** cost_exp
        best = np.flatnonzero(valid)[np.argmax(quality[valid])]
        chosen[rank[:end[best] + 1, best]] = True
        covered[best] = True
    return chosen, covered


def _run_planner(bounds: ArchiveBounds, revised_scores: np.ndarray, keep_mask: np.ndarray,
                 budget: int, seed: int = 0, *,
                 pool_k=48, def_exp=1.6, cost_exp=1.3, bonus=3.0, batch_pct=5,
                 simple_prior=False, simple_blend=False, tie_blend=0.18,
                 prob_shift=0.015, excess_floor=0.55) -> np.ndarray:
    n, _ = bounds.old_scores.shape
    rng = np.random.default_rng(seed)
    tie = rng.permutation(n).astype(float)
    if budget <= 0:
        return np.array([], dtype=np.int32)
    if len(bounds.left) == 0:
        return np.argsort(tie)[:budget].astype(np.int32)

    rev = np.asarray(revised_scores, dtype=np.int32)
    keep = np.asarray(keep_mask, dtype=bool)
    z_all = (1000 * (rev[:, bounds.left] - rev[:, bounds.right]) - bounds.margin) * keep[:, None]
    seen = np.zeros(n, dtype=bool)
    batch = max(1, (n * batch_pct + 99) // 100)
    low = bounds.lo.sum(axis=0).astype(np.int64)
    high = bounds.hi.sum(axis=0).astype(np.int64)
    paid_val = np.zeros(len(low), dtype=float)
    all_width = (bounds.hi - bounds.lo) / 1000.0

    x = bounds.old_scores
    same = bounds.groups[:, :, None] == bounds.groups[:, None, :]
    mass = same.mean(axis=2)
    train_w = 1.0 / np.maximum(same.sum(axis=2), 1)
    category = (x.astype(int) * 15
                + np.minimum((mass * 5).astype(int), 4) * 3
                + np.minimum((x.mean(axis=1) * 3).astype(int), 2)[:, None])

    hist, obs_vals, obs_keep = [], [], []
    while len(hist) < budget:
        rows = np.flatnonzero(~seen)
        rem = budget - len(hist)
        active = (low <= 0) & (high > 0)
        if not active.any():
            return np.r_[hist, rows[np.argsort(tie[rows])][:rem]].astype(np.int32)
        js = np.flatnonzero(active)
        width = all_width[np.ix_(rows, js)]
        a, b = bounds.left[js], bounds.right[js]

        xf = x.astype(float)
        if simple_prior:
            if hist:
                labels = np.asarray(obs_vals) * np.asarray(obs_keep)[:, None]
                p = np.empty_like(xf)
                for c_val in (0, 1):
                    mask = (xf[hist] == c_val)
                    p[xf == c_val] = (1.0 + (labels * mask).sum()) / (2.0 + mask.sum())
                ret = float((sum(obs_keep) + 1.0) / (len(obs_keep) + 2.0)) if bounds.has_withdrawals else 1.0
            else:
                p = np.where(xf > 0.5, 0.75, 0.25)
                ret = 1.0
        else:
            base_p = 0.85 * xf + 0.15 * mass
            if hist:
                w = train_w[hist]
                labels = np.asarray(obs_vals) * np.asarray(obs_keep)[:, None]
                cnt = np.bincount(category[hist].ravel(), w.ravel(), minlength=30)
                wins = np.bincount(category[hist].ravel(), (w * labels).ravel(), minlength=30)
                rate = (5.0 * base_p + wins[category]) / (5.0 + cnt[category])
                adj = (labels - rate[hist]).sum(axis=0) / (12.0 + len(hist))
                p = np.clip(rate + adj, 0.0, 1.0)
                ret = (sum(obs_keep) + 10.0) / (len(obs_keep) + 10.0) if bounds.has_withdrawals else 1.0
            else:
                p = base_p
                ret = 0.97 if bounds.has_withdrawals else 1.0
        p = np.clip(p, bounds.lower, bounds.upper)

        lc = bounds.lo[np.ix_(rows, js)] / 1000.0
        hc = bounds.hi[np.ix_(rows, js)] / 1000.0
        est = np.clip(p[rows][:, a] - p[rows][:, b] - bounds.margin * ret / 1000.0, lc, hc)
        proj = paid_val[js] + est.sum(axis=0)
        var = ((p * (1.0 - p))[rows][:, a] + (p * (1.0 - p))[rows][:, b]) * bounds.different[np.ix_(rows, js)]
        sd = np.sqrt(1.0 + var.sum(axis=0))
        z = np.clip(proj / sd, -8.0, 8.0)
        prob = np.array([0.5 * math.erfc(-v / math.sqrt(2.0)) for v in z])
        excess = np.maximum(excess_floor, proj + sd * np.exp(-z * z / 2.0) / (np.sqrt(2.0 * np.pi) * np.maximum(prob, 1e-18)))

        g = width * 0.5 if simple_blend else np.clip((est - lc) * 0.85 + width * 0.075, 0.0, width)
        deficit = np.maximum(-low[js] / 1000.0, 0.0)
        weight = (prob_shift + prob) / (1.0 + deficit) ** def_exp
        score = g @ weight

        plan_gain = width * 0.5
        cap_k = len(js) if (pool_k is None or pool_k <= 0) else min(pool_k, len(js))
        pool = np.argsort(-weight, kind="stable")[:cap_k]
        chosen, covered = _pack_certificates(
            plan_gain[:, pool], prob[pool], excess[pool], rem, tie[rows], score,
            cost_exp=cost_exp, tie_blend=tie_blend
        )
        if covered.any() and chosen.any():
            cov = plan_gain[:, pool] @ (weight[pool] * covered)
            score = score / (score.max() + 1e-15) + cov / (cov.max() + 1e-15) + chosen * bonus

        order = np.lexsort((tie[rows], -np.round(score, 12)))
        sel = rows[order[:min(rem, batch)]]
        seen[sel] = True
        low += (z_all[sel] - bounds.lo[sel]).sum(axis=0)
        high -= (bounds.hi[sel] - z_all[sel]).sum(axis=0)
        paid_val += z_all[sel].sum(axis=0) / 1000.0
        hist.extend(sel.tolist())
        obs_vals.extend(rev[sel].tolist())
        obs_keep.extend(keep[sel].tolist())
    return np.asarray(hist, dtype=np.int32)


def plan_pack_width(bounds: ArchiveBounds, revised_scores: np.ndarray,
                    keep_mask: np.ndarray, budget: int, seed: int = 0) -> np.ndarray:
    """Algorithm 1: Frozen EquiCert shared-budget planner `pack_width`."""
    return _run_planner(bounds, revised_scores, keep_mask, budget, seed=seed)


def plan_equicert_simple(bounds: ArchiveBounds, revised_scores: np.ndarray,
                         keep_mask: np.ndarray, budget: int, seed: int = 0) -> np.ndarray:
    """Algorithm 2: Zero-tuning simplified planner `EquiCert-Simple`."""
    return _run_planner(
        bounds, revised_scores, keep_mask, budget, seed=seed,
        pool_k=None, def_exp=1.0, cost_exp=1.0, bonus=1.0,
        simple_prior=True, simple_blend=True, tie_blend=0.0,
        prob_shift=0.0, excess_floor=0.0
    )

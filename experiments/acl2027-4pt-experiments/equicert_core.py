#!/usr/bin/env python3
"""Pure-NumPy EquiCert core module (zero scipy dependency).
Matches foldbench-20261213-tables/extend.py and foldbench-20261206-frontier/frontier.py bit-for-bit.
"""

from functools import cache
import math
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
QA = ROOT / "revision-evidence-20261205" / "prepared"
DEPTH = ROOT / "foldbench-20261213-depth"

sys.path.insert(0, str(ROOT / "foldbench-20261206-frontier"))
sys.path.insert(0, str(ROOT / "foldbench-20261206-budget"))

from common import Ledger, Public, audit, development, ordered
from policies import Archive


@cache
def number(n, used, k):
    if n == 0:
        return 1
    return used * number(n - 1, used, k) + (number(n - 1, used + 1, k) if used < k else 0)


def code(seq, limit):
    seen = {}
    x = 0
    for i, v in enumerate(seq):
        t = len(seen)
        x += seen.setdefault(v, t) * number(len(seq) - 1 - i, t, limit)
    assert len(seen) <= limit
    return x


def decode(x, n, limit):
    seen = 0
    out = []
    for i in range(n):
        block = number(n - i - 1, seen, limit)
        if x < block * seen:
            z, x = divmod(x, block)
        else:
            z = seen
            x -= block * seen
            seen += 1
        out.append(z)
    assert x == 0 and seen <= limit
    return out


def layout(bits, k, single, kind):
    for i, old in enumerate(bits):
        for flag in (0, 1):
            ids = np.flatnonzero(old == flag)
            n = len(ids)
            if n == 0:
                continue
            limit = (1 if single[i] else n) if flag else (k - 1 if k else n)
            full = (number(n, 0, limit) - 1).bit_length()
            if not full:
                yield i, ids, limit, "full", 0
            elif kind == "bits":
                yield i, ids, limit, "none", 0
            elif kind == "unanimous" and full > 1:
                yield i, ids, limit, kind, 1
            elif kind in ("first", "largest") and full > n:
                yield i, ids, limit, kind, n
            else:
                yield i, ids, limit, "full", full


def pack_archive(bits, k, single, answers, kind):
    payload = []
    for i, ids, limit, mode, w in layout(bits, k, single, kind):
        if not w:
            continue
        seq = answers[i, ids].tolist()
        if mode == "full":
            s = code(seq, limit)
        elif mode == "unanimous":
            s = int(len(set(seq)) == 1)
        else:
            anchor = seq[0] if mode == "first" else max(seq, key=seq.count)
            s = sum(int(a == anchor) << j for j, a in enumerate(seq))
        assert 0 <= s < (1 << w)
        payload.append(format(s, f"0{w}b"))
    return "".join(payload)


def unpack(bits, k, single, payload, kind):
    groups = np.full_like(bits, -1, dtype="i4")
    pos = 0
    for i, ids, limit, mode, w in layout(bits, k, single, kind):
        u = int(payload[pos:pos + w], 2) if w else 0
        pos += w
        if mode == "full":
            lab = decode(u, len(ids), limit)
        elif mode == "unanimous" and u:
            lab = [0] * len(ids)
        elif mode in ("first", "largest"):
            lab = [0 if (u >> j) & 1 else j + 1 for j in range(len(ids))]
        else:
            lab = list(range(len(ids)))
        groups[i, ids] = np.asarray(lab) + int(bits[i, ids[0]]) * (bits.shape[1] + 1)
    assert pos == len(payload) and (groups >= 0).all()
    return groups


def from_groups(v, groups, perm=None):
    pub, y, new, keep = v
    a = pub.arc
    if perm is None:
        perm = np.arange(new.shape[1])
    old = a.bits[:, perm].astype("i4")
    lo = pub.lower[:, perm].astype("i4")
    hi = pub.upper[:, perm].astype("i4")
    x = groups[:, perm]
    new = new[:, perm].astype("i4")
    left, right = audit.pairs(old, 10)
    diff = old[:, left] - old[:, right]
    eq = x[:, left] == x[:, right]
    l = np.where(eq, -10, 1000 * (lo[:, left] - hi[:, right]) - 10)
    u = np.where(eq, 0 if pub.has_withdrawals else -10, 1000 * (hi[:, left] - lo[:, right]) - 10)
    arc = Archive(old, ~eq, diff, 1000 * diff - 10, l, u, x, left, right)
    val = (1000 * (new[:, left] - new[:, right]) - 10) * keep[:, None]
    assert np.all(l <= val) and np.all(val <= u)
    return Public(arc, lo, hi, pub.has_withdrawals, 10), val, new, keep


def load_board(board: str):
    is_ext = board == "wanli" or board.startswith("wanli-")
    path = (DEPTH if is_ext else QA) / f"{board}.npz"
    f = np.load(path)
    v = development(path, 10)
    k = int(f["k"])
    n = len(v[1])
    single = np.ones(n, bool) if k else f["single_old"].astype(bool)
    src = "wanli" if is_ext else board.split("-")[0]
    return v, k, single, src


def build_tier_view(v, k, single, tier: str):
    a = v[0].arc
    if tier == "full":
        return v
    payload = pack_archive(a.bits, k, single, a.groups, tier)
    g = unpack(a.bits, k, single, payload, tier)
    return from_groups(v, g)


def eval_schedule(v, ids):
    pub, y, _, _ = v
    a = pub.arc
    if len(a.left) == 0:
        return dict(yes=0, decided=0, flips=0, eligible=0, fp=0, fn=0)
    low, high = a.lo.copy(), a.hi.copy()
    low[ids] = high[ids] = y[ids]
    pos = low.sum(0) > 0
    neg = high.sum(0) <= 0
    truth = y.sum(0) > 0
    fp = int((pos & ~truth).sum())
    fn = int((neg & truth).sum())
    assert fp == 0 and fn == 0
    return dict(yes=int(pos.sum()), decided=int((pos | neg).sum()),
                flips=int(truth.sum()), eligible=len(truth), fp=fp, fn=fn)


def posterior_inputs(pub):
    arc = pub.arc
    x = arc.bits
    same = arc.groups[:, :, None] == arc.groups[:, None, :]
    mass = same.mean(2)
    weights = 1.0 / np.maximum(same.sum(2), 1)
    category = (x.astype(int) * 15
                + np.minimum((mass * 5).astype(int), 4) * 3
                + np.minimum((x.mean(1) * 3).astype(int), 2)[:, None])
    return mass, weights, category


def predict_rates(pub, rows, observed, kept, weights, mass, category, simple_prior=False):
    arc = pub.arc
    x = arc.bits.astype(float)
    if simple_prior:
        if len(rows):
            labels = observed * kept[:, None]
            p = np.empty_like(x)
            for c_val in (0, 1):
                mask_obs = (x[rows] == c_val)
                rate = (1.0 + (labels * mask_obs).sum()) / (2.0 + mask_obs.sum())
                p[x == c_val] = rate
            retention = float((kept.sum() + 1.0) / (len(kept) + 2.0)) if pub.has_withdrawals else 1.0
        else:
            p = np.where(x > 0.5, 0.75, 0.25)
            retention = 1.0
        return np.clip(p, pub.lower, pub.upper), retention

    base = 0.85 * x + 0.15 * mass
    if len(rows):
        w = weights[rows]
        labels = observed * kept[:, None]
        cnt = np.bincount(category[rows].ravel(), w.ravel(), minlength=30)
        wins = np.bincount(category[rows].ravel(), (w * labels).ravel(), minlength=30)
        rate = (5.0 * base + wins[category]) / (5.0 + cnt[category])
        adjustment = (labels - rate[rows]).sum(0) / (12.0 + len(rows))
        p = np.clip(rate + adjustment, 0.0, 1.0)
        retention = (kept.sum() + 10.0) / (len(kept) + 10.0) if pub.has_withdrawals else 1.0
    else:
        p = base
        retention = 0.97 if pub.has_withdrawals else 1.0
    return np.clip(p, pub.lower, pub.upper), retention


def pack_certificates(gain, prob, excess, budget, tie, base, cost_exp=1.3, tie_blend=0.18):
    n, p = gain.shape
    chosen = np.zeros(n, bool)
    covered = np.zeros(p, bool)
    if not p:
        return chosen, covered
    scale = base / (base.max() + 1e-15)
    rank = np.argsort(-(gain * (1.0 + tie_blend * scale[:, None]) + 1e-10 * (n - tie[:, None]) / max(n, 1)),
                      axis=0, kind="stable")
    ordered_gain = np.take_along_axis(gain, rank, axis=0)
    total = gain.sum(0)
    need = np.maximum(total - excess, 0.0)
    while chosen.sum() < budget:
        paid = gain[chosen].sum(0) if chosen.any() else np.zeros(p)
        remaining = need - paid
        covered |= remaining <= 1e-9
        available = ~chosen[rank]
        cumulative = np.cumsum(ordered_gain * available, axis=0)
        found = cumulative >= remaining[None, :] - 1e-9
        end = found.argmax(0)
        unit_count = np.cumsum(available, axis=0)
        costs = unit_count[end, np.arange(p)]
        valid = (~covered) & found.any(0) & (costs > 0) & (costs <= budget - chosen.sum())
        if not valid.any():
            break
        quality = prob / (1.0 + costs) ** cost_exp
        best = np.flatnonzero(valid)[np.argmax(quality[valid])]
        ids = rank[:end[best] + 1, best]
        chosen[ids] = True
        covered[best] = True
    return chosen, covered


def run_planner(v, tie, budget, *,
                pool_k=48, def_exp=1.6, cost_exp=1.3, bonus=3.0, batch_pct=5,
                simple_prior=False, simple_blend=False, tie_blend=0.18, prob_shift=0.015,
                excess_floor=0.55):
    pub, y, grades, keep = v
    arc = pub.arc
    n = len(tie)
    if budget <= 0:
        return np.array([], dtype="i4")
    if len(arc.left) == 0:
        return np.argsort(tie)[:budget].astype("i4")
    ledger = Ledger(y, grades, keep)
    batch = max(1, (n * batch_pct + 99) // 100)
    low = arc.lo.sum(0).astype("i8")
    high = arc.hi.sum(0).astype("i8")
    paid_value = np.zeros(len(low), float)
    different = arc.different
    all_width = (arc.hi - arc.lo) / 1000.0
    mass, train_weight, category = posterior_inputs(pub)
    hist, values, keeps = [], [], []

    while len(hist) < budget:
        rows = np.flatnonzero(~ledger.seen)
        k = budget - len(hist)
        active = (low <= 0) & (high > 0)
        if not active.any():
            return np.r_[hist, rows[np.argsort(tie[rows])][:k]].astype("i4")
        js = np.flatnonzero(active)
        width = all_width[np.ix_(rows, js)]
        a, b = arc.left[js], arc.right[js]
        p, ret = predict_rates(pub, np.array(hist, dtype=int), np.array(values),
                               np.array(keeps, dtype=bool), train_weight, mass, category,
                               simple_prior=simple_prior)
        lc = arc.lo[np.ix_(rows, js)] / 1000.0
        hc = arc.hi[np.ix_(rows, js)] / 1000.0
        estimated = np.clip(p[rows][:, a] - p[rows][:, b] - pub.margin * ret / 1000.0, lc, hc)
        projected = paid_value[js] + estimated.sum(0)
        variances = p * (1.0 - p)
        variance = ((variances[rows][:, a] + variances[rows][:, b]) * different[np.ix_(rows, js)]).sum(0)
        sd = np.sqrt(1.0 + variance)
        z = np.clip(projected / sd, -8.0, 8.0)
        prob = np.array([0.5 * math.erfc(-val / math.sqrt(2.0)) for val in z])
        excess = np.maximum(excess_floor, projected + sd * np.exp(-z * z / 2.0) / (np.sqrt(2.0 * np.pi) * np.maximum(prob, 1e-18)))

        if simple_blend:
            g = width * 0.5
        else:
            g = np.clip((estimated - lc) * 0.85 + width * 0.075, 0.0, width)
        deficit = np.maximum(-low[js] / 1000.0, 0.0)
        weight = (prob_shift + prob) / (1.0 + deficit) ** def_exp
        score = g @ weight

        planning_gain = width * 0.5
        cap_k = len(js) if (pool_k is None or pool_k <= 0) else min(pool_k, len(js))
        pool = np.argsort(-weight, kind="stable")[:cap_k]
        chosen, covered = pack_certificates(planning_gain[:, pool], prob[pool], excess[pool],
                                            k, tie[rows], score, cost_exp=cost_exp, tie_blend=tie_blend)
        if covered.any() and chosen.any():
            coverage = planning_gain[:, pool] @ (weight[pool] * covered)
            score = score / (score.max() + 1e-15) + coverage / (coverage.max() + 1e-15) + chosen * bonus

        local_order = ordered(score, tie[rows])
        sel = rows[local_order[:min(k, batch)]]
        truth, fresh, kp = ledger.buy(sel)
        low += (truth - arc.lo[sel]).sum(0)
        high -= (arc.hi[sel] - truth).sum(0)
        paid_value += truth.sum(0) / 1000.0
        hist.extend(sel.tolist())
        values.extend(fresh.tolist())
        keeps.extend(kp.tolist())
    return np.asarray(hist, dtype="i4")


def qbc_margin_order(a, k, tie):
    n, m = a.bits.shape
    x = np.stack([np.unique(row, return_inverse=True)[1] for row in a.groups])
    c = k or max(int(x.max()) + 1, 2)
    p = np.array([np.bincount(row, minlength=c) for row in x]) / m
    top = np.sort(p, axis=1)
    margin = 1.0 - (top[:, -1] - top[:, -2])
    margin[np.ptp(p, axis=1) == 0] = 0.0
    return np.lexsort((tie, (-margin).round(12)))


def answers_order(a, tie):
    return ordered(a.different.sum(1), tie)

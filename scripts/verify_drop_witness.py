#!/usr/bin/env python3
"""Minimal standalone verification of the PlatinumBench DROP running example (Section 1).

Verifies Meta-Llama-3.1-405B-Instruct vs. Meta-Llama-3.1-70B-Instruct on PlatinumBench DROP:
  - Old score gap: -25 / 250 (-10.0 pp); Revised gap: +5 / 209 (+2.39 pp, 41 withdrawn)
  - Exact integer surplus at margin m=10 (>1 pp): 1000*5 - 10*209 = +2910 > 0
  - Minimum single-pair certification cost: 174 (Scores-only) -> 144 (One-flag) -> 56 (Full)
  - Online 50% budget (125 rows): certified by EquiCert (Full) & EquiCert-Simple, undecided by Scores-only
"""

import sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from equicert import encode_archive, decode_archive, build_bounds, plan_pack_width, plan_equicert_simple, verify_schedule


def min_single_pair_rows(bounds, rev, keep, pair_idx: int) -> int:
    z = (1000 * (rev[:, bounds.left[pair_idx]] - rev[:, bounds.right[pair_idx]]) - bounds.margin) * keep
    lo = bounds.lo[:, pair_idx]
    deficit = 1 - int(lo.sum())
    gains = np.sort(z - lo)[::-1]
    csum = np.cumsum(gains)
    hits = np.flatnonzero(csum >= deficit)
    return int(hits[0] + 1) if len(hits) else -1


def main():
    p = REPO / "experiments/revision-evidence-20261205/prepared/platinum-drop.npz"
    d = np.load(p)
    names = d["names"].tolist()
    old, rev, grp, keep = d["old"].astype(np.int32), d["revised"].astype(np.int32), d["choices"].astype(np.int32), d["repair_keep"].astype(bool)
    k, single = int(d["k"]), d["single_old"].astype(bool)

    idx_405 = [i for i, nm in enumerate(names) if "405B" in nm][0]
    idx_70 = [i for i, nm in enumerate(names) if "70B" in nm][0]
    old_diff = int(old[:, idx_405].sum() - old[:, idx_70].sum())
    new_diff = int((rev[:, idx_405] * keep).sum() - (rev[:, idx_70] * keep).sum())
    retained = int(keep.sum())
    surplus = 1000 * new_diff - 10 * retained
    print(f"Pair: {names[idx_405]} vs. {names[idx_70]}")
    print(f"  Old diff: {old_diff}/{len(old)} | Revised diff: +{new_diff}/{retained} (withdrawn={len(old)-retained}) | Surplus={surplus}")
    assert old_diff == -25 and new_diff == 5 and retained == 209 and surplus == 2910

    costs = {}
    for tier in ("scores", "oneflag", "full"):
        bits = encode_archive(old, grp, k=k, single_old=single, tier=tier)
        pub_g = decode_archive(old, bits, k=k, single_old=single, tier=tier)
        b = build_bounds(old, pub_g, has_withdrawals=True, margin=10)
        pidx = int(np.flatnonzero((b.left == idx_405) & (b.right == idx_70))[0])
        costs[tier] = min_single_pair_rows(b, rev, keep, pidx)
        paid = plan_pack_width(b, rev, keep, budget=125, seed=0)
        res = verify_schedule(b, rev, keep, paid)
        print(f"  Tier={tier:7s} ({len(bits):4d} bits): min_single_pair={costs[tier]:3d} rows | 50% online certified={res['certified']}/{res['true_reversals']} (FP={res['fp']})")

    assert costs == {"scores": 174, "oneflag": 144, "full": 56}, f"Unexpected witness costs: {costs}"
    b_full = build_bounds(old, decode_archive(old, encode_archive(old, grp, k, single, "full"), k, single, "full"))
    res_simple = verify_schedule(b_full, rev, keep, plan_equicert_simple(b_full, rev, keep, budget=125, seed=0))
    print(f"  EquiCert-Simple (50% online): certified={res_simple['certified']}/{res_simple['true_reversals']} (FP={res_simple['fp']})")
    assert res_simple["fp"] == 0 and res_simple["certified"] >= 1
    print("ALL DROP WITNESS ASSERTIONS PASSED!")


if __name__ == "__main__":
    main()

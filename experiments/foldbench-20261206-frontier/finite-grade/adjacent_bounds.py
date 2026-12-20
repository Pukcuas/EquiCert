"""Compare attainable pairwise intervals with an equality-aware, marginal control."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent


def algebra():
    summary = {}
    for count in range(2, 6):
        states = range(count)
        full_mask = (1 << count) - 1
        examined = tightened = 0
        for mask in range(1, full_mask + 1):
            selected = [i for i in states if mask & (1 << i)]
            for a, b in itertools.product(range(full_mask + 1), repeat=2):
                av = [int(bool(a & (1 << i))) for i in selected]
                bv = [int(bool(b & (1 << i))) for i in selected]
                actual = [x - y for x, y in zip(av, bv)]
                possible = {z for z, positions in ((1, a & ~b), (0, ~(a ^ b)), (-1, b & ~a))
                            if positions & mask}
                assert (min(possible), max(possible)) == (min(actual), max(actual))
                lo, hi = (0, 0) if av == bv else (min(av) - max(bv), max(av) - min(bv))
                assert lo <= min(actual) <= max(actual) <= hi
                tightened += (lo, hi) != (min(actual), max(actual))
                examined += 1
        summary[str(count)] = {"checked": examined, "strictly_tighter": tightened}
    return summary


def replay(board):
    with np.load(BASE / "data" / f"{board}.npz") as f:
        pred, gold, classes, labels = (f[key] for key in ("pred", "truth", "classes", "labels"))
    n, m = pred.shape
    L = len(labels)
    assert np.all(np.diff(labels) == 1)
    abstain = np.zeros((1, L), bool)
    adjacent = np.vstack((np.abs(labels[:, None] - labels[None, :]) <= 1, abstain))
    outputs = []
    for direction, old_rule in (("exact-to-adjacent", np.eye(L, dtype=bool)),
                                ("coarse-to-adjacent", classes[:, None] == classes[None, :])):
        old_rule = np.vstack((old_rule, abstain))
        old = old_rule[pred, gold[:, None]]
        new = adjacent[pred, gold[:, None]].astype("i4")
        versions = np.column_stack([(old_rule[pred, q] == old).all(axis=1) for q in range(L)])
        assert versions[np.arange(n), gold].all()
        masks = versions.astype(int) @ (1 << np.arange(L))
        low = np.zeros((1 << L, L + 1, L + 1, 2), "i1")
        high = np.zeros_like(low)
        for mask in np.unique(masks):
            feasible = np.flatnonzero(mask & (1 << np.arange(L)))
            scores = adjacent[:, feasible].astype("i1")
            diff = scores[:, None, :] - scores[None, :, :]
            same = (diff == 0).all(axis=2)
            low[mask, :, :, 0] = np.where(same, 0, scores.min(1)[:, None] - scores.max(1)[None, :])
            high[mask, :, :, 0] = np.where(same, 0, scores.max(1)[:, None] - scores.min(1)[None, :])
            low[mask, :, :, 1] = diff.min(axis=2)
            high[mask, :, :, 1] = diff.max(axis=2)
        old_total = old.sum(axis=0)
        loser, leader = np.where(100 * (old_total[None, :] - old_total[:, None]) > n)
        new_total = new.sum(axis=0)
        truth = 100 * (new_total[loser] - new_total[leader]) > n
        low_sum = np.zeros((len(loser), 2), "i8")
        high_sum = np.zeros_like(low_sum)
        tightened = 0
        affected = np.zeros(len(loser), bool)
        for start in range(0, n, 256):
            rows = slice(start, min(start + 256, n))
            index = (masks[rows, None], pred[rows][:, loser], pred[rows][:, leader])
            lower, upper = low[index], high[index]
            y = (new[rows][:, loser] - new[rows][:, leader])[:, :, None]
            assert np.all(lower <= y) and np.all(y <= upper)
            assert np.all(lower[:, :, 0] <= lower[:, :, 1]) and np.all(upper[:, :, 1] <= upper[:, :, 0])
            narrower = (lower[:, :, 0] < lower[:, :, 1]) | (upper[:, :, 1] < upper[:, :, 0])
            tightened += int(narrower.sum())
            affected |= narrower.any(axis=0)
            low_sum += lower.sum(axis=0)
            high_sum += upper.sum(axis=0)
        positive = 100 * low_sum > n
        negative = 100 * high_sum <= n
        assert not np.any(positive & ~truth[:, None]) and not np.any(negative & truth[:, None])
        outputs.append({"direction": direction, "items": n, "configurations": m, "eligible": len(loser),
                        "true_reversals": int(truth.sum()), "item_pair_intervals": n * len(loser),
                        "strictly_tightened_item_pairs": tightened, "pairs_with_tighter_range": int(affected.sum()),
                        "marginal_zero_positive": int(positive[:, 0].sum()), "joint_zero_positive": int(positive[:, 1].sum()),
                        "marginal_zero_decided": int((positive | negative)[:, 0].sum()),
                        "joint_zero_decided": int((positive | negative)[:, 1].sum())})
    return outputs


if __name__ == "__main__":
    board = sys.argv[1]
    out = algebra() if board == "algebra" else replay(board)
    (BASE / "results" / f"{board}-adjacent.json").write_text(json.dumps(out, indent=2))

"""Buy one row at a time until all positive and negative decisions are certain."""
import json
import sys

import numpy as np

from verify import prepare
from cost_oracle import minimum
from finite import BASE, public_bounds, rules


def buy_rows(pub, reveal, mode):
    arc = pub.arc
    lo, hi = arc.lo.sum(0), arc.hi.sum(0)
    widths = ((arc.hi - arc.lo) // 1000).astype("i1")
    candidates = np.flatnonzero(widths.any(1))
    paid = []
    while np.any((lo <= 0) & (hi > 0)):
        open_pairs = (lo <= 0) & (hi > 0)
        remaining = widths[np.ix_(candidates, np.flatnonzero(open_pairs))]
        if mode == "id":
            index = 0
        elif mode == "width":
            index = int(np.argmax(remaining.sum(1)))
        else:
            distances = np.minimum((1 - lo[open_pairs]) / 1000, hi[open_pairs] / 1000)
            scores = (remaining / (1 + distances)).sum(1)
            index = int(np.argmax(scores))
        idx = int(candidates[index])
        paid.append(idx)
        observation = reveal(idx)
        lo += observation - arc.lo[idx]
        hi += observation - arc.hi[idx]
        candidates = np.delete(candidates, index)
    return np.array(paid, dtype=int)


def run(board):
    with np.load(BASE / "data" / f"{board}.npz") as source:
        pred, gold, labels, classes = (source[k] for k in ("pred", "truth", "labels", "classes"))
    original, revised = rules(labels, classes, "fine-coarse")
    pub, states = public_bounds(pred, original[pred, gold[:, None]], original, revised, "joint", 10)
    arc = pub.arc

    def reveal(idx):
        new = revised[pred[idx], gold[idx]].astype("i4")
        return 1000 * (new[arc.left] - new[arc.right]) - 10

    ll, hh, actual = prepare(board, 10, "fine-coarse", "joint")[:3]
    truth = actual.sum(0) > 0
    reports = {}
    for mode in ("id", "width", "scaled_width"):
        ix = buy_rows(pub, reveal, mode)
        assert len(np.unique(ix)) == len(ix)
        for m in ((len(ix) - 1, len(ix)) if len(ix) else (0,)):
            ids = ix[:m]
            low = ll.sum(0) + (actual[ids] - ll[ids]).sum(0)
            high = hh.sum(0) - (hh[ids] - actual[ids]).sum(0)
            assert np.all((low > 0) | (high <= 0)) == (m == len(ix))
            if m == len(ix):
                assert np.array_equal(low > 0, truth)
        # Vary every unrevealed label with a second compatible completion.
        alt = gold.copy()
        alternatives = states.copy()
        alternatives[np.arange(len(gold)), gold] = False
        changed = alternatives.any(1)
        changed[ix] = False
        alt[changed] = alternatives[changed].argmax(1)
        def alternative_reveal(i):
            scores = revised[pred[i], alt[i]].astype("i4")
            return 1000 * (scores[arc.left] - scores[arc.right]) - 10
        assert np.array_equal(ix, buy_rows(pub, alternative_reveal, mode))
        reports[mode] = {"cost": len(ix), "paid_indices": ix.tolist(),
                         "other_compatible_unread_labels": int(changed.sum())}
    # A non-positive integer sum is equivalent to one minus that sum being strictly positive.
    lower = np.where(truth, ll, -hh)
    observed = np.where(truth, actual, -actual)
    lower[0, ~truth] += 1
    observed[0, ~truth] += 1
    best = min(reports.values(), key=lambda v: v["cost"])
    lb, ub, witness, status, _, _ = minimum(lower, observed, best["paid_indices"], 15)
    lo = ll.sum(0) + (actual[witness] - ll[witness]).sum(0)
    hi = hh.sum(0) - (hh[witness] - actual[witness]).sum(0)
    assert np.array_equal(lo > 0, truth) and np.array_equal(hi <= 0, ~truth)
    assert lb <= ub <= best["cost"]
    output = {"board": board, "direction": "fine-coarse", "items": len(pred), "eligible": len(truth),
              "true_flips": int(truth.sum()), "methods": reports, "minimum_cost_lower": int(lb),
              "minimum_cost_feasible": int(ub), "minimum_status": status, "witness": witness.tolist()}
    (BASE / "results" / f"{board}-complete-stop.json").write_text(json.dumps(output))


if __name__ == "__main__":
    run(sys.argv[1])

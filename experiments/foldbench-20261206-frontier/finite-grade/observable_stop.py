"""Stop as soon as the purchased evidence fixes every eligible pair's binary decision."""
import json
import sys

import numpy as np

from verify import prepare
from finite import BASE, public_bounds, rules


def run(board):
    with np.load(BASE / "data" / f"{board}.npz") as source:
        pred, reference, labels, classes = (source[k] for k in ("pred", "truth", "labels", "classes"))
    reports = []
    for direction in ("fine-coarse", "coarse-fine"):
        original, updated = rules(labels, classes, direction)
        old = original[pred, reference[:, None]]
        public, _ = public_bounds(pred, old, original, updated, "joint", 10)
        arc = public.arc
        lower, upper = arc.lo.sum(axis=0), arc.hi.sum(axis=0)
        uncertain_rows = np.flatnonzero((arc.lo != arc.hi).any(axis=1))
        start = {"positive": int((lower > 0).sum()), "negative": int((upper <= 0).sum()),
                 "undecided": int(((lower <= 0) & (upper > 0)).sum())}
        paid = []
        for item in uncertain_rows:
            if np.all((lower > 0) | (upper <= 0)):
                break
            paid.append(int(item))
            scores = updated[pred[item], reference[item]].astype("i4")
            observed = 1000 * (scores[arc.left] - scores[arc.right]) - 10
            lower += observed - arc.lo[item]
            upper += observed - arc.hi[item]
        assert np.all((lower > 0) | (upper <= 0))
        # The complete reference enters here only to check the finished audit.
        full = updated[pred, reference[:, None]].astype("i4").sum(axis=0)
        actual = 100 * (full[arc.left] - full[arc.right]) > len(pred)
        assert np.array_equal(actual, lower > 0) and np.array_equal(~actual, upper <= 0)
        ll, hh, values = prepare(board, 10, direction, "joint")[:3]
        for length in ({0, len(paid), len(paid) - 1} if paid else {0}):
            order = np.asarray(paid[:length], dtype=int)
            lo2 = ll.sum(axis=0) + (values[order] - ll[order]).sum(axis=0)
            hi2 = hh.sum(axis=0) - (hh[order] - values[order]).sum(axis=0)
            finished = np.all((lo2 > 0) | (hi2 <= 0))
            assert finished == (length == len(paid))
            if finished:
                assert np.array_equal(lo2 > 0, actual)
        reports.append({"direction": direction, "items": len(pred), "eligible": len(arc.left),
                        "before_review": start, "purchases_to_stop": len(paid), "paid_indices": paid,
                        "confirmed_at_stop": int(actual.sum()), "ruled_out_at_stop": int((~actual).sum()),
                        "independently_checked_last_prefix": True})
    (BASE / "results" / f"{board}-observable-stop.json").write_text(json.dumps(reports))


if __name__ == "__main__":
    run(sys.argv[1])

"""Single-query deletion sensitivity with an exact shared-panel ceiling."""
import csv
import json
import math
from pathlib import Path

import numpy as np

from replay import BASE, audit, make_fixed, obtain, static_scores


def make_panels(n, k):
    chunks = []
    for start in range(0, 1 << n, 1 << 19):
        candidates = np.arange(start, min(start + (1 << 19), 1 << n), dtype=np.uint32)
        chunks.append(candidates[np.bitwise_count(candidates) == k])
    panels = np.concatenate(chunks)
    assert len(panels) == math.comb(n, k)
    return panels


def exact_histogram(lower, actual, k, panels):
    increments = (actual - lower) // 1000
    thresholds = (-lower.sum(axis=0)) // 1000 + 1
    possible = np.flatnonzero(np.sort(increments, axis=0)[-k:].sum(axis=0) >= thresholds)
    counts = np.zeros(len(panels), dtype=np.uint16)
    for j in possible:
        gains = increments[:, j]
        first = sum(1 << int(i) for i in np.flatnonzero(gains >= 1))
        second = sum(1 << int(i) for i in np.flatnonzero(gains >= 2))
        total = np.bitwise_count(panels & first) + np.bitwise_count(panels & second)
        counts += total >= thresholds[j]
    return np.bincount(counts).tolist()


def direct_count(old, revised, groups, paid):
    n, m = old.shape
    checked = np.zeros(n, bool)
    checked[paid] = True
    totals = old.sum(axis=0)
    certified = 0
    for loser in range(m):
        for leader in range(m):
            if 100 * (totals[leader] - totals[loser]) <= n:
                continue
            realized = (revised[checked, loser] - revised[checked, leader]).sum()
            disagreed = np.count_nonzero(groups[~checked, loser] != groups[~checked, leader])
            certified += int(100 * (realized - disagreed) > n)
    return certified


def main():
    spec = json.loads((BASE / "deletion-protocol.json").read_text())
    with np.load(BASE / "data/challenge23.npz") as source:
        old = source["old"].astype(int)
        revised = source["new"].astype(int)
        groups = source["groups"]
        query = source["ids"]
    assert len(query) == 25
    priority = audit.priority("challenge23", 0, len(query))
    k = 12
    panels = make_panels(24, k)
    all_rows = []
    histograms = {}
    for omitted, omitted_id in enumerate(query):
        present = np.arange(len(query)) != omitted
        old_panel, new_panel, group_panel = old[present], revised[present], groups[present]
        pub, actual, grades, keep = make_fixed(
            old_panel, new_panel, group_panel, group_panel, np.zeros_like(old_panel), np.ones_like(old_panel)
        )
        static = static_scores(pub.arc)
        histogram = exact_histogram(pub.arc.lo, actual, k, panels)
        optimum = len(histogram) - 1
        histograms[str(omitted_id)] = histogram
        for method in spec["methods"]:
            order = obtain(pub, actual, grades, keep, priority[present], k, method, 5, static, "challenge23", 0)
            certified = direct_count(old_panel, new_panel, group_panel, order)
            low = pub.arc.lo.sum(axis=0) + (actual[order] - pub.arc.lo[order]).sum(axis=0)
            assert certified == np.count_nonzero(low > 0) and certified <= optimum
            all_rows.append([omitted_id, len(pub.arc.left), np.count_nonzero(actual.sum(axis=0) > 0),
                             method, certified, optimum, " ".join(query[present][order])])
    with (BASE / "results/challenge23-query-deletions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["omitted_query", "eligible_pairs", "true_reversals", "method",
                         "certified", "shared_optimum", "paid_query_ids"])
        writer.writerows(all_rows)
    assert all(sum(hist) == len(panels) for hist in histograms.values())
    (BASE / "results/challenge23-deletion-histograms.json").write_text(
        json.dumps({"panels_per_deletion": len(panels), "histograms": histograms}, indent=2)
    )


if __name__ == "__main__":
    main()

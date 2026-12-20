"""Match MMLU revision policies on the same subjects, prompts and directed reversals."""
import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from audit import SCALE, SEEDS, board_pairs, old_inputs, rank, seed_id, write_csv


def paired_differences(rows, out):
    costs = defaultdict(list)
    for r in rows:
        if r["ties"] == "paired" and r["method"] in ("weighted_text", "weighted_old_bits"):
            key = (r["subject"], r["challenger"], r["leader"], r["policy"], r["method"])
            costs[key].append(r["first"] / r["n"])
    cases = sorted({k[:3] for k in costs})
    events = []
    for case in cases:
        record = dict(zip(("subject", "challenger", "leader"), case))
        for policy in ("mmlu-filter", "mmlu-repair"):
            by_method = {m: np.array(costs[(*case, policy, m)]) for m in ("weighted_text", "weighted_old_bits")}
            assert len(by_method["weighted_text"]) == len(by_method["weighted_old_bits"]) == SEEDS
            record[policy] = float(100 * (by_method["weighted_text"] - by_method["weighted_old_bits"]).mean())
        events.append(record)
    deletes = []
    for subject in sorted({row["subject"] for row in events}):
        retained = [row for row in events if row["subject"] != subject]
        deletes.append(dict(omitted_subject=subject, remaining=len(retained),
                            **{p: float(np.mean([row[p] for row in retained])) for p in ("mmlu-filter", "mmlu-repair")}))
    write_csv(out / "paired-signal-differences.csv", events)
    write_csv(out / "paired-signal-leave-out.csv", deletes)
    return dict(old_bits_strictly_cheaper_on_filter=sum(row["mmlu-filter"] > 1e-12 for row in events),
                answer_strictly_cheaper_on_repair=sum(row["mmlu-repair"] < -1e-12 for row in events),
                both_strict_preferences=sum(row["mmlu-filter"] > 1e-12 and row["mmlu-repair"] < -1e-12 for row in events),
                leave_one_subject_text_minus_bits_pp={p: [min(r[p] for r in deletes), max(r[p] for r in deletes)]
                                                      for p in ("mmlu-filter", "mmlu-repair")})


def run(root):
    source = root / "robustness/redux-release"
    kinds = ("mmlu-filter", "mmlu-repair")
    data = {k: dict(np.load(source / "prepared" / (k + ".npz"))) for k in kinds}
    predictions = {k: np.load(source / "training" / (k + "-p.npy")) for k in kinds}
    filtered, repaired = (data[k] for k in kinds)
    for field in ("ids", "names", "subject", "old", "groups"):
        assert np.array_equal(filtered[field], repaired[field]), field
    historical = {}
    with gzip.open(root / "results/pure-disagreement.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            if r["board"].startswith("subject-mmlu"):
                key = (r["board"], r["challenger"], r["leader"], r["method"], int(r["seed"]))
                historical[key] = int(r["first"])
    rows = []
    means = defaultdict(list)
    rekeys = Counter()
    subject_rows = []
    common_by_subject = {}
    reproduced = 0
    for subject in np.unique(filtered["subject"]):
        ix = np.flatnonzero(filtered["subject"] == subject)
        old = filtered["old"][ix]
        a, b = board_pairs(old, 10)
        add = repaired["keep"][ix] & ~filtered["keep"][ix]
        assert not (filtered["keep"][ix] & ~repaired["keep"][ix]).any()
        y = repaired["new"][ix]
        hidden = (old[:, a] == 0) & (old[:, b] == 0) & (y[:, a] != y[:, b]) & add[:, None]
        changed_gap = (old[:, a] - old[:, b] != y[:, a] - y[:, b]) & add[:, None]
        counts = dict(additional_retained=int(add.sum()), eligible_pairs=len(a),
                      previously_both_wrong_splits=int(hidden.sum()),
                      questions_with_splits=int(hidden.any(axis=1).sum()),
                      revised_question_pair_gap_changes=int(changed_gap.sum()))
        subject_rows.append(dict(subject=str(subject), **counts))
        rekeys.update(counts)
        truth = []
        for k in kinds:
            y = data[k]["new"][ix]
            keep = data[k]["keep"][ix]
            truth.append((SCALE * (y[:, a] - y[:, b]).sum(0)) > 10 * keep.sum())
        shared = np.flatnonzero(truth[0] & truth[1])
        if not len(shared):
            continue
        common_by_subject[str(subject)] = len(shared)
        for kind in kinds:
            panel = {key: (val if key == "names" else val[ix]) for key, val in data[kind].items()}
            tag = "subject-" + kind + "-" + subject
            left, right, _, lo, hi, _, w = old_inputs(kind, panel, predictions[kind][ix], 10)
            assert np.array_equal(left, a) and np.array_equal(right, b)
            actual = (SCALE * (panel["new"][:, a] - panel["new"][:, b]) - 10) * panel["keep"][:, None]
            scores = {"uniform": np.zeros(len(ix)), "weighted_old_bits": (old[:, a] != old[:, b]) @ w,
                      "weighted_text": (panel["groups"][:, a] != panel["groups"][:, b]) @ w,
                      "width": (hi - lo) @ w}
            gain, lower = (actual - lo)[:, shared], lo[:, shared].sum(0)
            for ties, tie_group in (("archived", tag), ("paired", "same-subject-" + subject)):
                for seed in range(SEEDS):
                    priority = np.random.default_rng([20261205, seed_id(tie_group), seed]).permutation(len(ix))
                    for method, scores_i in scores.items():
                        order = rank(scores_i, priority)
                        crossed = lower + np.cumsum(gain[order], axis=0) > 0
                        assert crossed[-1].all()
                        for j, first in zip(shared, crossed.argmax(0) + 1):
                            challenger, leader = panel["names"][a[j]], panel["names"][b[j]]
                            if ties == "archived":
                                assert historical[tag, challenger, leader, method, seed] == first
                                reproduced += 1
                            means[ties, kind, method].append(float(first) / len(ix))
                            rows.append(dict(ties=ties, subject=subject, policy=kind, challenger=challenger,
                                             leader=leader, method=method, seed=seed, first=int(first), n=len(ix)))
    out = root / "results"
    write_csv(out / "matched-mechanism.csv.gz", rows)
    write_csv(out / "rekey-by-subject.csv", subject_rows)
    summary = dict(common_by_subject=common_by_subject, directed_common_events=sum(common_by_subject.values()),
                   all_old_subject_comparisons=dict(rekeys), archived_event_costs_checked=reproduced,
                   within_pair=paired_differences(rows, out),
                   event_mean_review_pct={":".join(k): float(100 * np.mean(v)) for k, v in sorted(means.items())})
    (out / "matched-mechanism.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)

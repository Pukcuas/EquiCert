"""Cross evidence with acquisition policy and score identical paid prefixes under both certificates."""
import argparse
import csv
import gzip
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def row_order(lo, hi, reveal, mode):
    low, high = lo.sum(0), hi.sum(0)
    width = ((hi-lo) // 1000).astype("i1")
    pool = np.flatnonzero(width.any(axis=1))
    paid = []
    while True:
        unresolved = (low <= 0) & (high > 0)
        if not unresolved.any():
            break
        if mode == "width":
            pick = int(np.argmax(width[np.ix_(pool, np.flatnonzero(unresolved))].sum(1)))
        else:
            pick = 0
        row = int(pool[pick])
        paid.append(row)
        outcome = reveal(row)
        low += outcome - lo[row]
        high += outcome - hi[row]
        pool = np.delete(pool, pick)
    return paid


def tally(low, high, outcome, purchased):
    revised = outcome.sum(0)>0
    pos = (low.sum(0) + (outcome[purchased] - low[purchased]).sum(0))>0
    neg = (high.sum(0) + (outcome[purchased] - high[purchased]).sum(0))<=0
    assert not (pos & ~revised).any() and not (neg & revised).any()
    return int(pos.sum()), int((pos | neg).sum())


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(archive):
    module = archive / "finite-grade/verify.py"
    spec = importlib.util.spec_from_file_location("archived_grade_verify", module)
    verify = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verify)
    grid, stops, zeros, schedules = [], [], [], {}
    for board in json.loads((HERE / "protocol.json").read_text())["ordinal_boards"]:
        evidence = {}
        for kind in ("hits","misses","joint"):
            lo, hi, y, ident, a, b, names, allowed, key, pred, rule, _, _, _ = verify.prepare(board, 10, "fine-coarse", kind)
            n = len(ident)
            pos, settled = tally(lo, hi, y, np.array([],int))
            zeros.append(dict(board=board, n=n, systems=len(names), eligible=len(a), true_flips=int((y.sum(0)>0).sum()),
                              evidence=kind, confirmed=pos, decided=settled))
            if kind != "misses":
                evidence[kind] = (lo,hi)
        # Old public leaderboard orients the comparison in every cell. Without row-level
        # feedback we allow every fine label, but use the same public predictions and new scoring rule.
        new_score = rule.astype("i1")
        diffs = new_score[:,None,:] - new_score[None,:,:]
        none_lo = diffs.min(2)[pred[:,a],pred[:,b]].astype("i4")*1000-10
        none_hi = diffs.max(2)[pred[:,a],pred[:,b]].astype("i4")*1000-10
        pos, settled = tally(none_lo, none_hi, y, np.array([],int))
        zeros.append(dict(zeros[-1], evidence="none", confirmed=pos, decided=settled))
        del none_lo, none_hi
        original = archive / "finite-grade/results" / f"{board}-complete-stop.json"
        legacy = json.loads(original.read_text()) if original.is_file() else None

        def reveal(row):
            score = rule[pred[row], key[row]].astype("i4")
            return 1000 * (score[a] - score[b]) - 10

        budgets = sorted({0, 1, *(math.ceil(n*x/100) for x in (1,5,20,50))})
        for deciding_kind, (low,high) in evidence.items():
            for mode in ("id","width"):
                order = row_order(low, high, reveal, mode)
                assert len(set(order)) == len(order)
                paid = np.asarray(order, int)
                final_pos, final_settled = tally(low, high, y, paid)
                assert final_settled == len(a) and (not order or tally(low, high, y, paid[:-1])[1] < len(a))
                if legacy and deciding_kind == "joint":
                    assert order == legacy["methods"][mode]["paid_indices"]
                stops.append(dict(board=board, selector_evidence=deciding_kind, selection=mode, n=n, eligible=len(a),
                                  confirmed=final_pos, decided=final_settled, paid=len(order)))
                schedules[f"{board}/{deciding_kind}/{mode}"] = order
                used = set(order)
                full = np.array(order+[i for i in range(n) if i not in used], dtype=int)
                for k in budgets:
                    prefix = full[:k]
                    for scoring_kind, (score_lo, score_hi) in evidence.items():
                        pos, settled = tally(score_lo, score_hi, y, prefix)
                        grid.append(dict(board=board, selector_evidence=deciding_kind, selection=mode,
                                         paid=k, certificate_evidence=scoring_kind, eligible=len(a),
                                         confirmed=pos, decided=settled))
        print(board, "policy rows", len(stops), flush=True)
    write_csv(HERE / "results/factorial-stop.csv", stops)
    write_csv(HERE / "results/fixed-prefix.csv", grid)
    write_csv(HERE / "results/zero-evidence.csv", zeros)
    with gzip.open(HERE / "results/schedules.json.gz", "wt") as f:
        json.dump(schedules, f, separators=(",",":"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path, required=True)
    run(p.parse_args().archive)


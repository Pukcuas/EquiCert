"""Replay fixed budgets and score every method with the same finite-board certificate."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau
from sources.mrmr_eval.mrmr import MRMRPred_MID_y, MRMRPred_MIQ_y

HERE = Path(__file__).resolve().parent


def load_board(archive, board):
    if board == "challenge23":
        data = archive / "syn-regrade/data/challenge23.npz"
        history = archive / "syn-regrade/results/challenge23.csv.gz"
        revised, grouping = "new", "groups"
    else:
        name, revised = board.split("-")
        data = archive / "data" / f"{name}.npz"
        history = archive / "results" / f"blind-{board}-m10.csv.gz"
        grouping = "raw_group"
    with np.load(data) as f:
        old, new = f["old"].astype(int), f[revised].astype(int)
        groups, ids = f[grouping], f["ids"].astype(str)
    return old, new, groups, ids, history


def certificate_inputs(old, groups, board):
    n = len(old)
    totals = old.sum(axis=0)
    left, right = np.where(100 * (totals[None, :] - totals[:, None]) > n)
    unequal = groups[:, left] != groups[:, right]
    lower = (old[:, left] - 1 if board.endswith("loosen") else -1) * unequal
    upper = (1 - old[:, right] if board.endswith("loosen") else 1) * unequal
    return left, right, lower.astype(int), upper.astype(int)


def measure(old, new, cert, selected, native=None):
    n, k = len(new), len(selected)
    left, right, lower, upper = cert
    target_delta = new[:, left] - new[:, right]
    assert np.all(lower <= target_delta) and np.all(target_delta <= upper)
    true = 100 * target_delta.sum(axis=0) > n
    low = lower.sum(axis=0) + (target_delta[selected] - lower[selected]).sum(axis=0)
    high = upper.sum(axis=0) + (target_delta[selected] - upper[selected]).sum(axis=0)
    yes, no = 100 * low > n, 100 * high <= n
    assert not (yes & ~true).any() and not (no & true).any()
    corrected = k * old.sum(axis=0) + n * (new[selected] - old[selected]).sum(axis=0)
    gold = new.sum(axis=0)
    metrics = dict(eligible=len(true), true_flips=int(true.sum()), confirmed=int(yes.sum()),
                   decided=int((yes | no).sum()), false_positive=int((yes & ~true).sum()),
                   false_negative=int((no & true).sum()), tau_b=kendalltau(corrected, gold).statistic,
                   mae=float(abs(corrected / (n*k) - gold/n).mean()),
                   native_tau_b="", native_mae="")
    if native is not None:
        metrics.update(native_tau_b=kendalltau(native, gold).statistic,
                       native_mae=float(abs(native - gold/n).mean()))
    return metrics


def run(archive):
    protocol = json.loads((HERE / "protocol.json").read_text())
    rows = []
    for board in protocol["retrieval_boards"]:
        old, new, groups, ids, history = load_board(archive, board)
        cert = certificate_inputs(old, groups, board)
        with gzip.open(history, "rt") as f:
            previous = {(r["method"], int(r["seed"]), int(r["budget"])): r for r in csv.DictReader(f)}
        for pct in (20, 50, 75, 90):
            k = math.ceil(len(old)*pct/100)
            for seed in range(3):
                for method in ("pack_width", "focus_forecast", "pack", "no_direction", "uniform", "mrmr_mid", "mrmr_miq"):
                    native = None
                    if method.startswith("mrmr_"):
                        cls = MRMRPred_MID_y if method == "mrmr_mid" else MRMRPred_MIQ_y
                        estimator = cls().fit(old.T.astype(float), coreset_size=k, seed=seed)
                        selected = np.asarray(estimator.get_coreset(), dtype=int)
                        native = estimator.predict(new[selected].T.astype(float))
                    else:
                        prior = previous[method, seed, pct]
                        selected = np.array(list(map(int, prior["order"].split())), dtype=int)
                    assert len(selected) == len(set(selected)) == k and min(selected)>=0 and max(selected)<len(old)
                    scores = measure(old, new, cert, selected, native)
                    if native is None:
                        assert (scores["confirmed"], scores["decided"]) == (int(prior["confirmed"]), int(prior["decided"]))
                    rows.append(dict(board=board, method=method, budget=pct, seed=seed, n=len(old),
                                     systems=old.shape[1], paid=k, **scores,
                                     order=" ".join(map(str, selected)),
                                     query_ids=json.dumps(ids[selected].tolist(), ensure_ascii=False)))
        print(board, len(rows), flush=True)
    out = HERE / "results/published-queries.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    run(parser.parse_args().archive)


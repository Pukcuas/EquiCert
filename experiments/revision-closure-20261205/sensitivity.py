"""Describe subject concentration and decision-margin sensitivity with a fully public MMLU key."""
import argparse
import csv
from pathlib import Path

import numpy as np

from published_keys import check_real_extrema, item_bounds, mmlu_boards, write_csv


def run(evidence, prior, primary, out):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    archives = ("bits", "partition", "named")
    for board, fields, old, new, answers in mmlu_boards(evidence, prior):
        n, systems = answers.shape
        kept = fields["repair_keep"]
        k = int(fields["k"])
        old_total = (answers == old[:, None]).sum(0)
        x, y = np.triu_indices(systems, 1)
        a = np.where(old_total[x] < old_total[y], x, y)
        b = np.where(old_total[x] < old_total[y], y, x)
        old_lead = old_total[b] - old_total[a]
        bounds = {arm: item_bounds(old, new, answers, a, b, k, arm) for arm in archives}
        check_real_extrema(answers, old, new, kept & (old != new), a, b, k,
                           bounds["bits"], bounds["partition"])
        observed = bounds["named"][0][kept].sum(0)
        for arm, (low_matrix, high_matrix) in bounds.items():
            low = low_matrix[kept].sum(0)
            high = high_matrix[kept].sum(0)
            for half_points in (0, 1, 2, 4):
                eligible = 200 * old_lead > half_points * n
                cutoff = half_points * kept.sum()
                flips = eligible & (200 * observed > cutoff)
                yes = eligible & (200 * low > cutoff)
                undetermined = eligible & (200 * low <= cutoff) & (200 * high > cutoff)
                either = eligible & (200 * low < -cutoff) & (200 * high > cutoff)
                assert (yes <= flips).all() and (either <= undetermined).all()
                rows.append(dict(board=board, archive=arm, margin_points=half_points/2,
                                 eligible=int(eligible.sum()), actual=int(flips.sum()),
                                 confirmed=int(yes.sum()), unresolved=int(undetermined.sum()),
                                 unresolved_actual=int((undetermined & flips).sum()), either_lead=int(either.sum())))
    with (primary / "published-keys-boards.csv").open() as stream:
        reference = {(r["board"],r["archive"]):r for r in csv.DictReader(stream)
                     if r["source"] == "mmlu" and r["policy"] == "repair"}
    for r in rows:
        if r["margin_points"] == 1:
            ref = reference[r["board"], r["archive"]]
            for a, b in (("eligible","eligible"), ("actual","actual_reversals"), ("confirmed","certified"),
                         ("unresolved","unresolved"), ("unresolved_actual","unresolved_actual")):
                assert r[a] == int(ref[b])
    summary = []
    for margin in (0, .5, 1, 2):
        for archive in archives:
            group = [r for r in rows if r["margin_points"] == margin and r["archive"] == archive]
            counts = {key:sum(r[key] for r in group) for key in
                      ("eligible","actual","confirmed","unresolved","unresolved_actual","either_lead")}
            leave_one = [(counts["unresolved_actual"] - r["unresolved_actual"]) /
                         (counts["actual"] - r["actual"]) for r in group if counts["actual"] > r["actual"]]
            summary.append(dict(margin_points=margin,archive=archive,boards=len(group),**counts,
                                boards_with_actual=sum(r["actual"] > 0 for r in group),
                                boards_with_unresolved_actual=sum(r["unresolved_actual"] > 0 for r in group),
                                max_one_board_unresolved_actual=max(r["unresolved_actual"] for r in group),
                                leave_one_unresolved_fraction_min=f"{min(leave_one):.6f}",
                                leave_one_unresolved_fraction_max=f"{max(leave_one):.6f}"))
    write_csv(out / "published-keys-margin-by-subject.csv", rows)
    write_csv(out / "published-keys-margin-summary.csv", summary)


if __name__ == "__main__":
    local = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=local.parent/"revision-evidence-20261205")
    parser.add_argument("--prior", type=Path, default=local.parent/"rank-audit-20261205")
    parser.add_argument("--primary", type=Path, default=local/"results")
    parser.add_argument("--out", type=Path, default=local/"results")
    args = parser.parse_args()
    run(args.evidence, args.prior, args.primary, args.out)


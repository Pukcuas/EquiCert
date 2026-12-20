"""Assemble the reader-facing cross-task table from verified runs."""
import csv
import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
TASKS = ("dl20", "dl21", "judgebench23", "sem16-en", "sem17-en", "sem17-ar", "sem17-en-aligned")


def records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize_board(task):
    main = records(RESULTS / f"{task}-m10.csv.gz")
    controls = records(RESULTS / f"{task}-ablations.csv")
    extra = records(RESULTS / f"{task}-extra.csv.gz")
    costs = json.loads((RESULTS / f"{task}-cost-oracle.json").read_text())
    online = {r["direction"]: r for r in json.loads((RESULTS / f"{task}-observable-stop.json").read_text())}
    complete = json.loads((RESULTS / f"{task}-complete-stop.json").read_text())
    verification = json.loads((RESULTS / f"{task}-source-audit.json").read_text())
    assert verification["false_positive_or_negative"] == 0
    for cost in costs:
        direction = cost["direction"]
        picked = {
            row["budget"]: row for row in main
            if row["direction"] == direction and row["certificate"] == "joint"
            and row["method"] == "residual_policy"
        }
        zero, half = picked["0"], picked["50"]
        hits = next(row for row in controls if row["direction"] == direction
                    and row["budget"] == "zero" and row["rule"] == "hits")
        half_scores = {row["method"]: int(row["confirmed"]) for row in extra
                       if row["direction"] == direction}
        best = max(half_scores.values())
        assert int(zero["flips"]) == cost["positive_flips"]
        assert int(zero["rows"]) == verification["unique_items"]
        yield {
            "board": task, "direction": direction, "items": zero["rows"],
            "configurations": zero["systems"], "eligible_pairs": zero["eligible"],
            "true_reversals": zero["flips"], "zero_hits_only": hits["confirmed"],
            "zero_all_old_evidence": zero["confirmed"],
            "cross_family_flips": zero["cross_flips"],
            "cross_family_zero_certified": zero["cross_confirmed"],
            "variable_items": cost["all_variable_rows"],
            "blind_id_prefix_for_all_true": cost["blind_first_full_prefix"],
            "minimum_lower": cost["clairvoyant_lower"],
            "minimum_feasible": cost["clairvoyant_feasible"],
            "solver_status": cost["status"],
            "all_pairs_decided_id_order": online[direction]["purchases_to_stop"],
            "all_pairs_decided_width": complete["methods"]["width"]["cost"] if direction == "fine-coarse" else "",
            "all_pairs_minimum_lower": complete["minimum_cost_lower"] if direction == "fine-coarse" else "",
            "all_pairs_minimum_feasible": complete["minimum_cost_feasible"] if direction == "fine-coarse" else "",
            "half_residual_policy": half["confirmed"], "half_best_tested": best,
            "half_best_methods": "|".join(name for name, score in half_scores.items() if score == best),
        }


def transfer_overlap():
    pairs = (("dl20", "dl21"), ("dl20", "judgebench23"),
             ("sem16-en", "sem17-en"), ("sem16-en", "sem17-ar"), ("sem17-en", "sem17-ar"),
             ("sem16-en", "sem17-en-aligned"), ("sem17-en", "sem17-en-aligned"))
    comparisons = []
    for train, test in pairs:
        with np.load(ROOT / "data" / f"{train}.npz") as first, np.load(ROOT / "data" / f"{test}.npz") as second:
            left, right = (set(a["ids"].tolist()) for a in (first, second))
            left_ids, right_ids = ({key.partition("|")[0] for key in items} for items in (left, right))
            common_families = sorted(set(first["families"].tolist()) & set(second["families"].tolist()))
        comparisons.append({"first": train, "second": test, "identical_item_keys": len(left & right),
                            "overlapping_query_or_tweet_ids": len(left_ids & right_ids),
                            "identical_roster_family_ids": common_families})
    return comparisons


if __name__ == "__main__":
    output = [row for task in TASKS for row in summarize_board(task)]
    with (RESULTS / "跨任务比较.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    (RESULTS / "transfer-overlap.json").write_text(json.dumps(transfer_overlap(), indent=2))

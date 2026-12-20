"""Aggregate only the three shared seeds. Keep the authors' original 1452 in the raw release."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean, stdev

out = Path(__file__).resolve().parent / "results"
groups = defaultdict(list)
for file in ("published-queries.csv", "emnlp-queries.csv"):
    with (out/file).open() as f:
        for row in csv.DictReader(f):
            if int(row["seed"]) in (0,1,2):
                groups[(row["board"],row["method"],int(row["budget"]))].append(row)
summaries=[]
for (board,method,budget),rows in sorted(groups.items()):
    assert sorted(int(r["seed"]) for r in rows)==[0,1,2]
    item=dict(board=board,method=method,budget=budget,paid=int(rows[0]["paid"]),
              true_flips=int(rows[0]["true_flips"]),seeds=3)
    for metric in ("confirmed","decided","tau_b","mae","native_tau_b","native_mae","native_l2"):
        values=[float(r[metric]) for r in rows if r.get(metric,"")!=""]
        for statistic,fn in (("mean",mean),("sd",stdev),("min",min),("max",max)):
            item[f"{metric}_{statistic}"]=fn(values) if values else ""
    summaries.append(item)
with (out/"three-seed-summary.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=list(summaries[0]))
    writer.writeheader()
    writer.writerows(summaries)


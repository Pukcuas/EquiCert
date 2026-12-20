"""Verify saved schedules and the MALLS half-budget upper bound without solvers."""
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def read(name):
    with (ROOT / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))

def groups(row, mode):
    scores = [int(x["old"]) for x in row]
    exact = [int(x["group"]) for x in row]
    labels = []
    for j in range(len(row)):
        block = [i for i, x in enumerate(scores) if x == scores[j]]
        if mode == "bits":
            label = j
        elif mode == "unanimous":
            label = min(block) if len({exact[i] for i in block}) == 1 else j
        else:
            assert mode == "full"
            label = exact[j]
        labels.append(label)
    return labels

def main():
    assert __debug__, "Assertions required"
    metadata = json.loads((ROOT/"metadata.json").read_text())
    for path, digest in {**metadata["inputs"], "plan.md": metadata["plan_sha256"]}.items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest() == digest
    items = defaultdict(lambda: defaultdict(list))
    for rec in read("items.csv"):
        items[rec["task"]][rec["id"]].append(rec)
    by_name = {}
    for board in {x["board"] for x in read("summary.csv")}:
        source = board.split("-")[0]
        fixed = board.endswith("-fixed")
        dropped = set(metadata["stats"][source]["unresolved_rows"]) if board.endswith("-resolved") else set()
        rows = {k: v for k, v in items[source].items()
                if k not in dropped and (not fixed or int(v[0]["retained"]))}
        assert all([x["model"] for x in v] == metadata["models"] for v in rows.values())
        n = len(rows)
        old = [sum(int(v[j]["old"]) for v in rows.values()) for j in range(3)]
        arcs = [(i, j) for i in range(3) for j in range(3) if 100*(old[j]-old[i]) > n]
        for mode in ("bits", "unanimous", "full"):
            bounds = {}
            for key, v in rows.items():
                assert len(set(i["retained"] for i in v)) == 1
                keep = int(v[0]["retained"])
                new = [int(x["revised"] or 0) for x in v]
                labels = groups(v, mode)
                bounds[key] = []
                for i, j in arcs:
                    eq = labels[i] == labels[j]
                    low = -1 if eq else -101
                    high = (-1 if fixed else 0) if eq else 99
                    actual = (100*(new[i]-new[j])-1)*keep
                    assert low <= actual <= high
                    bounds[key].append((low, actual, high))
            by_name[board, mode] = (bounds, arcs)
    checks = 0
    with (ROOT/"traces.jsonl").open() as f:
        for rec in map(json.loads, f):
            bounds, arcs = by_name[rec["board"], rec["verifier"]]
            ids = set(rec["ids"])
            assert len(ids) == len(rec["ids"]) == rec["paid"] == (len(bounds)*rec["budget"]+99)//100
            assert ids <= set(bounds)
            states = ""
            flips = 0
            for k in range(len(arcs)):
                low = sum(row[k][1 if key in ids else 0] for key, row in bounds.items())
                high = sum(row[k][1 if key in ids else 2] for key, row in bounds.items())
                actual = sum(row[k][1] for row in bounds.values())
                assert low <= actual <= high
                flips += int(actual > 0)
                states += "+" if low > 0 else "-" if high <= 0 else "?"
            assert states == rec["pair_state"] and len(states) == rec["eligible"]
            assert states.count("+") == rec["yes"] and states.count("-") == rec["no"]
            assert flips == rec["flips"] and states.count("?") == rec["undecided"]
            checks += 1
    assert checks == metadata["traces"]
    print("Replayed", checks, "archive verifications from saved per-output scores.")
    # Post hoc. A shared 50-item witness for two exclusions. The third pair
    # cannot be excluded even by the best 50 rows dedicated to it.
    bounds, arcs = by_name["malls", "full"]
    assert arcs == [(0,1), (2,0), (2,1)]
    demand = [sum(row[k][2] for row in bounds.values()) for k in range(3)]
    gains = {key: [hi-y for lo, y, hi in row] for key, row in bounds.items()}
    selected = sorted(gains, key=lambda key: -(gains[key][0]+gains[key][2]))[:50]
    cut = [sum(gains[i][j] for i in selected) for j in range(3)]
    individual = [sum(sorted(values, reverse=True)[:50]) for values in zip(*gains.values())]
    assert cut[0] >= demand[0] and cut[2] >= demand[2] and individual[1] < demand[1]
    print("MALLS full-archive exclusion optimum at 50 rows = 2")
    print("Demand", demand, "shared gains", cut, "individual upper bounds", individual)
    print("Witness IDs", ",".join(selected))

if __name__ == "__main__":
    main()

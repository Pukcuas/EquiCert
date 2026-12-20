"""Exact per-comparison identification from a public single-key patch and three possible old archives."""
import argparse
import ast
import csv
import gzip
import hashlib
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa


def mmlu_boards(evidence, prior):
    sys.path.insert(0, str(prior.resolve()))
    from prepare import correction, csvrows, qhash, readfiles
    expert = readfiles(prior / "sources/redux-release.tar.gz")
    submissions = readfiles(prior / "sources/redux.tar.gz")
    for filename in sorted(key for key in expert if key.endswith(".arrow")):
        subject = filename.split("/")[0]
        board = "mmlu-" + subject
        with np.load(evidence / "prepared" / (board + ".npz")) as frozen:
            fields = dict(frozen)
        annotations = defaultdict(set)
        for row in pa.ipc.open_stream(pa.BufferReader(expert[filename])).read_all().to_pylist():
            kind = str(row["error_type"]).strip().lower()
            options = tuple(row["choices"])
            key = correction(str(row["correct_answer"]), options) if kind == "wrong_groundtruth" else None
            annotations[row["question"], options, int(row["answer"])].add((kind, key))
        ids, before, after, choices, retain, clean = [], [], [], [], [], []
        for row in csvrows(submissions["outputs/multi_expert_helm/" + subject + ".csv"]):
            values = [row[m].strip().upper() for m in fields["names"]]
            if any(v not in ("A", "B", "C", "D") for v in values):
                continue
            old = int(row["groundtruth_answer"])
            kinds = annotations[(row["question"], tuple(ast.literal_eval(row["choices"])), old)]
            assert len(kinds) == 1
            kind, repaired = next(iter(kinds))
            ids.append(qhash(row["question"]))
            before.append(old)
            after.append(repaired if repaired is not None else old)
            choices.append([ord(v)-ord("A") for v in values])
            retain.append(kind == "ok" or (kind == "wrong_groundtruth" and repaired is not None))
            clean.append(kind == "ok")
        choices = np.asarray(choices)
        assert np.array_equal(ids, fields["ids"])
        assert np.array_equal(clean, fields["filter_keep"]) and np.array_equal(retain, fields["repair_keep"])
        partitions = fields["choices"]
        assert np.array_equal(choices[:, :, None] == choices[:, None, :], partitions[:, :, None] == partitions[:, None, :])
        yield board, fields, np.array(before), np.array(after), choices


def nli_boards(evidence):
    for file in sorted((evidence / "prepared").glob("chaos-*.npz")):
        with np.load(file) as stored:
            fields = dict(stored)
        task = file.stem.removeprefix("chaos-")
        names = ["1", "2"] if task == "alphanli" else ["e", "n", "c"]
        old, new, votes, ids = [], [], [], []
        for line in (evidence / "sources" / ("chaosNLI_" + task + ".jsonl")).read_text().splitlines():
            row = json.loads(line)
            old.append(names.index(str(row["old_label"])))
            v = [row["label_counter"].get(key, 0) for key in names]
            new.append(int(np.argmax(v)))
            votes.append(v)
            ids.append(str(row["uid"]))
        v = np.array(votes)
        retain = (v == v.max(1, keepdims=True)).sum(1) == 1
        assert np.array_equal(ids, fields["ids"]) and (v.sum(1) == 100).all()
        assert np.array_equal(retain, fields["repair_keep"])
        assert np.array_equal(retain & (np.array(old) == np.array(new)), fields["filter_keep"])
        yield file.stem, fields, np.array(old), np.array(new), fields["choices"]


def item_bounds(old_keys, new_keys, answers, a, b, k, archive):
    correct_a = answers[:, a] == old_keys[:, None]
    correct_b = answers[:, b] == old_keys[:, None]
    old_gap = correct_a.astype(int) - correct_b
    if archive == "named":
        gap = (answers[:, a] == new_keys[:, None]).astype(int) - (answers[:, b] == new_keys[:, None])
        return gap, gap
    if k == 2:
        signed = np.where(old_keys[:, None] == new_keys[:, None], old_gap, -old_gap)
        return signed, signed
    lower = -(~correct_b).astype(int)
    upper = (~correct_a).astype(int)
    if archive == "partition":
        same = answers[:, a] == answers[:, b]
        lower = np.where(same, 0, lower)
        upper = np.where(same, 0, upper)
    else:
        assert archive == "bits"
    changed = (old_keys != new_keys)[:, None]
    return np.where(changed, lower, old_gap), np.where(changed, upper, old_gap)


def exhaust_small():
    checks = 0
    systems = 3
    a, b = np.triu_indices(systems, 1)
    for k in (2, 3, 4):
        histories = list(itertools.product(range(k), repeat=systems))
        for old, new in itertools.product(range(k), repeat=2):
            for archive in ("bits", "partition", "named"):
                seen = defaultdict(list)
                for h in histories:
                    key = tuple(x == old for x in h)
                    if archive == "partition":
                        key += tuple(h[i] == h[j] for i, j in zip(a, b))
                    if archive == "named":
                        key = h
                    seen[key].append(h)
                for group in seen.values():
                    raw = np.array(group)
                    diffs = (raw[:, a] == new).astype(int) - (raw[:, b] == new)
                    lo, hi = item_bounds(np.array([old]), np.array([new]), raw[:1], a, b, k, archive)
                    assert np.array_equal(lo[0], diffs.min(0)) and np.array_equal(hi[0], diffs.max(0))
                    checks += len(a)
    return checks


def check_real_extrema(answers, old_keys, new_keys, changed, a, b, k, bits, partition):
    checked = 0
    for q in np.flatnonzero(changed):
        old, new = old_keys[q], new_keys[q]
        obs = answers[q]
        other = [x for x in range(k) if x != old]
        # For a fixed partition enumerate *full-roster* renamings, fixing the old label.
        gaps = []
        for perm in itertools.permutations(other):
            mapping = dict(zip(other, perm))
            mapped = np.array([old if v == old else mapping[v] for v in obs])
            gaps.append((mapped[a] == new).astype(int) - (mapped[b] == new))
        assert np.array_equal(partition[0][q], np.min(gaps, 0)) and np.array_equal(partition[1][q], np.max(gaps, 0))
        # With bits alone every admissible assignment to a pair extends to the roster.
        options = {False: other, True: [old]}
        for left_correct, right_correct in itertools.product([False, True], repeat=2):
            mask = ((obs[a] == old) == left_correct) & ((obs[b] == old) == right_correct)
            possible = [int(x == new)-int(y == new)
                        for x in options[left_correct] for y in options[right_correct]]
            assert (bits[0][q, mask] == min(possible)).all() and (bits[1][q, mask] == max(possible)).all()
        checked += len(a) * 2
    return checked


def write_csv(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(records[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(records)


def run(evidence, prior, out):
    out.mkdir(parents=True, exist_ok=True)
    counts = {"small_interval_checks": exhaust_small(), "real_changed_item_pair_archive_checks": 0}
    boards, rows = [], []
    for tag, fields, old, new, answers in itertools.chain(mmlu_boards(evidence, prior), nli_boards(evidence)):
        old_scores = (answers == old[:, None]).astype(int)
        assert np.array_equal(old_scores, fields["old"])
        retain = fields["repair_keep"]
        assert np.array_equal((answers[retain] == new[retain, None]).astype(int), fields["revised"][retain])
        k = int(fields["k"])
        n, systems = answers.shape
        assert (answers >= 0).all() and (answers < k).all()
        l, r = np.triu_indices(systems, 1); totals = old_scores.sum(0)
        eligible = 100 * np.abs(totals[l] - totals[r]) > n
        a = np.where(totals[l] < totals[r], l, r)[eligible]
        b = np.where(totals[l] < totals[r], r, l)[eligible]
        assert len(a)
        source = "mmlu" if tag.startswith("mmlu-") else tag
        for policy, target, keep in (("delete", old, fields["filter_keep"]), ("repair", new, retain)):
            all_bounds = {arch: item_bounds(old, target, answers, a, b, k, arch)
                          for arch in ("bits", "partition", "named")}
            named = all_bounds["named"][0]
            truth = named[keep].sum(0)
            positive = 100*truth > keep.sum()
            changed = keep & (target != old)
            counts["real_changed_item_pair_archive_checks"] += check_real_extrema(
                answers, old, target, changed, a, b, k, all_bounds["bits"], all_bounds["partition"])
            blo, bhi = all_bounds["bits"]; plo, phi = all_bounds["partition"]
            assert (blo <= plo).all() and (plo <= named).all() and (named <= phi).all() and (phi <= bhi).all()
            for arch, (lo, hi) in all_bounds.items():
                lower, upper = lo[keep].sum(0), hi[keep].sum(0)
                yes = 100*lower > keep.sum(); no = 100*upper <= keep.sum()
                unresolved = ~yes & ~no
                assert (yes <= positive).all() and (no <= ~positive).all()
                if arch == "named" or k == 2 or policy == "delete":
                    assert not unresolved.any() and np.array_equal(lower, upper)
                boards.append(dict(source=source,board=tag,policy=policy,archive=arch,original_items=n,
                    kept_items=int(keep.sum()),different_key_items=int(changed.sum()),eligible=len(a),
                    actual_reversals=int(positive.sum()),certified=int(yes.sum()),excluded=int(no.sum()),
                    unresolved=int(unresolved.sum()),unresolved_actual=int((unresolved & positive).sum()),
                    unresolved_nonreversal=int((unresolved & ~positive).sum())))
                for j,(m1,m2) in enumerate(zip(a,b)):
                    rows.append(dict(board=tag,policy=policy,archive=arch,challenger=fields["names"][m1],
                        old_leader=fields["names"][m2],n=n,kept=int(keep.sum()),old_gap=int(totals[m1]-totals[m2]),
                        min_new_gap=int(lower[j]),actual_new_gap=int(truth[j]),max_new_gap=int(upper[j]),
                        actual_reversal=int(positive[j]),decision="confirm" if yes[j] else ("exclude" if no[j] else "unresolved")))
    # Align each eligible pair and realized endpoint with the prior study, not just totals.
    reference = {}
    for prefix in ("old","chaos"):
        with gzip.open(evidence/"results"/(prefix+"-pairs.csv.gz"),"rt") as stream:
            for row in csv.DictReader(stream):
                if row["arm"] not in ("filter_exact","repair_full") or row["board"].startswith("platinum-"):continue
                key = (row["board"],"delete" if row["arm"]=="filter_exact" else "repair",row["challenger"],row["leader"])
                assert key not in reference
                reference[key] = tuple(int(row[f]) for f in ("old_diff","new_diff","flip","n","retained"))
    named_rows = [row for row in rows if row["archive"]=="named"]
    assert len(named_rows)==len(reference)
    for row in named_rows:
        key=(row["board"],row["policy"],row["challenger"],row["old_leader"])
        assert reference[key] == tuple(row[f] for f in ("old_gap","actual_new_gap","actual_reversal","n","kept"))
    counts["prior_pair_endpoints_matched"]=len(named_rows)
    write_csv(out/"published-keys-pairs.csv", rows)
    write_csv(out/"published-keys-boards.csv", boards)
    summary = []
    for src,pol,arch in sorted({(r["source"],r["policy"],r["archive"]) for r in boards}):
        group = [r for r in boards if (r["source"],r["policy"],r["archive"])==(src,pol,arch)]
        record = dict(source=src,policy=pol,archive=arch,boards=len(group))
        for key in group[0]:
            if key not in ("source","board","policy","archive"):
                record[key]=sum(r[key] for r in group)
        summary.append(record)
    write_csv(out/"published-keys-summary.csv", summary)
    (out/"published-keys-checks.json").write_text(json.dumps(counts,indent=2)+"\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    local = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence",type=Path,default=local.parent/"revision-evidence-20261205")
    parser.add_argument("--prior",type=Path,default=local.parent/"rank-audit-20261205")
    parser.add_argument("--out",type=Path,default=local/"results")
    args=parser.parse_args()
    run(args.evidence, args.prior, args.out)

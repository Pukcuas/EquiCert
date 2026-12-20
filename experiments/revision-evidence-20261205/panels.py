"""Build every task from the original archives, with panel-level coverage and endpoints."""
import argparse
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

TASKS = ("snli", "mnli_m", "alphanli")
MODELS = ("mobile", "distil", "deberta", "mini2", "base4")


def csvout(path, rows):
    if rows:
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def panel(root, tag, names, ids, choices, old, revised, filt, keep, k, **extra):
    dest = root / "prepared"
    dest.mkdir(exist_ok=True)
    assert choices.shape == old.shape == revised.shape == (len(ids), len(names))
    assert old.min() >= 0 and old.max() <= 1 and revised.min() >= 0 and revised.max() <= 1
    assert len(set(names)) == len(names) and keep.sum() and filt.sum()
    np.savez_compressed(dest / (tag + ".npz"), names=np.array(names), ids=np.array(ids),
        choices=choices.astype(np.int16), old=old.astype(np.int8), revised=revised.astype(np.int8),
        filter_keep=np.array(filt, bool), repair_keep=np.array(keep, bool), k=np.int16(k), **extra)


def old_mmlu(root, prior):
    folder = prior / "robustness/redux-release/prepared"
    f, r = [dict(np.load(folder / ("mmlu-" + k + ".npz"))) for k in ("filter", "repair")]
    for field in ("old", "groups", "ids", "names", "subject"):
        assert np.array_equal(f[field], r[field])
    for sub in np.unique(f["subject"]):
        i = f["subject"] == sub
        panel(root, "mmlu-" + sub, r["names"], r["ids"][i], r["groups"][i], r["old"][i], r["new"][i],
              f["keep"][i], r["keep"][i], 4)


def prep_chaos(root):
    stats = []
    endpoints = []
    for task in TASKS:
        raw = [json.loads(s) for s in (root / "sources" / f"chaosNLI_{task}.jsonl").read_text().splitlines()]
        ids = np.array([str(r["uid"]) for r in raw])
        keys = ["1", "2"] if task == "alphanli" else ["e", "n", "c"]
        oldkey = np.array([keys.index(str(r["old_label"])) for r in raw])
        votes = np.array([r["label_count"] for r in raw], dtype=np.int16)
        direct = np.array([[r["label_counter"].get(k, 0) for k in keys] for r in raw])
        assert np.array_equal(direct, votes) and (votes.sum(1) == 100).all()
        revised = votes.argmax(1)
        keep = (votes == votes.max(1, keepdims=True)).sum(1) == 1
        stored = np.array([keys.index(str(r["majority_label"])) for r in raw])
        assert (revised[keep] == stored[keep]).all()
        vals = []
        for model in MODELS:
            with np.load(root / "predictions" / model / (task + ".npz")) as pred:
                assert np.array_equal(ids, pred["ids"])
                decision = pred["decision"]
                assert decision.min() >= 0 and decision.max() < len(keys)
                vals.append(decision)
        choices = np.stack(vals, axis=1)
        filt = keep & (oldkey == revised)
        for i, name in enumerate(MODELS):
            selected=choices[:,i]
            endpoints.append(dict(task=task,model=name,n=len(ids),old_correct=int((selected==oldkey).sum()),
                author_new_correct=int((selected==stored).sum()),filter_n=int(filt.sum()),
                filter_correct=int((selected[filt]==oldkey[filt]).sum()),repair_n=int(keep.sum()),
                repair_correct=int((selected[keep]==revised[keep]).sum())))
        panel(root, "chaos-" + task, MODELS, ids, choices, choices == oldkey[:, None],
              choices == revised[:, None], filt, keep, len(keys), votes=votes, old_key=oldkey,
              author_key=stored)
        stats.append(dict(task=task, rows=len(raw), models=len(MODELS), annotations=int(votes.sum()),
                          ties=int((~keep).sum()), filter_kept=int(filt.sum()), repair_kept=int(keep.sum())))
    csvout(root / "results/chaos-coverage.csv", stats)
    csvout(root / "results/chaos-model-endpoints.csv", endpoints)


def platinum(root, prior):
    from platinum import PlainCache, native
    from prepare import readfiles
    files = readfiles(prior / "sources/platinum-source.tar.gz")
    api, temperatures, models = native(files)
    stats = []
    math_tasks = {"multiarith", "singleop", "singleq", "gsm8k", "svamp", "bbh_object_counting"}
    for fname in sorted(n for n in files if n.endswith(".parquet")):
        task = fname.split("/")[1]
        rows = pq.read_table(pa.BufferReader(files[fname])).to_pylist()
        cache = PlainCache(io.BytesIO(files["cache/reliability_benchmark_cache_" + task + ".pkl"])).load()
        prior_out = np.load(prior / "platinum/prepared" / ("platinum-" + task + ".npz"))
        assert list(prior_out["names"]) == models
        valid, new, group, retained, changed, singleton, parse_errors = [], [], [], [], [], [], 0
        for row in rows:
            left, right = row["original_target"], row["platinum_target"]
            assert isinstance(left, list) and isinstance(right, list)
            is_kept = row["cleaning_status"] != "rejected"
            retained.append(is_kept)
            changed.append(left != right)
            singleton.append(bool(left) if task in math_tasks else len(set(left)) == 1)
            parser = api["get_parse_fn"](row["platinum_parsing_strategy"])
            old_i, new_i, canonical = [], [], []
            for model in models:
                prompt = api["get_prompt"](row, model)
                response = cache[(prompt, temperatures.get(model, .5), 0, model)]
                try:
                    ans = parser(response)
                except (IndexError, TypeError, ValueError, AttributeError, KeyError):
                    ans = None
                def score(refs):
                    try:
                        return int(api["check_prediction"](ans, refs, prompt, task))
                    except (IndexError, TypeError, ValueError, AttributeError, KeyError):
                        return 0
                old_i.append(score(left))
                new_i.append(score(right))
                if task in math_tasks:
                    try:
                        ident = ("number", float(ans))
                    except (ValueError, TypeError):
                        ident = ("parse", repr(ans))
                else:
                    ident = (type(ans).__name__, repr(ans))
                canonical.append(ident)
                if ans is None:
                    parse_errors += 1
            groups = {v: n for n, v in enumerate(dict.fromkeys(canonical))}
            group.append([groups[v] for v in canonical])
            valid.append(old_i)
            new.append(new_i)
        old, repaired = np.array(valid), np.array(new)
        keep = np.array(retained)
        different = np.array(changed)
        assert np.array_equal(repaired, prior_out["old"]) and np.array_equal(keep, prior_out["keep"])
        # Open reference sets may accept multiple different answers, even in tasks presented as choices.
        panel(root, "platinum-" + task, models, prior_out["ids"], np.array(group), old, repaired, keep, keep, 0,
              single_old=np.array(singleton,bool))
        stats.append(dict(task=task, rows=len(rows), models=len(models), kept=int(keep.sum()),
            raw_reference_lists_changed=int(different.sum()), retained_lists_changed=int((different&keep).sum()),
            rows_any_score_changed=int(((old!=repaired).any(1)&keep).sum()),
            retained_answers_changed=int((old[keep]!=repaired[keep]).sum()), null_or_parse_outputs=parse_errors))
    csvout(root / "results/platinum-references.csv", stats)


def main(root, prior, which):
    sys.path.insert(0, str(prior.resolve()))
    (root / "results").mkdir(exist_ok=True)
    if which in ("old", "all"):
        old_mmlu(root, prior)
        platinum(root, prior)
    if which in ("chaos", "all"):
        prep_chaos(root)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("which", choices=("old","chaos","all"), default="all", nargs="?")
    a=parser.parse_args()
    main(a.root,a.prior,a.which)

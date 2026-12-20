"""Score int8 multilingual MiniLM output diversity with the fixed December 12 audit."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import time

import extras
from extras import base, np, ROOT, BUDGETS, SEEDS, threadpool_limits


def replay(board):
    feature = ROOT / ("diversity-" + board + "-features.npz")
    with np.load(feature, allow_pickle=False) as f:
        keys, names = f["keys"].tolist(), f["systems"].tolist()
        u, info = f["score"], json.loads(str(f["info"]))
    assert info["model"] == "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    assert info["quantization"] == "qint8_arm64"
    assert info["provider"] == ["CPUExecutionProvider"]
    assert len(keys) == len(u) and np.isfinite(u).all()
    _,_,raw_keys,raw_info = base.mt_data(board.split("-")[-1])
    assert keys == [list(k) for k in raw_keys] and names == raw_info["systems"]
    old_meta = json.load(gzip.open(ROOT / f"extras-{board}.meta.json.gz"))
    assert old_meta["keys"] == keys and old_meta["systems"] == names
    n = len(keys)
    queues = {}
    for seed in SEEDS:
        tie = base.audit.priority(board, seed, n)
        begin = time.perf_counter()
        order = np.lexsort((tie, -u))
        assert np.all(u[order[:-1]] >= u[order[1:]])
        assert sorted(order.tolist()) == list(range(n))
        queues[seed] = (order, time.perf_counter()-begin)
    # The revised grades are not passed to the feature model or to the selector.
    values = base.load(board)
    pub, y, new, keep = values
    assert keep.all() and pub.margin == 10 and new.shape == (n,len(names))
    assert np.array_equal(pub.arc.left, old_meta["left"]) and np.array_equal(pub.arc.right, old_meta["right"])
    assert np.array_equal(y.sum(0), old_meta["truth"])
    rows = []
    for seed in SEEDS:
        order, seconds = queues[seed]
        for budget in BUDGETS:
            k = (n * budget + 99) // 100
            ids = order[:k]
            native = new[ids].mean(0)
            metrics = base.assess(*values, ids, native)
            low = pub.arc.lo.copy()
            high = pub.arc.hi.copy()
            low[ids] = high[ids] = y[ids]
            lower, upper = low.sum(0), high.sum(0)
            assert (lower > 0).sum() == metrics["yes"]
            assert ((lower > 0) | (upper <= 0)).sum() == metrics["decided"]
            assert (lower <= y.sum(0)).all() and (upper >= y.sum(0)).all()
            corrected = pub.arc.bits.mean(0) + (new[ids]-pub.arc.bits[ids]).mean(0)
            assert np.isclose(np.abs(corrected-new.mean(0)).mean(),metrics["mae"])
            rows.append(dict(board=board, source=base.source_tag(board), method="diversity_lm_int8",
                  budget=budget, paid=k, n=n, systems=len(names), seed=seed, **metrics, elapsed=seconds,
                  soft_unknown=None, soft_tau=None, soft_mae=None, ids=ids.tolist(), native=native.tolist(),
                  lower=lower.tolist(),upper=upper.tolist()))
    assert len(rows) == len(BUDGETS)*len(SEEDS)
    meta = dict(old_meta, model_info=info,features_sha256=extras.sha(feature),
                model_source_sha256=extras.sha(ROOT/"diversity_model.py"),
                replay_source_sha256=extras.sha(Path(__file__)))
    stem = ROOT / ("diversity-" + board)
    for suffix, data in ((".jsonl.gz",rows),(".meta.json.gz",[meta])):
        out = "".join(json.dumps(x,separators=(",",":"),allow_nan=False)+"\n" for x in data)
        stem.with_suffix(suffix).write_bytes(gzip.compress(out.encode(),compresslevel=5,mtime=0))
    with stem.with_suffix(".csv").open("w",newline="") as fp:
        writer = csv.DictWriter(fp, [k for k,v in rows[0].items() if not isinstance(v,list)], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(board, "N", n, "systems", len(names), "flips", rows[0]["flips"], "eligible", rows[0]["eligible"],
          "int8 seconds", round(info["seconds"],2), "unique priorities",len(np.unique(u)),flush=True)
    for b in BUDGETS:
        print(b,[(r["yes"],r["decided"],round(r["mae"]*100,3),round(r["native_mae"]*100,3)) for r in rows if r["budget"]==b],flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        for panel in base.FRESH:
            replay(panel)

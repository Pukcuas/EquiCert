"""Matched checks for soft-label acquisition and output diversity, on CPU only."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import re
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "foldbench-20261212-comparison"))
import compare as base
import kmedoids
import numpy as np
from scipy.special import logit, softmax
from threadpoolctl import threadpool_limits

NLI = ("chaos-snli", "chaos-mnli_m", "chaos-alphanli")
SYSTEMS = ("mobile", "distil", "deberta", "mini2", "base4")
APW = ("apw_prob", "apw_logit")
LURE = ("proxy_pe", "proxy_nll", "proxy_ce")
BUDGETS, SEEDS = base.BUDGETS, base.SEEDS
assert BUDGETS == (20, 50, 75, 90) and SEEDS == (0, 1, 2)
PROXY = "mobile"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(board):
    if board in base.FRESH:
        return [base.SRC / ("mqm-" + board.split("-")[-1] + ".tar.gz")]
    task = board.split("-")[-1]
    root = ROOT if board == "wanli" else base.QA.parent
    data = ROOT / "wanli.npz" if board == "wanli" else base.QA / (board + ".npz")
    return [data] + [root / "predictions" / name / (task + ".npz") for name in SYSTEMS]


def old_probs(board, files):
    # No revised grades, votes, keep flags or new labels enter these selectors.
    with np.load(files[0]) as data:
        names = data["names"].astype(str).tolist()
        ids = data["ids"].astype(str)
        choices, old, key = data["choices"], data["old"], data["old_key"].astype(int)
    assert sorted(names) == sorted(SYSTEMS)
    n = len(ids)
    assert key.shape == (n,) and np.array_equal(choices == key[:, None], old)
    probs = []
    for j, system in enumerate(names):
        with np.load(files[1 + SYSTEMS.index(system)]) as f:
            assert np.array_equal(f["ids"].astype(str), ids)
            z = f["logits"].astype(np.float64)
            assert z.shape == (n * (2 if board == "chaos-alphanli" else 1), 3)
            p = softmax(z, axis=1)
            if board == "chaos-alphanli":
                # Each choice was a separate premise-hypothesis pair. Keep the old argmax.
                p = p[:, 0].reshape(n, 2)
                p = p / p.sum(axis=1, keepdims=True)
            assert np.array_equal(p.argmax(1), choices[:, j])
            if "decision" in f:
                assert np.array_equal(p.argmax(1), f["decision"])
            probs.append(p)
    p = np.stack(probs, axis=1)
    assert np.isfinite(p).all() and (p > 0).all() and (p < 1).all()
    assert np.allclose(p.sum(2), 1) and (key >= 0).all() and (key < p.shape[2]).all()
    prior = p[np.arange(n), :, key]
    proxy = p[:, names.index(PROXY)]
    acq = dict(proxy_pe=-(proxy * np.log(proxy)).sum(1),
               proxy_nll=-np.log(proxy[np.arange(n), key]),
               proxy_ce=-(proxy * np.log(p).mean(axis=1)).sum(1))
    assert all(np.isfinite(x).all() and (x >= 0).all() for x in acq.values())
    dist = {}
    for method, x in zip(APW, (prior, logit(prior))):
        # FasterPAM and nearest anchor assignment as in optimal_valset_validation.py.
        # The APW release uses raw correct-class probabilities. Sec. 4 uses logits.
        assert (np.ptp(x, axis=1) > 0).all()
        corr = np.corrcoef(x)
        assert np.isfinite(corr).all()
        np.fill_diagonal(corr, 1.0)
        dist[method] = 1 - corr
    return names, ids.tolist(), p, acq, dist


def anchors(distance, k, seed):
    ids = np.asarray(kmedoids.fasterpam(distance, k, init="random", random_state=seed,
                                        n_cpu=1).medoids, dtype=int)
    cluster = np.argmin(distance[ids, :], axis=0)
    w = np.bincount(cluster, minlength=k) / len(distance)
    assert len(ids) == len(set(ids)) == k and np.isclose(w.sum(), 1.0)
    return ids, w


def sample(u, tie, seed):
    pool = np.argsort(tie)
    rng = np.random.default_rng(seed)
    ids, q = [], []
    while pool.size:
        probs = base.pmf(None, u[pool], 0.1)
        j = rng.multinomial(1, probs).argmax()
        ids.append(pool[j])
        q.append(probs[j])
        pool = np.delete(pool, j)
    assert min(q) > 0 and len(set(ids)) == len(u)
    return np.asarray(ids), np.asarray(q)


def wmt_scores(board, path, lm):
    _, _, keys, meta = base.mt_data(board.split("-")[-1])
    names = meta["systems"]
    texts = defaultdict(set)
    with tarfile.open(path, "r:gz") as t:
        member, = [m for m in t if m.name.endswith(".tsv") and not Path(m.name).name.startswith("._")]
        fp = t.extractfile(member)
        assert fp.readline().decode().split("\t")[6] == "target"
        for raw in fp:
            entry = raw.decode().rstrip("\n").split("\t")
            if len(entry) < 7 or entry[0] not in names or not entry[4]:
                continue
            # Remove human error span boundaries. Discard rater, severity and metadata.
            text = " ".join(re.sub(r"</?v>", "", entry[6]).replace(chr(96), "'").split())
            texts[tuple(entry[1:4]), entry[0]].add(text)
    def unique(k, name):
        text, = texts[k, name]
        return text
    rows = [{"tgt": {m: unique(k, m) for m in names}} for k in keys]
    dice = base.source_fn("tacl_methods.py", "diversity_unigram")
    scores = {"diversity_unigram": np.asarray(dice(rows))}
    if lm:
        from sentence_transformers import SentenceTransformer
        encoder = SentenceTransformer(str(lm), device="cpu", local_files_only=True)
        out = [x for r in rows for x in r["tgt"].values()]
        emb = encoder.encode(out, normalize_embeddings=False, show_progress_bar=False)
        emb = np.asarray(emb).reshape(len(keys), len(names), -1)
        a, b = np.triu_indices(len(names), 1)
        scores["diversity_lm"] = -np.asarray([(v @ v.T)[a, b].mean() for v in emb])
    assert all(np.isfinite(x).all() for x in scores.values())
    return names, keys, scores


def soft_apw(paid_p, grades, keep, w):
    # Recover the paid new key *only* when implied by the paid bits. No hidden key access.
    allowed = ((paid_p.argmax(2)[:, :, None] == np.arange(paid_p.shape[-1]))
               == grades[:, :, None]).all(axis=1)
    assert (allowed[keep].sum(1) >= 1).all()
    uncertain = (allowed.sum(1) != 1) & keep & (w > 0)
    if uncertain.any():
        return None, int(uncertain.sum())
    by_model = paid_p[np.arange(len(w)), :, allowed.argmax(1)]
    return w @ (by_model * keep[:, None]), 0


def replay(board, files, lm):
    if board in base.FRESH:
        names, keys, scores = wmt_scores(board, files[0], lm)
        p, acq, dist = None, {}, {}
    else:
        names, keys, p, acq, dist = old_probs(board, files)
        scores = {}
    # These objects are only used for the common audit and for scoring paid entries.
    if board == "wanli":
        values = base.development(files[0])
        assert not values[0].has_withdrawals and values[3].all()
    else:
        values = base.load(board)
    pub, y, new, keep = values
    n = len(keys)
    assert pub.margin == 10 and new.shape == (n, len(names))
    rows = []
    for seed in SEEDS:
        tie = base.audit.priority(board, seed, n)
        for method in (*dist, *acq, *scores):
            start = time.perf_counter()
            if method in acq:
                order, q = sample(acq[method], tie, seed)
            elif method in scores:
                order = np.lexsort((tie, -scores[method]))
            for budget in BUDGETS:
                k = (n * budget + 99) // 100
                extra = {}
                if method in dist:
                    ids, weights = anchors(dist[method], k, seed)
                else:
                    ids = order[:k]
                assert len(ids) == len(set(ids)) == k
                observed = new[ids] * keep[ids, None]
                soft = unknown = None
                if method in dist:
                    native = weights @ observed
                    extra["weights"] = weights.tolist()
                    soft, unknown = soft_apw(p[ids], new[ids], keep[ids], weights)
                elif method in acq:
                    estimator = base.LUREEstimator(lambda x, _, weights: (x * weights[:, None]).mean(0))
                    native = estimator.estimate(observed, None, q[:k], n)
                    extra["draw_prob"] = q[:k].tolist()
                else:
                    native = observed.mean(0)
                elapsed = time.perf_counter() - start
                metrics = base.assess(*values, ids, native)
                gold = (new * keep[:, None]).sum(0)
                lower = pub.arc.lo.sum(0) + (y[ids] - pub.arc.lo[ids]).sum(0)
                upper = pub.arc.hi.sum(0) + (y[ids] - pub.arc.hi[ids]).sum(0)
                assert np.all(lower <= y.sum(0)) and np.all(y.sum(0) <= upper)
                assert int((lower > 0).sum()) == metrics["yes"]
                assert int(((lower > 0) | (upper <= 0)).sum()) == metrics["decided"]
                rows.append(dict(board=board, source=base.source_tag(board), method=method, budget=budget,
                    paid=k, n=n, systems=len(names), seed=seed, **metrics, elapsed=elapsed,
                    soft_unknown=unknown, soft_tau=base.corr(soft, gold) if soft is not None else None,
                    soft_mae=float(np.abs(soft - gold/n).mean()) if soft is not None else None,
                    ids=ids.tolist(), native=native.tolist(), lower=lower.tolist(), upper=upper.tolist(),
                    **extra))
                start = time.perf_counter()
    assert len(rows) == len(SEEDS)*len(BUDGETS)*(len(acq)+len(scores)+len(dist))
    meta = dict(board=board, systems=names, keys=keys, left=pub.arc.left.tolist(),
                right=pub.arc.right.tolist(), truth=y.sum(0).tolist(),
                proxy=PROXY if acq else None, input_sha256={str(p.relative_to(ROOT.parent)): sha(p) for p in files},
                versions={k: importlib.metadata.version(k) for k in ("numpy", "scipy", "kmedoids")})
    return rows, meta


def write(board, rows, meta):
    stem = ROOT / ("extras-" + board)
    for suffix, content in ((".jsonl.gz", rows), (".meta.json.gz", [meta])):
        data = "".join(json.dumps(x, allow_nan=False, separators=(",", ":")) + "\n" for x in content)
        dest = stem.with_suffix(suffix)
        tmp = dest.with_suffix(".partial")
        tmp.write_bytes(gzip.compress(data.encode("utf-8"), compresslevel=5, mtime=0))
        tmp.replace(dest)
    csv_path = stem.with_suffix(".csv")
    tmp = csv_path.with_suffix(".partial")
    with tmp.open("w", newline="") as out:
        writer = csv.DictWriter(out, [k for k,v in rows[0].items() if not isinstance(v,list)],
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(csv_path)
    print(board, len(rows), "rows", "eligible", rows[0]["eligible"], "flips", rows[0]["flips"],
          "50% yes/decided", {m: [(x["yes"],x["decided"]) for x in rows if x["method"] == m and x["budget"] == 50]
                               for m in sorted({r["method"] for r in rows})}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("block", choices=["all", "chaos", "wmt", "wanli"], default="all", nargs="?")
    ap.add_argument("--lm", type=Path, help="Existing local paraphrase-multilingual-MiniLM-L12-v2 folder")
    args = ap.parse_args()
    groups = {"chaos": NLI, "wmt": base.FRESH, "wanli": ("wanli",)}
    with threadpool_limits(1):
        for group, boards in groups.items():
            if args.block not in ("all", group):
                continue
            for board in boards:
                paths = inputs(board)
                if board == "wanli" and args.block == "all" and not all(x.is_file() for x in paths):
                    print("WANLI inputs incomplete. Run extras.py wanli after prediction.", flush=True)
                    continue
                write(board, *replay(board, paths, args.lm))

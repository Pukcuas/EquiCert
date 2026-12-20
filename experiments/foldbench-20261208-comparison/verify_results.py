"""Second implementation of signed thresholds and interval scoring, reading saved decisions from disk."""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read_csv(name):
    with (HERE / "results" / name).open() as f:
        return list(csv.DictReader(f))


def check_sources():
    for directory in (HERE / "sources").iterdir():
        manifest = json.loads((directory / "source.json").read_text())
        for key, fields in (manifest.get("verified_files") or manifest["files"]).items():
            filename = key if key.endswith(".py") else key+".py"
            content = (directory / filename).read_bytes()
            assert hashlib.sha256(content).hexdigest() == fields["sha256"]
            assert hashlib.sha1(b"blob "+str(len(content)).encode()+b"\0"+content).hexdigest() == fields["git_blob"]


def old_pairs(old):
    totals, n = old.sum(0), len(old)
    pairs = [(i,j) for i,j in itertools.permutations(range(old.shape[1]),2) if (totals[j]-totals[i])*100>n]
    return np.array(pairs, dtype=int).T


def check_counts(row, target, lower, upper, n):
    yes, no = lower*100>n, upper*100<=n
    assert not (yes & ~target).any() and not (no & target).any() and not (yes & no).any()
    assert (yes.sum(), (yes | no).sum()) == (int(row["confirmed"]), int(row["decided"]))


def tau_b(first, second):
    i,j = np.triu_indices(len(first),1)
    x, y = np.sign(first[i]-first[j]), np.sign(second[i]-second[j])
    return float(np.dot(x,y)) / math.sqrt(np.count_nonzero(x) * np.count_nonzero(y))


def check_queries(archive):
    rows = read_csv("published-queries.csv") + read_csv("emnlp-queries.csv")
    seen = set()
    for board in sorted({row["board"] for row in rows}):
        if board == "challenge23":
            path, group, revised = "syn-regrade/data/challenge23.npz", "groups", "new"
        else:
            name, revised = board.split("-")
            path, group = "data/"+name+".npz", "raw_group"
        with np.load(archive / path) as f:
            old, new, groups, names = f["old"].astype(int),f[revised].astype(int),f[group],f["ids"].astype(str)
        left,right = old_pairs(old)
        n=len(new)
        obs = new[:,left]-new[:,right]
        target = 100*obs.sum(0)>n
        diff = groups[:,left]!=groups[:,right]
        # An unknown pair can differ by -1 only if the old loser may miss and its opponent may hit.
        can_lose = old[:,left]==0 if revised=="loosen" else np.ones_like(diff)
        can_win = old[:,right]==0 if revised=="loosen" else np.ones_like(diff)
        floor, ceiling = -(diff & can_lose).astype(int), (diff & can_win).astype(int)
        for row in [r for r in rows if r["board"]==board]:
            index = (board,row["method"],int(row["budget"]),int(row["seed"]))
            assert index not in seen
            seen.add(index)
            paid = np.array(row["order"].split(),int)
            visit = np.zeros(n,bool)
            visit[paid]=True
            assert len(set(paid))==len(paid)==int(row["paid"])==math.ceil(n*int(row["budget"])/100)
            assert list(names[paid])==json.loads(row["query_ids"])
            assert (len(target),int(target.sum()))==(int(row["eligible"]),int(row["true_flips"]))
            low=np.where(visit[:,None],obs,floor).sum(0)
            high=np.where(visit[:,None],obs,ceiling).sum(0)
            check_counts(row,target,low,high,n)
            estimate = old.sum(0)*len(paid) + (new[paid].sum(0)-old[paid].sum(0))*n
            assert np.isclose(tau_b(estimate,new.sum(0)),float(row["tau_b"]))
            assert np.isclose(np.abs(estimate/(n*len(paid))-new.mean(0)).mean(),float(row["mae"]))
            if row["method"].startswith("li_xiong_"):
                native = new[paid].sum(0)
                assert np.isclose(tau_b(native,new.sum(0)),float(row["native_tau_b"]))
                assert np.isclose(np.linalg.norm(native/len(paid)-new.mean(0)),float(row["native_l2"]))
                assert np.isclose(np.abs(native/len(paid)-new.mean(0)).mean(),float(row["native_mae"]))
            if row["method"].startswith("mrmr_"):
                from sources.mrmr_eval.mrmr import MRMRPred_MID_y, MRMRPred_MIQ_y
                cls = MRMRPred_MID_y if row["method"]=="mrmr_mid" else MRMRPred_MIQ_y
                model = cls().fit(old.T.astype(float), coreset_size=len(paid), seed=int(row["seed"]))
                assert np.array_equal(model.get_coreset(),paid)
                native = model.predict(new[paid].T.astype(float))
                assert np.isclose(tau_b(native,new.sum(0)),float(row["native_tau_b"]))
                assert np.isclose(np.abs(native-new.mean(0)).mean(),float(row["native_mae"]))
    native_rows=sum(bool(row["native_tau_b"]) for row in rows)
    assert (len(rows),native_rows)==(348,168)
    return len(rows),native_rows


def check_grades(archive):
    zero, grid, stops = (read_csv(n) for n in ("zero-evidence.csv","fixed-prefix.csv","factorial-stop.csv"))
    with gzip.open(HERE/"results/schedules.json.gz","rt") as f:
        schedules=json.load(f)
    for board in dict.fromkeys(row["board"] for row in zero):
        with np.load(archive/"finite-grade/data"/(board+".npz")) as f:
            pred, gold, categories = (f[k] for k in ("pred","truth","classes"))
        n,m=pred.shape
        fine=pred==gold[:,None]
        # The abstention has its own class that no possible truth shares.
        pred_class=np.append(categories,max(categories)+1)[pred]
        new=(pred_class==categories[gold,None]).astype("i1")
        a,b=old_pairs(fine)
        actual=new[:,a]-new[:,b]
        target=100*actual.sum(0)>n
        for kind in ("none","hits","misses","joint"):
            low=np.full((n,len(a)),2,dtype="i1")
            high=np.full_like(low,-2)
            for label in range(len(categories)):
                hit=(pred==label)
                allow=np.ones(n,bool)
                if kind in ("hits","joint"):
                    allow &= (~fine|hit).all(1)
                if kind in ("misses","joint"):
                    allow &= (fine|~hit).all(1)
                row_ids=np.flatnonzero(allow)
                values=(pred_class[row_ids]==categories[label]).astype("i1")
                difference=values[:,a]-values[:,b]
                low[row_ids]=np.minimum(low[row_ids],difference)
                high[row_ids]=np.maximum(high[row_ids],difference)
            assert (low<=actual).all() and (actual<=high).all()
            row=next(x for x in zero if x["board"]==board and x["evidence"]==kind)
            assert int(row["true_flips"])==int(target.sum())
            check_counts(row,target,low.sum(0),high.sum(0),n)
            for item in [r for r in grid if r["board"]==board and r["certificate_evidence"]==kind]:
                p=schedules["/".join((board,item["selector_evidence"],item["selection"]))]
                marked=set(p)
                assert len(marked)==len(p)
                purchased=(p+[j for j in range(n) if j not in marked])[:int(item["paid"])]
                bought=np.zeros(n,bool);bought[purchased]=True
                check_counts(item,target,np.where(bought[:,None],actual,low).sum(0),np.where(bought[:,None],actual,high).sum(0),n)
            for item in [r for r in stops if r["board"]==board and r["selector_evidence"]==kind]:
                p=schedules["/".join((board,kind,item["selection"]))]
                assert len(p)==int(item["paid"])
                bought=np.zeros(n,bool);bought[p]=True
                check_counts(item,target,np.where(bought[:,None],actual,low).sum(0),np.where(bought[:,None],actual,high).sum(0),n)
                if p:
                    bought[p[-1]]=False
                    low_prev=np.where(bought[:,None],actual,low).sum(0)
                    high_prev=np.where(bought[:,None],actual,high).sum(0)
                    assert np.any((100*low_prev<=n)&(100*high_prev>n))
    assert (len(zero),len(grid),len(stops))==(28,336,28)
    return dict(zero=len(zero),same_paid_prefix=len(grid),stop=len(stops))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--archive",type=Path,required=True)
    archive=parser.parse_args().archive
    check_sources()
    query_rows,native_rows=check_queries(archive)
    receipt=dict(published_protocol_runs=query_rows,native_prediction_checks=native_rows,grade_ablations=check_grades(archive),
                 observed_false_certificates=0,matched_two_author_source_hashes=True)
    (HERE/"results/verification.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(receipt)


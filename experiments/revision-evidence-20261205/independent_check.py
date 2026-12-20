"""Independent scalar, enumerated bounds and stopping times; check authoritative bytes and endpoints."""
import argparse
import csv
from functools import lru_cache
import gzip
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

CHAOS={"snli":"99f9015ddda7d85f66a087452bc30d53974314fe27e7d589e2f41ad44bd509c1",
       "mnli_m":"8eb49b589488e7b1a9ec95fb8a864bd50f0509b4f808eed0aed3f8167617664d",
       "alphanli":"f55817ecc11a02ba3030cd7d2c567d23843456809020723abad53f4fde024c9e"}


@lru_cache(maxsize=None)
def marginal(old_a,old_b,equal,k,one,arm):
    if arm=="filter_exact":
        options=[0,1000*(old_a-old_b)-10]
    else:
        universe=range(k or 4)
        if arm=="repair_bits":
            gold={0} if k or one else {0,1}
            models=[(a,b) for a,b in itertools.product(universe,repeat=2) if (a in gold)==bool(old_a) and (b in gold)==bool(old_b)]
        else:
            models=[(0,0 if equal else 1)]
        options=[0]+[1000*(int(a==key)-int(b==key))-10 for a,b in models for key in universe]
    return min(options),max(options)


def read(file):
    with gzip.open(file,"rt") as f:return list(csv.DictReader(f))


def run(root,prior):
    out=root/"results"
    for task,expected in CHAOS.items():
        p=root/"sources"/f"chaosNLI_{task}.jsonl";assert hashlib.sha256(p.read_bytes()).hexdigest()==expected
    sha=hashlib.sha256((root/"refine-logs/EXPERIMENT_PLAN.md").read_bytes()).hexdigest()
    assert sha=="1e66870b5c2efc885017c2cc14d397354d69d0d333d4f101b0da2d398877dedb"
    files_checked=0;spec=json.loads((root/"sources/models/manifest.json").read_text())
    for name,rec in spec.items():
        for key,v in rec["files"].items():
            f=root/"sources/models"/name/Path(key).name
            assert f.stat().st_size==v["size"]
            with f.open("rb") as stream:
                if v.get("lfs"):
                    assert hashlib.file_digest(stream,"sha256").hexdigest()==v["lfs"]["sha256"]
                else:
                    raw=stream.read()
                    assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\x00"+raw).hexdigest()==v["blobId"]
            files_checked+=1
    logits_checked=0
    for task in CHAOS:
        truth=[json.loads(s) for s in (root/"sources"/f"chaosNLI_{task}.jsonl").read_text().splitlines()]
        p=dict(np.load(root/"prepared"/("chaos-"+task+".npz")))
        for col,model in enumerate(p["names"]):
            batch=dict(np.load(root/"predictions"/str(model)/(task+".npz")))
            assert list(batch["ids"])==[str(r["uid"]) for r in truth]
            if task=="alphanli":
                # Stable log posterior of entailment, independently from the producer's softmax.
                x=batch["logits"].astype("f8")
                logs=x[:,0]-np.logaddexp.reduce(x,axis=1)
                picked=logs.reshape(-1,2).argmax(1)
            else:
                picked=batch["logits"].argmax(1)
            assert np.array_equal(picked,p["choices"][:,col])
            logits_checked+=len(picked)
    # Check every source panel's endpoint counts by unordered pair looping and integer arithmetic.
    all_end=0;fields=0;replayed=0;monotone=0
    for subset,where in (("old","prepared"),("chaos","prepared"),("harmonized","harmonized")):
        records=read(out/(subset+"-endpoints.csv.gz"));by={}
        for row in read(out/(subset+"-pairs.csv.gz")):
            by.setdefault(row["board"],{}).setdefault(row["arm"],[]).append(row)
        for board in sorted({r["board"] for r in records}):
            d=dict(np.load(root/where/(board+".npz")))
            names=list(d["names"]);o=d["old"]; choices=d["choices"]; k=int(d["k"]);n=len(o)
            f=d["filter_keep"];r=d["repair_keep"];rf=d["revised"];ones=d.get("single_old",np.ones(n,bool))
            oldtot=o.sum(0); ca=o[f].sum(0); cb=rf[r].sum(0)
            for row in [x for x in records if x["board"]==board]:
                units=int(round(10*float(row["margin"])));use=ca if row["rule"]=="filter" else cb
                kept=int((f if row["rule"]=="filter" else r).sum())
                eligible=flipped=0
                for i,j in itertools.combinations(range(len(names)),2):
                    if abs(int(oldtot[i]-oldtot[j]))*1000<=n*units:continue
                    eligible+=1
                    sign=1 if oldtot[i]<oldtot[j] else -1
                    flipped+=sign*int(use[i]-use[j])*1000>kept*units
                assert (int(row["old_eligible"]),int(row["reversals"]),int(row["retained"]))==(eligible,flipped,kept)
                all_end+=1
            if board not in by:continue
            rows=by[board]
            for arm1,arm2 in (("filter_exact","filter_wide"),("repair_full","repair_bits")):
                for l,h in zip(rows[arm1],rows[arm2],strict=True):
                    assert (l["challenger"],l["leader"],l["flip"])==(h["challenger"],h["leader"],h["flip"])
                    assert int(h["old_lower"])<=int(l["old_lower"])<=int(l["old_upper"])<=int(h["old_upper"])
                    for method in ("uniform","old_bits","answers","entropy","second_moment"):
                        assert int(l[method])<=int(h[method]);monotone+=1
                        if k==2 and arm1=="repair_full":assert l[method]==h[method]
            for arm,rr in rows.items():
                # First, centre and last entries spread checks across the old-eligible list.
                for j in sorted({0,len(rr)//2,len(rr)-1}):
                    row=rr[j];ai=names.index(row["challenger"]);bi=names.index(row["leader"])
                    labels=[marginal(int(x),int(y),bool(v==z),k,bool(single),arm)
                            for x,y,v,z,single in zip(o[:,ai],o[:,bi],choices[:,ai],choices[:,bi],ones)]
                    low=np.array([q[0] for q in labels]);high=np.array([q[1] for q in labels])
                    assert low.sum()==int(row["old_lower"]) and high.sum()==int(row["old_upper"])
                    keep,grades=(f,o) if arm.startswith("filter") else (r,rf)
                    real=(1000*(grades[:,ai].astype("i4")-grades[:,bi])-10)*keep
                    assert ((low<=real)&(real<=high)).all()
                    fields+=len(low)
                    accum=0;tag=int.from_bytes(hashlib.sha256(board.encode()).digest()[:4],"little")
                    for seed in range(32):
                        tie=np.random.default_rng([20261205,tag,seed]).permutation(n)
                        order=sorted(range(n),key=lambda z:tie[z])
                        # Check the certificate immediately before and at the first crossing via binary search.
                        gains=(real-low)[order].cumsum();cuts=(high-real)[order].cumsum()
                        left,right=0,n
                        while left<right:
                            mid=(left+right)//2
                            lower=low.sum()+(gains[mid-1] if mid else 0)
                            upper=high.sum()-(cuts[mid-1] if mid else 0)
                            if lower>0 or upper<=0:right=mid
                            else:left=mid+1
                        accum+=left;replayed+=1
                    assert int(row["uniform"])==accum
    with (out/"reference-edits.csv").open() as f:
        for rec in csv.DictReader(f):
            assert int(rec["kept"])==sum(int(v) for k,v in rec.items() if k not in ("task","kept"))
    votes=read(out/"vote-panels.csv.gz")
    for x in votes:
        assert int(x["confirmed"])==sum(int(x[k]) for k in ("second_supports","second_within_margin","second_prefers_original"))
        if x["budget"]=="100":
            assert int(x["confirmed"])+int(x["exclusions"])==int(x["eligible"])
    result=dict(protocol_sha256=sha,source_human_files=len(CHAOS),verified_model_files=files_checked,
        rederived_model_decisions=logits_checked,independently_counted_endpoints=all_end,
        enumerated_item_pair_arm_bounds=fields,independent_uniform_stopping_times=replayed,
        matched_information_monotonicity_checks=monotone,vote_audit_rows=len(votes))
    (out/"independent-check.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("prior",type=Path)
    a=p.parse_args();run(a.root,a.prior)

"""Replay maintenance notifications before adjudication. Compare metadata-only skipping and skipping every record with globally fixed contributions."""
import argparse
from collections import defaultdict
import csv
import sys
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from audit_new import SEEDS, SCALE, MARGIN, bounds, pairs, priority
from panels import csvout


def public_changes(root, prior):
    sys.path.insert(0,str(prior.resolve()))
    from prepare import readfiles
    files=readfiles(prior/"sources/platinum-source.tar.gz")
    out={}
    for name in sorted(s for s in files if s.endswith(".parquet")):
        task=name.split("/")[1]
        rows=pq.read_table(pa.BufferReader(files[name]),columns=["cleaning_status","original_target","platinum_target"]).to_pylist()
        out["platinum-"+task]=np.array([r["cleaning_status"]!="rejected" and r["original_target"]!=r["platinum_target"] for r in rows])
    return out


def run(root,prior,skip_resolved=False):
    public=public_changes(root,prior)
    records=[];samples=0
    for p in sorted((root/"prepared").glob("*.npz")):
        tag=p.stem
        if tag.startswith("chaos-"):continue
        board=dict(np.load(p));old=board["old"];pred=board["choices"];n=len(old)
        group="mmlu" if tag.startswith("mmlu-") else "platinum-native"
        kept=board["repair_keep"];candidates=public[tag] if tag in public else (kept&~board["filter_keep"])
        assert not (candidates&~kept).any()
        fixed=kept&~candidates
        assert np.array_equal(old[fixed],board["revised"][fixed])
        a,b=pairs(old)
        if not len(a):continue
        olddelta=old[:,a].astype("i4")-old[:,b]
        real=(SCALE*(board["revised"][:,a].astype("i4")-board["revised"][:,b])-MARGIN)*kept[:,None]
        scores=(olddelta!=0).sum(1)
        for visibility,notified in (("none",np.ones(n,bool)),("retention",kept),("changed_ids",candidates)):
            for archive in ("repair_bits","repair_full"):
                lo,hi=bounds(old,pred,int(board["k"]),a,b,archive,single_old=board.get("single_old"))
                if visibility!="none":
                    # The retained weight is now known. Zero relative score contributes exactly minus the margin.
                    same=(lo==-MARGIN)&(hi==0)
                    lo=np.where(same,-MARGIN,-SCALE-MARGIN);hi=np.where(same,-MARGIN,SCALE-MARGIN)
                    # Announced rejections can be resolved before opening the first question.
                    lo[~kept]=hi[~kept]=0
                if visibility=="changed_ids":
                    declared=(SCALE*olddelta-MARGIN)*kept[:,None]
                    lo[fixed]=declared[fixed];hi[fixed]=declared[fixed]
                unknown = notified & np.any(lo!=hi,axis=1) if skip_resolved else notified
                assert (lo[~unknown]==hi[~unknown]).all()
                assert (real>=lo).all() and (real<=hi).all()
                known=lo[~unknown].sum(0);truth=real[unknown]
                lower=lo[unknown];upper=hi[unknown]
                initial_low=lo.sum(0);initial_high=hi.sum(0)
                zero=int(((initial_low>0)|(initial_high<=0)).sum())
                is_flip=real.sum(0)>0
                total=positive=0
                for seed in range(SEEDS):
                    rank=priority(tag,seed,n)
                    order=np.lexsort((rank[unknown],-scores[unknown]))
                    if len(order):
                        # Incorporate the shared, paid-cost-free offset in every prefix.
                        lower_sum=initial_low+np.cumsum((truth-lower)[order],axis=0)
                        upper_sum=initial_high-np.cumsum((upper-truth)[order],axis=0)
                        stop=np.where((initial_low>0)|(initial_high<=0),0,((lower_sum>0)|(upper_sum<=0)).argmax(0)+1)
                        assert np.array_equal(lower_sum[-1],real.sum(0)) and np.array_equal(upper_sum[-1],real.sum(0))
                    else:stop=np.zeros(len(a),int)
                    # Independently update one comparison per board/seed with scalar running bounds.
                    z=seed%len(a);low=int(known[z]+lower[:,z].sum());high=int(known[z]+upper[:,z].sum());count=0
                    for idx in order:
                        if low>0 or high<=0:break
                        low+=int(truth[idx,z]-lower[idx,z]);high+=int(truth[idx,z]-upper[idx,z]);count+=1
                    assert count==stop[z];samples+=1
                    total+=int(stop.sum());positive+=int(stop[is_flip].sum())
                records.append(dict(source=group,board=tag,n=n,visible=visibility,archive=archive,eligible=len(a),
                    flips=int(is_flip.sum()),uncertain_rows=int(unknown.sum()),zero=zero,all_percent_sum=100*total/(SEEDS*n),
                    flip_percent_sum=100*positive/(SEEDS*n)))
    prefix="disclosure-skip" if skip_resolved else "disclosure"
    csvout(root/"supplement"/(prefix+"-boards.csv"),records)
    grouped=defaultdict(list)
    for r in records:grouped[r["source"],r["visible"],r["archive"]].append(r)
    out=[]
    for (src,vis,arc),rows in sorted(grouped.items()):
        h=sum(r["eligible"] for r in rows);flips=sum(r["flips"] for r in rows)
        out.append(dict(source=src,visible=vis,archive=arc,eligible=h,flips=flips,zero=sum(r["zero"] for r in rows),
            all_cost=sum(r["all_percent_sum"] for r in rows)/h,flip_cost=sum(r["flip_percent_sum"] for r in rows)/flips))
    csvout(root/"supplement"/(prefix+"-summary.csv"),out)
    with (root/"results/main-summary.csv").open() as f:ref=list(csv.DictReader(f))
    for row in out:
        if row["visible"]=="none":
            for scope,col in (("all","all_cost"),("actual","flip_cost")):
                xx=next(s for s in ref if s["source"]==row["source"] and s["arm"]==row["archive"] and s["scope"]==scope)
                assert abs(float(xx["old_bits"])-row[col])<1e-8
    print(prefix,"verified scalar stops",samples)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("root",type=Path);ap.add_argument("prior",type=Path)
    args=ap.parse_args();(args.root/"supplement").mkdir(exist_ok=True);run(args.root,args.prior);run(args.root,args.prior,skip_resolved=True)

"""Disentangle changing the MMLU model roster from requiring all models to have valid answers."""
import argparse
import ast
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
from audit_new import MARGIN, SCALE, SEEDS, Writer, bounds, first_decision, pairs, priority
from panels import csvout


def endpoint(oldkey, newkey, labels, f, r, ai, bi, mask):
    p,q=labels[mask,ai],labels[mask,bi]
    left,right=oldkey[mask],newkey[mask]
    fo,ro=f[mask],r[mask]
    d=(p==left).astype(int)-(q==left)
    z=(p==right).astype(int)-(q==right)
    return int(mask.sum()),int(fo.sum()),int(ro.sum()),int(d.sum()),int(d[fo].sum()),int(z[ro].sum())


def matched(tag,names,oldkey,newkey,labels,f,r):
    old=(labels==oldkey[:,None]).astype("i4");new=(labels==newkey[:,None]).astype("i4")
    a,b=pairs(old);diff=old[:,a]-old[:,b];newdiff=new[:,a]-new[:,b]
    shared=(SCALE*diff[f].sum(0)>MARGIN*f.sum())&(SCALE*newdiff[r].sum(0)>MARGIN*r.sum())
    if not shared.any():return []
    scores={"old_bits":(diff!=0).sum(1),"answers":(labels[:,a]!=labels[:,b]).sum(1)}
    out=[]
    for rule,delta,mask,arm in (("filter",diff,f,"filter_exact"),("repair",newdiff,r,"repair_full")):
        lo,hi=bounds(old,labels,4,a,b,arm);real=(SCALE*delta-MARGIN)*mask[:,None]
        subtotal={key:0 for key in scores}
        for seed in range(SEEDS):
            ties=priority(tag,seed,len(f))
            for method,score in scores.items():
                first,_=first_decision(real[:,shared],lo[:,shared],hi[:,shared],np.lexsort((ties,-score)))
                subtotal[method]+=int(first.sum())
        out.append(dict(rule=rule,events=int(shared.sum()),n=len(f),**subtotal))
    return out


def run(root,prior):
    sys.path.insert(0,str(prior.resolve()))
    from prepare import correction,csvrows,readfiles
    pub=readfiles(prior/"sources/redux-release.tar.gz");files=readfiles(prior/"sources/redux.tar.gz")
    names=list(np.load(prior/"robustness/redux-release/prepared/mmlu-filter.npz")["names"])
    other=[i for i,s in enumerate(names) if not s.startswith("google_gemini")]
    assert len(other)==12
    flips=defaultdict(set);by=[];summ=[];costs=[];roster=Writer(root/"results/coverage-endpoints.csv.gz")
    try:
        for fname in sorted(k for k in pub if k.endswith(".arrow")):
            subject=fname.split("/")[0]
            expert=defaultdict(set)
            for x in pa.ipc.open_stream(pa.BufferReader(pub[fname])).read_all().to_pylist():
                cat=str(x["error_type"]).strip().lower();opts=tuple(x["choices"])
                corrected=correction(str(x["correct_answer"]),opts) if cat=="wrong_groundtruth" else None
                expert[x["question"],opts,int(x["answer"])].add((cat,corrected))
            pred=[];f=[];r=[];old=[];key=[]
            rows=csvrows(files["outputs/multi_expert_helm/"+subject+".csv"])
            for row in rows:
                gt=int(row["groundtruth_answer"]);opts=tuple(ast.literal_eval(row["choices"]))
                matched_expert=expert.get((row["question"],opts,gt),set())
                assert len(matched_expert)==1,(subject,"missing or ambiguous original prompt")
                cat,corrected=next(iter(matched_expert))
                labels=[row[n].strip().upper() for n in names]
                pred.append([ord(x)-65 if x in ("A","B","C","D") else -1 for x in labels])
                old.append(gt);key.append(corrected if corrected is not None else gt)
                f.append(cat=="ok");r.append(cat=="ok" or (cat=="wrong_groundtruth" and corrected is not None))
            pred=np.array(pred);old=np.array(old);key=np.array(key);f=np.array(f);r=np.array(r)
            complete=(pred>=0).all(1);twelve=(pred[:,other]>=0).all(1)
            for i,name in enumerate(names):
                by.append(dict(subject=subject,system=name,total=len(old),invalid=int((pred[:,i]<0).sum())))
            for cohort,cols,base in (("14-complete",list(range(14)),complete),("12-same-rows",other,complete),
                                     ("12-expanded",other,twelve),("14-pairwise",list(range(14)),None)):
                nvals=[]
                for ix,ai in enumerate(cols):
                    for bi in cols[ix+1:]:
                        mask=base if base is not None else (pred[:,ai]>=0)&(pred[:,bi]>=0)
                        n,nf,nr,old_d,filter_d,repair_d=endpoint(old,key,pred,f,r,ai,bi,mask)
                        sgn=-np.sign(old_d);eligible=abs(old_d)*SCALE>n*MARGIN
                        for rule,d,kept in (("filter",filter_d,nf),("repair",repair_d,nr)):
                            yes=bool(eligible and sgn*d*SCALE>kept*MARGIN)
                            roster.add(dict(subject=subject,cohort=cohort,rule=rule,a=names[ai],b=names[bi],
                                n=n,retained=kept,old_a_minus_b=old_d,new_a_minus_b=d,eligible=int(eligible),reversal=int(yes)))
                            if yes:flips[cohort,rule].add((subject,names[ai] if sgn==1 else names[bi],names[bi] if sgn==1 else names[ai]))
                        nvals.append(n)
                summ.append(dict(cohort=cohort,subject=subject,old_rows=int(base.sum()) if base is not None else "",
                                 min_pair_rows=min(nvals),max_pair_rows=max(nvals),models=len(cols)))
                if base is not None:
                    for each in matched("mmlu-"+subject,names,old[base],key[base],pred[base][:,cols],f[base],r[base]):
                        costs.append(dict(cohort=cohort,subject=subject,**each))
    finally:roster.close()
    csvout(root/"results/coverage-by-model.csv",by)
    csvout(root/"results/coverage-rosters.csv",summ)
    csvout(root/"results/coverage-matched-cost.csv",costs)
    report={}
    for rule in ("filter","repair"):
        pairs0=flips["14-complete",rule]
        for tag in ("14-complete","12-same-rows","12-expanded","14-pairwise"):
            events=flips[tag,rule]
            ref=flips["12-same-rows",rule] if tag=="12-expanded" else pairs0
            report[tag+"-"+rule]=dict(events=len(events),in_both=len(events&ref),lost=len(ref-events),gained=len(events-ref))
    assert report["14-complete-filter"]["events"]==65 and report["14-complete-repair"]["events"]==94
    (root/"results/coverage-summary.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("prior",type=Path)
    a=p.parse_args();run(a.root,a.prior)

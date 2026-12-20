"""Independently align the versioned MMLU-Redux Arrow release to the fixed HELM outputs."""
import argparse
import ast
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
import pyarrow as pa
from prepare import csvrows,join_key,correction,qhash,readfiles
from audit import board_pairs,write_csv

def run(root):
    p=root/"sources"; official=readfiles(p/"redux-release.tar.gz")
    metadata=json.loads((p/"redux-release-manifest.json").read_text())
    for name,raw in official.items():
        obj=metadata["members"][name]
        assert len(raw)==obj["bytes"] and hashlib.sha256(raw).hexdigest()==obj["sha256"]
        if name.endswith(".arrow"):assert obj["sha256"]==obj["upstream_lfs"]["sha256"]
    files=readfiles(p/"redux.tar.gz")
    reference={k:dict(np.load(root/"prepared"/("mmlu-"+k+".npz"))) for k in ("filter","repair")}
    modes=("filter","repair","retain-unclear","drop-unclear-from-both")
    new={k:[] for k in modes};kept={k:[] for k in modes}
    counts=Counter();changes=Counter();retained=[];expert=[]
    categories=Counter();idpos=0
    for fname in sorted(n for n in files if n.startswith("mmlu_redux/")):
        subject=Path(fname).stem.removeprefix("mmlu_")
        raw=official[subject+"/data-00000-of-00001.arrow"]
        rr=pa.ipc.open_stream(pa.BufferReader(raw)).read_all().to_pylist()
        exact=defaultdict(set);normalized=defaultdict(set)
        for r in rr:
            tag=str(r["error_type"]).strip().lower()
            categories[tag]+=1
            opt=tuple(r["choices"]); gt=int(r["answer"])
            val=correction(str(r["correct_answer"]),opt) if tag=="wrong_groundtruth" else None
            ending=(tag,val)
            exact[(r["question"],opt,gt)].add(ending)
            normalized[join_key(r["question"],repr(list(opt)),gt)].add(ending)
        per=csvrows(files["outputs/multi_expert_helm/"+subject+".csv"])
        for r in per:
            labels=[r[n].strip().upper() for n in reference["filter"]["names"]]
            if not all(len(a)==1 and a in "ABCD" for a in labels):continue
            idx=idpos;idpos+=1
            assert reference["filter"]["ids"][idx]==qhash(r["question"]) and reference["filter"]["subject"][idx]==subject
            gt=int(r["groundtruth_answer"]); opt=tuple(ast.literal_eval(r["choices"]))
            result=exact.get((r["question"],opt,gt),set())
            if len(result)==1: counts["exact_rows"]+=1
            else:
                result=normalized.get(join_key(r["question"],r["choices"],gt),set())
                if len(result)==1:counts["normalized_only"]+=1
                else:
                    counts["ambiguous_or_missing"]+=1
                    continue
            tag,val=next(iter(result));retained.append(idx); expert.append(tag=="expert")
            if r["error_type"]!=tag:changes[r["error_type"]+" -> "+tag]+=1
            for m in modes:
                use=tag=="ok" or (m=="repair" and tag=="wrong_groundtruth" and val is not None) or (m=="retain-unclear" and tag=="expert")
                key=val if m=="repair" and tag=="wrong_groundtruth" and val is not None else gt
                kept[m].append(use); new[m].append([int(use and ord(a)-65==key) for a in labels])
    ind=np.asarray(retained);output=[];summary={}
    for mode in modes:
        oldboard=reference["repair" if mode=="repair" else "filter"]
        valid=np.asarray(kept[mode]); y=np.asarray(new[mode],dtype=np.int16)
        source_idx=ind
        if mode=="drop-unclear-from-both":
            select=~np.array(expert);source_idx=ind[select];valid=valid[select];y=y[select]
        refkeep=oldboard["keep"][source_idx];refnew=oldboard["new"][source_idx]
        summary[mode]=dict(rows=len(y),retained=int(valid.sum()),changed_keep=int((refkeep!=valid).sum()),
                           changed_outcome_bits=int((refnew!=y).sum()))
        for subject in [None,*np.unique(oldboard["subject"][source_idx])]:
            sel=np.ones(len(y),bool) if subject is None else oldboard["subject"][source_idx]==subject
            old=oldboard["old"][source_idx][sel]; revised=y[sel];use=valid[sel]
            for margin in (0,5,10,20):
                a,b=board_pairs(old,margin)
                diff=(revised[:,a]-revised[:,b]).sum(0)
                output.append(dict(version=mode,board=subject or "pooled",margin=margin/10,old_n=len(old),
                    new_n=int(use.sum()),old_pairs=len(a),true_reversals=int((diff*1000>margin*use.sum()).sum())))
        if mode in ("filter","repair") and (len(source_idx)!=len(oldboard["keep"]) or summary[mode]["changed_keep"] or summary[mode]["changed_outcome_bits"]):
            folder=root/"robustness/redux-release";prep=folder/"prepared";prep.mkdir(parents=True,exist_ok=True)
            train=folder/"training";train.mkdir(exist_ok=True)
            name="mmlu-"+mode
            data={k:(v if k=="names" else v[source_idx]) for k,v in oldboard.items()}
            data.update(keep=valid,new=y)
            np.savez_compressed(prep/(name+".npz"),**data)
            original=np.load(root/"training"/(name+"-p.npy"))
            np.save(train/(name+"-p.npy"),original[source_idx])
    write_csv(root/"results/redux-release-endpoints.csv",output)
    report=dict(revision=metadata["revision"],arrow_files=len(official)-1,source_rows=sum(categories.values()),
                categories=dict(categories),matched=dict(counts),changed_categories=dict(changes),comparisons=summary)
    (root/"results/redux-release-check.json").write_text(json.dumps(report,indent=2)+"\n");print(json.dumps(report))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("root",type=Path)
    run(parser.parse_args().root)

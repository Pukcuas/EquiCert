"""Independent source checks, original QA scoring, and exhaustive certificate tests."""
import argparse
import csv
import gzip
import hashlib
import importlib.util
import itertools
import json
import os
import string
import sys
import tempfile
import types
from pathlib import Path
import numpy as np
import regex
from audit import adaptive, bounds, first_cost, old_inputs, seed_id, write_csv
from decision_checks import risk_stops
from prepare import qhash,readfiles

def native_module(name,code):
    m=types.ModuleType(name);sys.modules[name]=m;m.__package__=name.rpartition(".")[0]
    exec(compile(code,"<upstream "+name+">","exec"),m.__dict__)
    return m

def native_nq(root):
    files=readfiles(root/"sources/nq301.tar.gz")
    # Those optional modules serve the unrelated hub/API paths. The local upstream
    # reader, tokenizer, matching functions, scoring loop, and emitted CSV are original.
    sys.modules.setdefault("datasets",types.ModuleType("datasets"))
    if importlib.util.find_spec("tqdm") is None:
        stub=types.ModuleType("tqdm");stub.tqdm=lambda x:x;sys.modules["tqdm"]=stub
    pkg=types.ModuleType("nq_public");pkg.__path__=[];sys.modules["nq_public"]=pkg
    unused=types.ModuleType("nq_public.llm")
    class OfflineOnly:
        def __init__(self,*args,**kwargs): raise RuntimeError("unexpected external evaluator call")
    unused.OpenAIProxy=OfflineOnly;sys.modules["nq_public.llm"]=unused
    for name in ("squad_evaluate","data_utils","eval"):
        mod=native_module("nq_public."+name,files["src/oqaeval/"+name+".py"])
    data=np.load(root/"prepared/nq301.npz")
    indices={k:i for i,k in enumerate(data["ids"])}
    assert len(indices)==len(data["ids"])
    count=0
    with tempfile.TemporaryDirectory() as td:
        temp=Path(td);anno=temp/"human.tsv";anno.write_bytes(files["data/NQ301_human.tsv"])
        for j,name in enumerate(data["names"]):
            p=temp/(name+".jsonl");p.write_bytes(files["data/model_outputs/"+p.name])
            result=temp/(name+".tsv")
            mod.evaluate_file(p,annotation_file=anno,output_file=result,overwrite_cache=True)
            with result.open() as f:
                rows=list(csv.DictReader(f,delimiter="\t"))
            matched=set()
            for r in rows:
                key=qhash(r["Question"])
                if key not in indices: continue
                i=indices[key];matched.add(i)
                assert int(r["EM"])==data["old"][i,j] and int(r["AnnotatedEM"])==data["new"][i,j],(name,i)
                count+=2
            assert len(matched)==len(indices),(name,len(matched))
    return count

def native_evouna(root):
    files=readfiles(root/"sources/evouna.tar.gz");native=native_module("evouna_public_score",files["lexical_match.py"])
    native.regex=regex;native.string=string
    table={"nq":[[59.2,50.7,57.9,61.8,65.4],[68.9,65.5,73.0,78.8,79.9]],
           "tq":[[73.5,71.,76.7,82.1,81.6],[81.5,78.4,84.5,90.2,89.6]]}
    report=[];total=0
    for tag in ("nq","tq"):
        data=np.load(root/("prepared/evouna-"+tag+".npz"));mnames=data["names"]
        raw=json.loads(files["EVOUNA/"+tag.upper()+".json"]);i=0
        base=[];allsubstring=[]
        for row in raw:
            answers=[row["answer_"+m] for m in mnames];gold=row["golden_answer"]
            if not all(isinstance(t,str) for t in [row["question"],gold,*answers]):continue
            gs=[s.strip() for s in gold.split("/") if native.normalize_answer(s)]
            if not gs:continue
            y=[row["judge_"+m] for m in mnames];ok=row["improper"] is False and all(type(k) is bool for k in y)
            primary=[native.ems(answers[0],gs)]+[native.lms(a,gs) for a in answers[1:]]
            substr=[native.lms(a,gs) for a in answers]
            assert qhash(row["question"])==data["ids"][i] and ok==data["keep"][i]
            np.testing.assert_array_equal(primary,data["old"][i])
            if ok:np.testing.assert_array_equal(y,data["new"][i])
            total+=len(mnames)*(1+int(ok));i+=1
            base.append(primary);allsubstring.append(substr)
        assert i==len(data["old"])
        keep=data["keep"];new=data["new"][keep].mean(0)*100
        cleaned=np.asarray(base)[keep].mean(0)*100;alternate=np.asarray(allsubstring)[keep].mean(0)*100
        for j,m in enumerate(mnames):
            report.append(dict(board=tag,system=m,paper_table4_lexical=table[tag][0][j],common_proper_exact_fid=cleaned[j],
                common_proper_substring=alternate[j],primary_old=100*data["old"][:,j].mean(),
                paper_table4_human=table[tag][1][j],common_proper_human=new[j]))
    write_csv(root/"results/published-evouna-check.csv",report)
    return total

def exhaustive():
    rng=np.random.default_rng(81722);states=0
    for kind in ["mmlu-filter","mmlu-repair","nq301","evouna-nq"]:
        for margin in [0,5,10,20]:
            for _ in range(5):
                n=4;choice=rng.integers(4,size=(n,2));gold=rng.integers(4,size=(n,1))
                old=(choice==gold).astype(np.int16)
                _,lo,hi=bounds(kind,old,choice,[0],[1],margin);lo=lo.ravel();hi=hi.ravel()
                allowed=[]
                for i in range(n):
                    if kind=="mmlu-filter":
                        vals={0,1000*(int(old[i,0])-int(old[i,1]))-margin}
                    elif kind=="mmlu-repair":
                        vals={0}|{1000*(int(choice[i,0]==j)-int(choice[i,1]==j))-margin for j in range(4)}
                    elif kind=="nq301" and choice[i,0]==choice[i,1]: vals={-margin}
                    else:
                        vals={1000*(a-b)-margin for a,b in itertools.product([0,1],repeat=2)}
                        if kind.startswith("evouna"): vals.add(0)
                    allowed.append(sorted(vals))
                possibilities=np.array(list(itertools.product(*allowed)))
                actual=possibilities[rng.integers(len(possibilities))]
                best=n+1;optim=n+1
                for mask in itertools.product([False,True],repeat=n):
                    m=np.array(mask);complete=possibilities[(possibilities[:,m]==actual[m]).all(1)].sum(1)
                    lower=int(lo[~m].sum()+actual[m].sum());upper=int(hi[~m].sum()+actual[m].sum())
                    assert lower==complete.min() and upper==complete.max()
                    if lower>0:best=min(best,int(m.sum()))
                    if max(v[m].sum()+lo[~m].sum() for v in possibilities)>0:optim=min(optim,int(m.sum()))
                    states+=1
                assert first_cost(lo.sum(),actual-lo)==(best if best<=n else -1)
                assert first_cost(lo.sum(),hi-lo)==(optim if optim<=n else -1)
    return states

def null_permutations():
    # Exact, small finite-population type-I audit, including all tied nulls.
    max_rate=0;count=0;n=5
    passt=np.zeros((n,1),dtype=np.int32)
    for pos in range(3):
        for neg in range(pos,n-pos+1):
            s=np.array([1000]*pos+[-1000]*neg+[0]*(n-neg-pos),dtype=np.int32)[:,None]
            rejects=0
            for order in itertools.permutations(range(n)):
                hit=risk_stops(passt,np.full_like(passt,-1000),np.full_like(passt,1000),s,np.array(order),.2)
                rejects+=int(hit[0]>=0);count+=1
            max_rate=max(max_rate,rejects/120)
    assert max_rate<=.2
    return dict(permutations=count,alpha=.2,worst_false_rate=max_rate)

def verify(root):
    protocol=hashlib.sha256((root/"refine-logs/EXPERIMENT_PLAN.md").read_bytes()).hexdigest()
    assert protocol=="fb58b688f9ab088f01bdec683d29dc9ec68cc21d407222c1f5a1655eb42d5c3c"
    manifest=json.loads((root/"sources/manifest.json").read_text());source_count=0
    for k,v in manifest.items():
        if k.endswith(".pdf"):
            raw=(root/"sources"/k).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==v["sha256"] and b"%%EOF" in raw[-100:]
            continue
        files=readfiles(root/"sources"/(k+".tar.gz"))
        for rel,m in v["members"].items():
            b=files[rel];assert len(b)==m["bytes"] and hashlib.sha256(b).hexdigest()==m["sha256"]
            assert hashlib.sha1(b"blob "+str(len(b)).encode()+b"\x00"+b).hexdigest()==m["git_blob"];source_count+=1
    results=dict(protocol_sha256=protocol,upstream_git_objects=source_count,papers=3,
                 native_nq301_per_answer_scores=native_nq(root),native_evouna_per_answer_scores=native_evouna(root),
                 exhaustively_checked_partial_panels=exhaustive(),betting_null_check=null_permutations())
    queues=np.load(root/"results/queues.npz");blind=0
    for p in sorted((root/"prepared").glob("*.npz")):
        kind=p.stem;data=dict(np.load(p));pr=np.load(root/"training"/(kind+"-p.npy"))
        a,b,past,lo,hi,moves,weights=old_inputs(kind,data,pr,10)
        s=(1000*(data["new"][:,a]-data["new"][:,b])-10)*data["keep"][:,None]
        for seed in [0,19,31]:
            prior=np.random.default_rng([20261205,seed_id(kind),seed]).permutation(len(s))
            for name in ["width","old_gain","learned_gain"]:
                real=queues[f"{kind}__adaptive_{name}__{seed}"]
                step=int(np.ceil(.05*len(s)))
                altered=hi.copy();altered[real[:2*step]]=s[real[:2*step]]
                test=adaptive(moves[name],lo,hi,lambda ids:altered[ids],prior)
                assert np.array_equal(test[:3*step],real[:3*step]);blind+=1
        source="evouna-tq" if kind=="evouna-nq" else "evouna-nq"
        tr=np.load(root/"training"/(source+"-weights.npz"))["ids"]
        assert not set(tr).intersection(data["ids"])
    results["adaptive_prefixes_unchanged_with_unread_labels_replaced"]=blind
    (root/"results/verification.json").write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(results),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path)
    verify(p.parse_args().root)

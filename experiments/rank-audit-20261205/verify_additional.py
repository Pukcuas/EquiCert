"""Verify the held-out public CLI, cross-check joint/gated decisions and record source coverage."""
import argparse
import ast
import contextlib
import csv
import gzip
import hashlib
import io
import json
import os
import tempfile
import types
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from budget_gate import one_queue
from platinum import FROZEN,PlainCache,native
from prepare import readfiles
from audit import board_pairs,bounds

def native_platinum(root):
    files=readfiles(root/"sources/platinum-source.tar.gz");f,t,models=native(files)
    class Dataset(list):
        def filter(self,fn):return Dataset(x for x in self if fn(x))
    cache={};datasets={}
    for path,data in files.items():
        if path.endswith(".parquet"):
            datasets[path.split("/")[1]]=Dataset(pq.read_table(pa.BufferReader(data)).to_pylist())
        if path.endswith(".pkl"):
            task=Path(path).stem.removeprefix("reliability_benchmark_cache_")
            cache[task]=PlainCache(io.BytesIO(data)).load()
    captured={}
    class Output(dict):
        def mean(self,**kw):return np.mean([v for k,v in self.items() if k!="model"],axis=0)
        def to_csv(self,path,index=False):captured[Path(path).stem]=dict(self)
    def rows(repo,name,split):assert repo=="madrylab/platinum-bench-paper-version" and split=="test";return datasets[name]
    def predictions(data,task,m,load_only=False):
        return [cache[task][(f["get_prompt"](r,m),t.get(m,.5),0,m)] for r in data]
    ns=dict(f,load_dotenv=lambda:None,datasets=types.SimpleNamespace(load_dataset=rows),pd=types.SimpleNamespace(DataFrame=Output),
            os=os,json=json,run_predictions=predictions)
    body=[x for x in ast.parse(files["code/src/run_benchmark.py"]).body if isinstance(x,ast.FunctionDef) and x.name=="run_benchmark"]
    exec(compile(ast.Module(body=body,type_ignores=[]),"<unaltered upstream run_benchmark>","exec"),ns)
    with tempfile.TemporaryDirectory() as td,contextlib.redirect_stdout(io.StringIO()):
        for old in (True,False):
            tag="unfiltered" if old else "filtered"
            ns["run_benchmark"](models,str(Path(td)/(tag+".csv")),use_paper_version=True,use_unfiltered_version=old)
    checked=0
    for task in datasets:
        d=np.load(root/("platinum/prepared/platinum-"+task+".npz"));assert list(d["names"])==models
        n=len(d["old"]);keep=d["keep"]
        np.testing.assert_array_equal(n-d["old"].sum(0),captured["unfiltered"][task])
        np.testing.assert_array_equal(keep.sum()-d["new"].sum(0),captured["filtered"][task])
        checked+=2*len(models)
    return checked

def validate_orders(root,prior):
    import sys
    sys.path.insert(0,str(prior.resolve()))
    from evaluate_panel import NamedPairs,decisions
    samples=json.loads((root/"results/budget-gate-sample-orders.json").read_text())
    samples.update(json.loads((root/"platinum/results/budget-gate-orders.json").read_text()))
    nboards=0;cl=0
    for board,rec in samples.items():
        ix=rec["opened"];assert len(ix)==len(set(ix))
        if board.startswith("previous-"):
            cohort,rule=board.removeprefix("previous-").rsplit("-",1)
            z=np.load(prior/"prepared"/(cohort+".npz"));p=NamedPairs(z);ed=z["edits"].tolist().index(rule)+1
            cost,d,plus,minus,_=p.revision(ed);left=decisions(p.old,p.old,p.n);names=[] 
            for j in np.flatnonzero(left):
                sign=-left[j]
                opp=minus[:,j] if sign==1 else plus[:,j]
                # Directly sum opened changes and let every unopened opponent candidate recover.
                unread=opp.copy();unread[ix]=False
                low=sign*(p.old[j]+d[ix,j].sum())-unread.sum()
                if low*100>p.n[j]: names.append(list(p.names[j]) if sign==1 else list(reversed(p.names[j])))
        else:
            if board.startswith("subject-"):
                tag=board.removeprefix("subject-");kind="mmlu-filter" if tag.startswith("mmlu-filter-") else "mmlu-repair"
                subject=tag.removeprefix(kind+"-");folder=root/"robustness/redux-release/prepared"
            else:
                subject=None;kind=board
                if board.startswith("platinum-"):folder=root/"platinum/prepared"
                elif board.startswith("published-table-"):folder=root/"robustness/substring-known/prepared";kind="evouna-nq"
                elif board.startswith("mmlu-"):folder=root/"robustness/redux-release/prepared"
                else:folder=root/"prepared"
            dd=dict(np.load(folder/(kind+".npz")));mask=dd["subject"]==subject if subject else np.ones(len(dd["old"]),bool)
            old=dd["old"][mask]; a,b=board_pairs(old,10)
            _,lo,_=bounds("mmlu-filter" if board.startswith("platinum") else kind,old,dd["groups"][mask],a,b,10)
            s=(1000*(dd["new"][mask][:,a]-dd["new"][mask][:,b])-10)*dd["keep"][mask,None]
            remain=np.ones(len(old),bool);remain[ix]=False
            confirmed=(s[ix].sum(0)+lo[remain].sum(0))>0
            assert (s.sum(0)[confirmed]>0).all()
            names=[[str(dd["names"][x]),str(dd["names"][y])] for x,y in zip(a[confirmed],b[confirmed])]
        assert sorted(names)==sorted(rec["confirmed"]),board
        nboards+=1;cl+=len(names)
    return nboards,cl

def check(root,prior):
    for path,h in FROZEN.items():assert hashlib.sha256((root/path).read_bytes()).hexdigest()==h
    sol={}
    for path in (root/"results/joint-optima.csv",root/"platinum/results/joint-optima.csv"):
        for r in csv.DictReader(path.open()):
            assert r["status"]=="exact" and int(r["value"])==int(r.get("bound",r.get("integer_bound")))
            sol[r["board"],r["operation"]]=int(r["value"])
    checked=0;positives=0
    for path in (root/"results/budget-gate.csv.gz",root/"platinum/results/budget-gate.csv.gz"):
        with gzip.open(path,"rt") as f:
            for r in csv.DictReader(f):
                if r["budget_pct"]!="10":continue
                key=(r["board"],"max_at_10_fixed_quotas" if r["board"].startswith("previous-") else "max_at_10")
                upper=sol.get(key,0)
                assert 0<=int(r["confirmed"])<=upper<=int(r["actual_reversals"]),(key,r["confirmed"],upper)
                checked+=1;positives+=int(r["confirmed"])
    checked_panels,confirmed=validate_orders(root,prior)
    # Perturb all unread observations on a finite board with three costs and ties.
    rng=np.random.default_rng(197);cap=rng.integers(0,3,size=(150,9));ev=rng.random(cap.shape)*cap
    gain=(rng.random(cap.shape)*cap).round().astype(int);cost=1+np.arange(150)%3
    groups=[np.flatnonzero(cost==c) for c in [1,2,3]];quota=np.array([20,20,20]);need=np.full(9,31);levels=np.array([2,1])
    blind=0
    for s in range(12):
        pr=np.random.default_rng(s).permutation(150)
        for mode in ["gate_width","gate_learned"]:
            *_,order=one_queue(cap,ev,need,cost,groups,quota,levels,pr,mode,lambda ids:gain[ids])
            alt=cap.copy();alt[order[:12]]=gain[order[:12]]
            *_,probe=one_queue(cap,ev,need,cost,groups,quota,levels,pr,mode,lambda ids:alt[ids])
            assert np.array_equal(order[:18],probe[:18]);blind+=1
    endpoints=native_platinum(root)
    r=dict(frozen_digests=FROZEN,platinum_original_driver_verified_system_version_totals=endpoints,
           integer_programs_with_matching_feasible_and_dual_bounds=len(sol),gate_result_rows_checked_against_joint_optimum=checked,
           gate_sample_panels_independently_rescored=checked_panels,gate_sample_true_certificates_rescored=confirmed,
           future_label_permutation_prefix_tests=blind,old_joint_exhaustive_cases=json.loads((root/"results/joint-certificates.json").read_text())["exhaustive_cases"])
    (root/"results/additional-verification.json").write_text(json.dumps(r,indent=2)+"\n");print(json.dumps(r),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("previous_training",type=Path)
    a=p.parse_args();check(a.root,a.previous_training)

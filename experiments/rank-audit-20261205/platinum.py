"""Sealed external replay of the PlatinumBench paper's unfiltered/filtered text entry point."""
import argparse
import ast
from collections import Counter
import csv
import gzip
import hashlib
import io
import json
import math
import pickle
import re
import shlex
import types
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from audit import MARGINS,SEEDS,board_pairs,bounds,old_inputs,rank,run_one,seed_id,write_csv
from budget_gate import evaluate as gate
from joint_budget import solve
from prepare import board_row,readfiles,save,qhash
from train import predict

FROZEN={"refine-logs/封存外部检验.md":"1aee1d8a7eee90973e829112a38311248bbf6edd8c7ed0b1adb8d9a6122ca62a",
        "audit.py":"20a593615ce23c201fb1d99b7fbed3562c3a0303757016acfb616261e6473e81",
        "budget_gate.py":"b1aefd8694e9fbb84735c6ac5a9b032888e2e882724c6c4eef680da4b5be3a82",
        "training/evouna-nq-weights.npz":"c94bb7418f2421492a13580fbdc4ed352090a7f7e1c837f6f8c2d75d433ebfcd"}

class PlainCache(pickle.Unpickler):
    def find_class(self,module,name):
        raise ValueError("expected a dictionary of plain cache keys and responses")

def native(files):
    cls=next(n for n in ast.parse(files["code/src/models.py"]).body if isinstance(n,ast.ClassDef) and n.name=="ModelEngineFactory")
    vals={n.targets[0].id:ast.literal_eval(n.value) for n in cls.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)
          and n.targets[0].id in ("reasoning_models","_temperature_dict")}
    ns={"re":re,"ModelEngineFactory":types.SimpleNamespace(reasoning_models=vals["reasoning_models"])}
    body=[n for n in ast.parse(files["code/src/utils.py"]).body if isinstance(n,ast.FunctionDef) and n.name in ("get_prompt","get_parse_fn","check_prediction")]
    exec(compile(ast.Module(body=body,type_ignores=[]),"<upstream PlatinumBench parser>","exec"),ns)
    command=shlex.split(files["code/scripts/get_paper_results.sh"].decode().replace("\\\n"," "),comments=True)
    models=command[command.index("--model-list")+1:command.index("--output-file")]
    return ns,vals["_temperature_dict"],models

def prepare(root,folder):
    for path,h in FROZEN.items(): assert hashlib.sha256((root/path).read_bytes()).hexdigest()==h
    files=readfiles(root/"sources/platinum-source.tar.gz")
    manifest=json.loads((root/"sources/platinum-manifest.json").read_text())
    assert set(files)==set(manifest["members"])
    for file,raw in files.items():
        assert hashlib.sha256(raw).hexdigest()==manifest["members"][file]["sha256"]
    funcs,temp,models=native(files);tables=[];coverage=[];frozen={}
    old_dir=folder/"prepared";old_dir.mkdir(parents=True,exist_ok=True)
    train=np.load(root/"training/evouna-nq-weights.npz")
    for filename in sorted(k for k in files if k.endswith(".parquet")):
        task=filename.split("/")[1];tag="platinum-"+task
        rows=pq.read_table(pa.BufferReader(files[filename])).to_pylist()
        cache=PlainCache(io.BytesIO(files["cache/reliability_benchmark_cache_"+task+".pkl"])).load()
        keys=[[(funcs["get_prompt"](r,m),temp.get(m,.5),0,m) for m in models] for r in rows]
        hits=np.array([[k in cache for k in row] for row in keys])
        cols=np.flatnonzero(hits.sum(0)*100>=98*len(rows))
        selected=hits[:,cols].all(1) if len(cols)>=2 else np.zeros(len(rows),bool)
        names=[models[j] for j in cols]
        kept=np.array([r["cleaning_status"]!="rejected" for r in rows],bool)
        for j,m in enumerate(models):
            coverage.append(dict(task=task,system=m,original=len(rows),cached=int(hits[:,j].sum()),
                missing_retained=int((~hits[:,j]&kept).sum()),missing_rejected=int((~hits[:,j]&~kept).sum()),
                included=int(j in cols),panel=int(selected.sum())))
        if not selected.any():
            tables.append(dict(task=task,original=len(rows),covered=0,retained=0,rejected=0,models=0,responses=0,
                               parse_exceptions=0,training_prompt_matches=0));continue
        strategies={r["platinum_parsing_strategy"] for r in rows};assert len(strategies)==1
        parse=funcs["get_parse_fn"](next(iter(strategies)));info=[];errors=0
        for i in np.flatnonzero(selected):
            r=rows[i];refs=r["platinum_target"] or [];refs=[str(v) for v in refs]
            answers=[];scores=[]
            for j in cols:
                value=cache[keys[i][j]]
                if value is not None and not isinstance(value,str):raise ValueError((task,models[j],type(value)))
                try:
                    y=parse(value)
                    correct=bool(funcs["check_prediction"](y,r["platinum_target"],keys[i][j][0],task))
                except (TypeError,ValueError,IndexError,AttributeError,KeyError):
                    y="<parse failure>";correct=False;errors+=1
                answers.append(str(y));scores.append(int(correct))
            question=next((r.get(k) for k in ("question","input","statement") if isinstance(r.get(k),str)),r["platinum_prompt"])
            info.append(board_row(question,names,answers,answers,[refs]*len(names),scores,scores if kept[i] else [0]*len(names),kept[i],1,task))
        save(old_dir,tag,names,info)
        d=dict(np.load(old_dir/(tag+".npz")))
        pred=predict(d["X"],train["mu"],train["sd"],train["w"]);np.save(old_dir/(tag+"-p.npy"),pred)
        a,b,past,lo,hi,moves,weight=old_inputs("mmlu-filter",d,pred,10)
        priority=np.random.default_rng([20261205,seed_id(tag),0]).permutation(len(info))
        # Only the original scores and allowed states determine this queue.
        order=rank(moves["width"]@weight,priority)
        frozen[tag]=dict(eligible=len(a),old_queue_sha256=hashlib.sha256(order.astype("<i8").tobytes()).hexdigest())
        tables.append(dict(task=task,original=len(rows),covered=len(info),retained=int(d["keep"].sum()),rejected=int((~d["keep"]).sum()),
                           models=len(names),responses=len(names)*len(info),parse_exceptions=errors,
                           training_prompt_matches=len(set(d["ids"]).intersection(train["ids"]))))
    results=folder/"results";results.mkdir(exist_ok=True)
    write_csv(results/"coverage.csv",coverage);write_csv(results/"tasks.csv",tables)
    (results/"frozen-order-hashes.json").write_text(json.dumps(frozen,indent=2)+"\n")
    return tables

def run(root):
    folder=root/"platinum";tables=prepare(root,folder);out=folder/"results"
    summary=dict(events=[],bounds=[],panels=[],endpoints=[],curves={});queues={};gates=[];gate_order={}
    resol=[];joint=[];witness={}
    for rec in tables:
        if not rec["covered"]:continue
        tag="platinum-"+rec["task"];data=dict(np.load(folder/"prepared"/(tag+".npz")))
        pr=np.load(folder/"prepared"/(tag+"-p.npy"));n=len(pr)
        for margin in MARGINS:
            run_one("mmlu-filter",tag,data,pr,margin,summary,queues)
        a,b,past,lo,hi,moves,_=old_inputs("mmlu-filter",data,pr,10)
        if not len(a):continue
        s=(1000*(data["new"][:,a]-data["new"][:,b])-10)*data["keep"][:,None]
        names=[[str(data["names"][x]),str(data["names"][y])] for x,y in zip(a,b)]
        gate(gates,gate_order,tag,hi-lo,moves["learned_gain"],s-lo,1-lo.sum(0),np.ones(n,int),[np.arange(n)],names)
        true=s.sum(0)>0;low=lo.sum(0);high=hi.sum(0)
        cost=np.ones(n,int);g=(s-lo)[:,true];req=1-low[true];budget=math.ceil(n*.1)
        solutions={"min_all":solve(g,req,cost),"max_at_10":solve(g,req,cost,budget)}
        witness[tag]=dict(targets=[v for v,ok in zip(names,true) if ok],solutions=solutions)
        for k,st in solutions.items():
            joint.append(dict(board=tag,operation=k,true_reversals=int(true.sum()),budget=budget,value=st["value"],bound=st["integer_bound"],status=st["status"]))
        for method in ("uniform","old_disagreement","width","learned_gain","adaptive_width"):
            for seed in range(SEEDS):
                order=queues[f"{tag}__{method}__{seed}"]
                lower=low+np.cumsum((s-lo)[order],axis=0);upper=high+np.cumsum((s-hi)[order],axis=0)
                assert not (lower[:,~true]>0).any() and not (upper[:,true]<=0).any()
                first=np.where((low>0)|(high<=0),0,((lower>0)|(upper<=0)).argmax(0)+1)
                assert ((lower[-1]>0)|(upper[-1]<=0)).all()
                resol.append(dict(board=tag,method=method,seed=seed,pairs=len(a),actual_reversals=int(true.sum()),
                               mean_fraction=first.mean()/n,fully_resolved_by=int(first.max()),
                               decided_at_10=int((first<=budget).sum()),n=n))
        print(tag,rec["models"],n,"complete",flush=True)
    for key in ("bounds","events","panels","endpoints"):
        write_csv(out/(key+".csv.gz"),summary[key])
    curves=[]
    for (board,margin,method,budget),v in summary["curves"].items():
        curves.append(dict(board=board,margin=margin,method=method,budget=budget,mean_certified=v[0]/SEEDS,
                           mean_provisional_true=v[1]/SEEDS,mean_provisional_false=v[2]/SEEDS))
    write_csv(out/"curves.csv.gz",curves);write_csv(out/"both-directions.csv.gz",resol)
    write_csv(out/"budget-gate.csv.gz",gates);write_csv(out/"joint-optima.csv",joint)
    (out/"joint-witnesses.json").write_text(json.dumps(witness,separators=(",",":"))+"\n")
    (out/"budget-gate-orders.json").write_text(json.dumps(gate_order,separators=(",",":"))+"\n")
    np.savez_compressed(out/"queues.npz",**queues)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path)
    run(p.parse_args().root)

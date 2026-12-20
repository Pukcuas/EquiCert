"""Construct aligned boards directly from the three published source packages."""
import argparse
import ast
import csv
import hashlib
import io
import json
import math
import re
import string
import tarfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import regex

FEATURES = ("old_pass","old_pass_rate","same_answer_rate","consensus","log_answer_words",
            "log_question_words","log_reference_count","reference_token_f1","alias_contained")
MODELS = ("fid","gpt35","chatgpt","gpt4","newbing")

def normalize(text):
    return " ".join(re.sub(r"\b(a|an|the)\b"," ",text.lower().translate(str.maketrans("","",string.punctuation))).split())

def qhash(text):
    words = re.findall(r"\w+",unicodedata.normalize("NFKC",text).casefold())
    return hashlib.sha256(" ".join(words).encode()).hexdigest()

def author_question(text):
    text = text.replace("’","'").replace("--","_")
    for word in ("don't","ain't","won't","didn't","gonna","gimme"):
        if word in text:
            fixed = word[:-2]+" na" if word.endswith("nna") else (word[:-2]+" me" if word.endswith("mme") else word[:-3]+" n't")
            text = text.replace(word,fixed)
    return " ".join(regex.findall(r"[\p{L}\p{N}\p{M}]+|[^\p{Z}\p{C}]",text)).lower()

def board_row(q,names,texts,groups,refs,old,new,keep,cost,subject=""):
    g = [list(dict.fromkeys(groups)).index(x) for x in groups]
    counts = Counter(g)
    features = []
    for idx,ans in enumerate(texts):
        aliases = [normalize(x) for x in refs[idx]]
        value = normalize(ans)
        words = value.split()
        bag = Counter(words)
        f1 = max((2*sum((bag & Counter(a.split())).values())/max(1,len(words)+len(a.split())) for a in aliases),default=0)
        features.append([int(old[idx]),sum(old)/len(old),counts[g[idx]]/len(g),max(counts.values())/len(g),
                         math.log1p(len(words)),math.log1p(len(q.split())),math.log1p(len(aliases)),f1,
                         int(any(a and a in value for a in aliases))])
    return dict(ids=qhash(q),groups=g,old=old,new=new,keep=keep,cost=cost,subject=subject,X=features)

def save(out,name,names,rows):
    data = {k:np.asarray([r[k] for r in rows]) for k in rows[0]}
    for k in ["old","new","groups"]:
        data[k]=data[k].astype(np.int16)
    data["keep"]=data["keep"].astype(bool)
    data["X"]=data["X"].astype(np.float64)
    assert data["old"].shape==data["new"].shape==(len(rows),len(names))
    assert np.isfinite(data["X"]).all()
    np.savez_compressed(out/(name+".npz"),names=np.asarray(names),**data)

def readfiles(path):
    with tarfile.open(path) as tar:
        return {name:tar.extractfile(name).read() for name in tar.getnames()}

def csvrows(raw,encoding="utf-8-sig",delimiter=","):
    return list(csv.DictReader(io.StringIO(raw.decode(encoding),newline=""),delimiter=delimiter))

def evouna(src,out,coverage):
    files=readfiles(src/"evouna.tar.gz")
    for tag in ("NQ","TQ"):
        rows=[]
        reasons=Counter()
        raw=json.loads(files["EVOUNA/"+tag+".json"])
        for row in raw:
            answers=[row.get("answer_"+m) for m in MODELS]
            gold=row.get("golden_answer")
            if not all(isinstance(x,str) for x in [row["question"],gold,*answers]):
                reasons["missing_original_text"]+=1
                continue
            refs=[s.strip() for s in gold.split("/") if normalize(s)]
            if not refs:
                reasons["no_nonempty_normalized_alias"]+=1
                continue
            gs=[normalize(r) for r in refs]
            canon=[normalize(t) for t in answers]
            old=[int(canon[0] in gs)]+[int(any(g in s for g in gs)) for s in canon[1:]]
            labels=[row["judge_"+m] for m in MODELS]
            proper=row["improper"] is False
            complete=all(isinstance(x,bool) for x in labels)
            keep=proper and complete
            reasons["complete_proper" if keep else ("marked_improper" if not proper else "incomplete_human_panel")]+=1
            new=[int(x) for x in labels] if keep else [0]*len(MODELS)
            rows.append(board_row(row["question"],MODELS,answers,canon,[refs]*len(answers),old,new,keep,len(answers)))
        name="evouna-"+tag.lower()
        save(out,name,MODELS,rows)
        coverage[name]=dict(source_rows=len(raw),old_rows=len(rows),new_rows=sum(r["keep"] for r in rows),
                            models=list(MODELS),reasons=dict(reasons))

def parse_refs(raw):
    vals=ast.literal_eval(raw)
    if not isinstance(vals,(list,tuple)) or len(vals)!=4:
        raise ValueError("four choices required")
    return tuple(" ".join(unicodedata.normalize("NFKC",v).split()) for v in vals)

def join_key(q,choices,answer):
    return (" ".join(unicodedata.normalize("NFKC",q).split()),parse_refs(choices),int(answer))

def correction(value,options):
    val=(value or "").strip()
    if re.fullmatch(r"[0-3](?:\.0)?",val):
        return int(float(val))
    if re.fullmatch(r"[A-Da-d]",val):
        return ord(val.upper())-65
    same=[i for i,text in enumerate(options) if text.casefold()==val.casefold()]
    return same[0] if len(same)==1 else None

def expert_lookup(raw):
    try:
        text=raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text=raw.decode("cp1252",errors="replace")
    head=text.splitlines()[0]
    sep=";" if head.count(";")>head.count(",") else ","
    table=defaultdict(set)
    for r in csv.DictReader(io.StringIO(text,newline=""),delimiter=sep):
        category=re.sub(r"[\s_]+"," ",(r.get("error_type") or "").strip().lower())
        if category!="wrong groundtruth":
            continue
        try:
            k=join_key(r["question"],r["choices"],r["answer"])
        except (ValueError,TypeError,SyntaxError): continue
        c=correction(r.get("correct_answer"),k[1])
        if c is not None: table[k].add(c)
    return table

def redux(src,out,coverage):
    files=readfiles(src/"redux.tar.gz")
    all_rows=csvrows(files["outputs/multi_expert_helm/all.csv"])
    names=list(all_rows[0].keys())[4:18]
    assert len(names)==14 and all(n.split("_")[0] in {"anthropic","openai","meta","qwen","google","writer","mistralai"} for n in names)
    oldkeys=("question","choices","groundtruth_answer",*names)
    pooled=Counter(tuple(r[k] for k in oldkeys) for r in all_rows)
    tally=Counter()
    subjects=Counter()
    counts=Counter()
    filtered, repaired=[],[]
    for file in sorted(n for n in files if n.startswith("mmlu_redux/")):
        subject=Path(file).stem.removeprefix("mmlu_")
        annotations=expert_lookup(files[file])
        for r in csvrows(files["outputs/multi_expert_helm/"+subject+".csv"]):
            tally[tuple(r[k] for k in oldkeys)]+=1
            counts["source_rows"]+=1
            labels=[r[k].strip().upper() for k in names]
            if not all(len(a)==1 and a in "ABCD" for a in labels):
                counts["invalid_or_missing_model_choice"]+=1
                continue
            key=join_key(r["question"],r["choices"],r["groundtruth_answer"])
            choices=list(key[1])
            gt=key[2]
            positions=[ord(a)-65 for a in labels]
            old=[int(v==gt) for v in positions]
            kind=r["error_type"].strip().lower()
            kept=kind=="ok"
            counts["retained_clean"]+=kept
            corr=annotations.get(key,set())
            canrepair=kind=="wrong_groundtruth" and len(corr)==1
            if kind=="wrong_groundtruth":
                counts["wrong_groundtruth"]+=1
                counts["uniquely_joined_repair"]+=canrepair
            repaired_key=next(iter(corr)) if canrepair else gt
            original=board_row(r["question"],names,[choices[i] for i in positions],positions,
                               [[choices[gt]]]*len(names),old,old if kept else [0]*len(names),kept,1,subject)
            filtered.append(original)
            repaired.append(dict(original,keep=bool(kept or canrepair),
                                 new=[int(i==repaired_key) for i in positions] if kept or canrepair else [0]*len(names)))
            subjects[subject]+=1
    assert tally==pooled,"per-subject original predictions disagree with published pooled file"
    for tag,rows in (("mmlu-filter",filtered),("mmlu-repair",repaired)):
        save(out,tag,names,rows)
        coverage[tag]=dict(counts,old_rows=len(rows),new_rows=sum(r["keep"] for r in rows),
                           models=names,by_subject=dict(subjects))

def nq301(src,out,coverage):
    files=readfiles(src/"nq301.tar.gz")
    annotation=defaultdict(lambda: {"yes":set(),"no":set()})
    for r in csvrows(files["data/NQ301_human.tsv"],delimiter="\t"):
        key=author_question(r["Question"]); value=r["Acceptable?"].strip().lower()
        if not value: continue
        assert value in ("yes","no")
        for k in {key,key.removesuffix("?").strip()}:
            annotation[k][value].add(r["Model answer"])
    outputs={}
    counts=Counter()
    for file in sorted(n for n in files if n.endswith("jsonl")):
        table={}
        for line in files[file].decode().splitlines():
            if not line.strip(): continue
            r=json.loads(line)
            key=author_question(r["question"])
            if key not in annotation: continue
            prediction=r["prediction"]
            ans=(prediction[0] if isinstance(prediction,list) else prediction).strip()
            table[key]=(r["question"],ans,r["answer"])
        outputs[Path(file).stem]=table
    names=list(outputs)
    shared=sorted(set.intersection(*(set(r) for r in outputs.values())))
    rows=[]
    for question in shared:
        labels=annotation[question]
        old,new,answers,groups,references=[],[],[],[],[]
        for name in names:
            q,ans,refs=outputs[name][question]
            original=set(refs)
            adjusted=original.union(labels["yes"])
            for a in labels["no"]:
                if a in adjusted: adjusted.remove(a)
                elif a.lower() in adjusted: adjusted.remove(a.lower())
            if not original or (not adjusted and ans.lower() not in {a.lower() for a in labels["no"]}):
                break
            pred=normalize(ans)
            old.append(int(any(pred==normalize(x) for x in original)))
            new.append(int(any(pred==normalize(x) for x in adjusted)))
            answers.append(ans); references.append(refs)
            groups.append((pred,tuple(sorted(original))))
        if len(old)!=len(names):
            counts["not_jointly_scorable"]+=1
            continue
        counts["different_original_reference_banks"]+=len({tuple(sorted(x)) for x in references})>1
        rows.append(board_row(q,names,answers,groups,references,old,new,True,
                              len(labels["yes"].union(labels["no"]))))
    save(out,"nq301",names,rows)
    coverage["nq301"]=dict(counts,predictions_with_annotation={m:len(v) for m,v in outputs.items()},
                           shared_keys=len(shared),old_rows=len(rows),new_rows=len(rows),models=names)

def main(src,out):
    out.mkdir(parents=True,exist_ok=True)
    coverage={}
    evouna(src,out,coverage)
    redux(src,out,coverage)
    nq301(src,out,coverage)
    (out/"coverage.json").write_text(json.dumps(coverage,indent=2)+"\n")
    print({k:(r["old_rows"],r["new_rows"],len(r["models"])) for k,r in coverage.items()})

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources",type=Path); p.add_argument("out",type=Path)
    args=p.parse_args();main(args.sources,args.out)

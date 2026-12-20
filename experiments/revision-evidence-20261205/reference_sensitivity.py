"""Rescore both reference lists after identical text normalization and classify the reference edits."""
import argparse
from collections import Counter
import io
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from panels import csvout

NUMERIC={"multiarith","singleop","singleq","gsm8k","svamp","bbh_object_counting"}


def canonical(x, numeric):
    if x is None:
        return None
    if numeric:
        try: return ("num",float(x))
        except (ValueError,TypeError):return None
    s=unicodedata.normalize("NFKC",str(x)).casefold()
    s="".join(" " if unicodedata.category(c).startswith("P") else c for c in s)
    s=" ".join(s.split())
    return ("txt",s) if s else None


def refset(ref, numeric):
    # The upstream mathematical scorer uses only its first numeric target.
    items=ref[:1] if numeric else ref
    return {v for x in items if (v:=canonical(x,numeric)) is not None}


def run(root, prior):
    sys.path.insert(0,str(prior.resolve()))
    from platinum import PlainCache,native
    from prepare import readfiles
    archive=readfiles(prior/"sources/platinum-source.tar.gz")
    funcs,temperatures,models=native(archive)
    out=root/"harmonized";out.mkdir(exist_ok=True)
    stats=[]
    for path in sorted(p for p in archive if p.endswith(".parquet")):
        task=path.split("/")[1];tag="platinum-"+task
        base=dict(np.load(root/"prepared"/(tag+".npz")))
        raw=pq.read_table(pa.BufferReader(archive[path])).to_pylist()
        cache=PlainCache(io.BytesIO(archive["cache/reliability_benchmark_cache_"+task+".pkl"])).load()
        tally=Counter();oo=[];rr=[];choices=[];singleton=[]
        for row in raw:
            first=row["original_target"];second=row["platinum_target"];keep=row["cleaning_status"]!="rejected"
            a=refset(first,task in NUMERIC);b=refset(second,task in NUMERIC)
            singleton.append(len(a)==1)
            if keep:
                if first==second:kind="raw_unchanged"
                elif a==b:kind="same_after_normalization"
                elif a<b:kind="expansion"
                elif b<a:kind="contraction"
                elif a&b:kind="partial_replacement"
                else:kind="disjoint_replacement"
                tally[kind]+=1
            parser=funcs["get_parse_fn"](row["platinum_parsing_strategy"])
            keys=[]
            for mod in models:
                prompt=funcs["get_prompt"](row,mod);answer=cache[prompt,temperatures.get(mod,.5),0,mod]
                try:parsed=parser(answer)
                except (TypeError,KeyError,ValueError,IndexError,AttributeError):parsed=None
                keys.append(canonical(parsed,task in NUMERIC))
            index={v:i for i,v in enumerate(dict.fromkeys(keys))}
            choices.append([index[x] for x in keys])
            oo.append([x in a for x in keys]);rr.append([x in b for x in keys])
        new=dict(base,choices=np.array(choices,dtype="i2"),old=np.array(oo,dtype="i1"),
                 revised=np.array(rr,dtype="i1"),single_old=np.array(singleton,bool))
        np.savez_compressed(out/(tag+".npz"),**new)
        stats.append(dict(task=task,kept=int(base["repair_keep"].sum()),**{v:tally[v] for v in (
            "raw_unchanged","same_after_normalization","expansion","contraction","partial_replacement","disjoint_replacement")}))
    csvout(root/"results/reference-edits.csv",stats)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("prior",type=Path)
    a=p.parse_args();run(a.root,a.prior)

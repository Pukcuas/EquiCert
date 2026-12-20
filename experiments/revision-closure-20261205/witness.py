"""Construct full-roster alternative response histories for a real, illustrative MMLU pair."""
import argparse
import csv
import itertools
import json
from pathlib import Path
import numpy as np
from published_keys import mmlu_boards, write_csv


def run(evidence, prior, out):
    board, panel, old, new, observed = next(row for row in mmlu_boards(evidence, prior) if row[0]=="mmlu-abstract_algebra")
    a,b = (list(panel["names"]).index(m) for m in ("qwen_qwen2-72b-instruct","meta_llama-3.1-405b-instruct-turbo"))
    kept=panel["repair_keep"];changed=np.flatnonzero(kept & (old!=new))
    def difference(response, key, mask):
        scores = response[mask] == key[mask,None]
        return int(scores[:,a].sum()-scores[:,b].sum())
    def full_permutations(i):
        wrong=[x for x in range(4) if x!=old[i]]
        for perm in itertools.permutations(wrong):
            mapping=np.arange(4);mapping[wrong]=perm
            yield mapping, mapping[observed[i]]
    records=[];extrema={}
    for name,select in (("minimum",min),("maximum",max)):
        alternative=observed.copy()
        for i in changed:
            def delta(pair):
                row=pair[1]
                return int(row[a]==new[i])-int(row[b]==new[i])
            mapping,response=select(full_permutations(i),key=delta)
            alternative[i]=response
            records.append(dict(extreme=name,id=panel["ids"][i],old_key="ABCD"[old[i]],new_key="ABCD"[new[i]],
                option_permutation="".join("ABCD"[int(x)] for x in mapping),
                actual_challenger="ABCD"[observed[i,a]],actual_old_leader="ABCD"[observed[i,b]],
                alternative_challenger="ABCD"[response[a]],alternative_old_leader="ABCD"[response[b]]))
        assert np.array_equal(alternative==old[:,None],observed==old[:,None])
        assert np.array_equal(alternative[:,:,None]==alternative[:,None,:],observed[:,:,None]==observed[:,None,:])
        extrema[name]=difference(alternative,new,kept)
    with (out/"published-keys-pairs.csv").open() as f:
        row=next(r for r in csv.DictReader(f) if r["board"]==board and r["policy"]=="repair"
            and r["archive"]=="partition" and r["challenger"]==panel["names"][a] and r["old_leader"]==panel["names"][b])
    assert (int(row["min_new_gap"]),int(row["max_new_gap"]))==(extrema["minimum"],extrema["maximum"])
    report=dict(board=board, challenger=str(panel["names"][a]),old_leader=str(panel["names"][b]),
        original_items=len(old),retained_items=int(kept.sum()),key_changes=len(changed),
        old_gap=difference(observed,old,np.ones(len(old),bool)),actual_new_gap=difference(observed,new,kept),
        **extrema)
    write_csv(out/"algebra-witness.csv",records)
    (out/"algebra-witness.json").write_text(json.dumps(report,indent=2)+"\n")
    with (out/"published-keys-pairs.csv").open() as f:
        all_rows=list(csv.DictReader(f))
    both=[]
    for archive in ("bits","partition","named"):
        group=[x for x in all_rows if x["board"].startswith("mmlu-") and x["policy"]=="repair" and x["archive"]==archive]
        either=[x for x in group if 100*int(x["min_new_gap"])< -int(x["kept"]) and 100*int(x["max_new_gap"])>int(x["kept"])]
        both.append(dict(source="mmlu",archive=archive,eligible=len(group),either_lead_over_one_point=len(either),
                         actual_reversals_among_either=sum(int(x["actual_reversal"]) for x in either)))
    write_csv(out/"strict-opposite-leads.csv",both)
    print(json.dumps(report))


if __name__=="__main__":
    local=Path(__file__).resolve().parent
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--evidence",type=Path,default=local.parent/"revision-evidence-20261205")
    ap.add_argument("--prior",type=Path,default=local.parent/"rank-audit-20261205")
    ap.add_argument("--out",type=Path,default=local/"results")
    args=ap.parse_args();run(args.evidence,args.prior,args.out)

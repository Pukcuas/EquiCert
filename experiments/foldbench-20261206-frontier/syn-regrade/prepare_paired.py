"""Pair actual human/automatic judgments via the challenge's verified ID mapping."""
from collections import Counter
from decimal import Decimal,InvalidOperation
import csv,gzip,hashlib,json,tarfile
import sys
from pathlib import Path
import numpy as np
from replay import BASE,group_ids,tops
sys.path.insert(0,str(BASE.parent/'finite-grade'))
from prepare_judge import save
def main(challenge,retrieval):
    spec=json.loads((BASE/'paired-judge-freeze.json').read_text())
    for r in spec['files']+spec['mapping']:
        d=(challenge/r['path']).read_bytes();assert hashlib.sha1(b'blob '+str(len(d)).encode()+b'\0'+d).hexdigest()==r['sha'],r['path']
    def translate(name):
        rows=[line.split() for line in (challenge/'data/ids-mapping-files'/name).read_text().splitlines() if line.strip()]
        mp={index:native for native,index in rows};assert len(mp)==len(rows)
        return mp
    qmap=translate('qid_to_qidx.txt');dmap=translate('docid_to_docidx.txt')
    def read(path,reindex):
        table={};bad=set()
        for line in path.read_text().splitlines():
            if not line.strip():continue
            q,_,d,raw=line.split()
            if reindex:q,d=qmap[q],dmap[d]
            try:
                v=Decimal(raw)
                v=int(v) if v.is_finite() and v in (0,1,2,3) else 4
            except InvalidOperation:v=4
            if (q,d) in table and table[q,d]!=v:bad.add((q,d))
            table[q,d]=v
        return table,bad
    primary,goldbad=read(challenge/'llmjudge/qrels/llmjudge_test_qrel_ids.txt',False)
    translated,conf=read(challenge/'llmjudge/qrels/llmjudge_test_qrel_idx.txt',True)
    assert primary==translated and conf==goldbad
    files=sorted([r['path'] for r in spec['files'] if r['path'].startswith('submissions/scores/') and r['path'].endswith('.txt')]);names=[Path(p).stem for p in files]
    tables=[read(challenge/path,True) for path in files]
    common={k for k,v in primary.items() if v<4}-goldbad
    for tab,b in tables:common&=tab.keys()-b
    keys=sorted(common);assert keys
    pred=np.array([[t[0][k] for t in tables] for k in keys],'i1')
    fam=[s.split('-')[0].lower() for s in names]
    record={'names':names,'release_team_prefixes':sorted(set(fam)),'human_keys':len(primary),'num_queries':len({q for q,d in keys}),'conflicts_per_submission':[len(b) for _,b in tables],'abstentions_per_submission':(pred==4).sum(0).tolist(),'original_assets':'../syn-regrade/sources/llmjudge-originals.tar.gz'}
    save('judgebench23',[q+'|'+d for q,d in keys],names,fam,[primary[k] for k in keys],pred,[0,1,2,3],[0,0,1,1],record)
    # Assessors drawn from the same release are combined without test-set fitting.
    med={}
    for k in primary:
        vs=[tab[k] for tab,bad in tables if k in tab and k not in bad and tab[k]<4]
        if vs:med[k]=float(np.median(vs))
    original=json.loads((BASE/'source-freeze.json').read_text())
    ranking={Path(r['path']).name:tops(retrieval/r['path'])[0] for r in original['systems_and_topics']['23'] if 'passages-runs/' in r['path']}
    qids=sorted({q for q,d in primary if (q,d) not in goldbad},key=int)
    kept=[q for q in qids if all(q in v for v in ranking.values())];assert kept
    runs=sorted(ranking);docs=[[ranking[s][q] for s in runs] for q in kept]
    def human(q,d):
        v=primary.get((q,d));return int(v) if v is not None and 0<=v<=3 and (q,d) not in goldbad else None
    x=np.array([[(human(q,d) or 0)>=2 for d in row] for q,row in zip(kept,docs)],'i1')
    y=np.array([[med.get((q,d),human(q,d) or 0)>=2 for d in row] for q,row in zip(kept,docs)],'i1')
    groups=np.array([group_ids(row) for row in docs],'i2')
    np.savez_compressed(BASE/'data/challenge23.npz',old=x,new=y,groups=groups,names=runs,ids=kept)
    pairs={(q,d) for q,row in zip(kept,docs) for d in row}
    rec={'query_ids':kept,'original_test_queries':len(qids),'queries_excluded_by_old_run_coverage':sorted(set(qids)-set(kept)),'names':runs,'judging_configurations':len(fam),'unique_returned':len(pairs),'with_human_and_replacement':sum(human(q,d) is not None and (q,d) in med for q,d in pairs),'changed_top1_scores':int((x!=y).sum())}
    (BASE/'sources/challenge23-receipt.json').write_text(json.dumps(rec,indent=2))
    with gzip.open(BASE/'sources/challenge23-used.jsonl.gz','wt') as f:
        for q,row in zip(kept,docs):f.write(json.dumps([q,row,{d:[human(q,d),med.get((q,d))] for d in set(row)}])+'\n')
    with tarfile.open(BASE/'sources/llmjudge-originals.tar.gz','w:gz') as z:
        for r in spec['files']+spec['mapping']:z.add(challenge/r['path'],r['path'],recursive=False)
    print(len(keys),len(names),len(kept),len(runs),rec['with_human_and_replacement'],flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))

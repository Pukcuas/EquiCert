import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile
import numpy as np
from finite import BASE

spec=json.loads((BASE/'freeze.json').read_text())

def read_qrels(path):
    table={};bad=set();invalid=0
    for line in path.read_text().splitlines():
        if not line.strip():continue
        q,unused,doc,raw=line.split();k=q+'|'+doc
        try:
            v=int(raw);val=v if v in range(4) else 4
        except ValueError:val=4
        invalid+=val==4
        if k in table and val!=table[k]:bad.add(k)
        table[k]=val
    return table,bad,invalid

def save(task,keys,names,families,gold,pred,labels,coarse,extra):
    where=BASE/'data'/(task+'.npz')
    np.savez_compressed(where,ids=keys,names=names,families=families,truth=np.asarray(gold,'i1'),pred=np.asarray(pred,'i1'),labels=labels,classes=coarse)
    extra['rows']=len(keys);extra['systems']=len(names);extra['unique_prediction_columns']=len(np.unique(np.array(pred).T,axis=0))
    (BASE/'sources'/(task+'-roster.json')).write_text(json.dumps(extra,indent=2))

def main(raw):
    runs={};aux=BASE/'sources/judge-originals.tar.gz'
    with tarfile.open(aux,'w:gz',compresslevel=2) as z:
        for r in spec['files']:
            f=raw/r['path'];d=f.read_bytes()
            assert hashlib.sha1(b'blob '+str(len(d)).encode()+b'\0'+d).hexdigest()==r['sha'],f
            z.add(f,r['path'],recursive=False)
            if '/graded/' in r['path']:
                family,year,prompt=re.fullmatch(r'(.+)_graded_dl(20|21)_(\d+)\.txt',f.name).groups()
                runs[year,family,int(prompt)]=f
    variants=sorted({(f,p) for yy,f,p in runs if all((y,f,p) in runs for y in ('20','21'))})
    by_year=[]
    for y in ('20','21'):
        gold,bad_gold,_=read_qrels(raw/('data/qrels/qrels.dl'+y+'-passage.txt'))
        available={k for k,v in gold.items() if v<4}-bad_gold
        methods=[];bad={};abstained={};coverage={}
        for f,prompt in variants:
            k=f+'-prompt-'+str(prompt);a,conflict,invalid=read_qrels(runs[y,f,prompt])
            available&=a.keys()-conflict;methods.append(a)
            bad[k]=len(conflict);abstained[k]=invalid;coverage[k]=len(a)
        ids=sorted(available)
        assert ids
        names=[f+'-prompt-'+str(p) for f,p in variants]
        save('dl'+y,ids,names,[f for f,p in variants],[gold[key] for key in ids],[[v[key] for v in methods] for key in ids],[0,1,2,3],[0,0,1,1],{'conflicts':bad,'abstention_records':abstained,'available_by_system':coverage,'names':names,'unique_queries':len({k.split('|')[0] for k in ids})})
        by_year.append(set(ids))
    (BASE/'sources/judge-year-overlap.json').write_text(json.dumps({'query_passage_intersection':len(set.intersection(*by_year)),'query_intersection':len(set.intersection(*[{k.split('|')[0] for k in row} for row in by_year]))}))
if __name__=='__main__':main(Path(sys.argv[1]))

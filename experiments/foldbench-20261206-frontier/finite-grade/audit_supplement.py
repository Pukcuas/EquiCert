"""Direct source/column alignment and independent replay of extra controls, trained queues and oracle panels."""
import argparse,csv,gzip,hashlib,io,json,tarfile,zipfile
from decimal import Decimal
from pathlib import Path
import numpy as np
from verify import prepare

BASE=Path(__file__).resolve().parent

def registered_matrix(task):
    with np.load(BASE/'data'/(task+'.npz')) as f:return {k:f[k] for k in f.files}

def raw_compare(task,data):
    ids=data['ids'].tolist();names=data['names'].tolist();pred=data['pred'];gold=data['truth']
    pos={key:i for i,key in enumerate(ids)}
    cells=0;checked_gold=0
    def qfile(contents,remap=None):
        table={};clash=set()
        for line in contents.decode('utf-8-sig').splitlines():
            if not line.strip():continue
            q,_,d,v=line.split()
            if remap:q,d=remap[0][q],remap[1][d]
            key=q+'|'+d
            try:
                val=Decimal(v);score=int(val) if val in (0,1,2,3) else 4
            except ArithmeticError:score=4
            if key in table and table[key]!=score:clash.add(key)
            table[key]=score
        return {k:v for k,v in table.items() if k not in clash}
    def check_col(table,which):
        assert set(ids)<=table.keys()
        vv=np.array([table[k] for k in ids])
        assert np.array_equal(vv,which)
        return len(vv)
    if task.startswith('dl'):
        with tarfile.open(BASE/'sources/judge-originals.tar.gz') as z:
            spec=json.loads((BASE/'freeze.json').read_text())
            for ver in spec['files']:
                value=z.extractfile(ver['path']).read();assert hashlib.sha1(b'blob '+str(len(value)).encode()+b'\0'+value).hexdigest()==ver['sha']
            y=task[-2:]
            checked_gold=check_col(qfile(z.extractfile('data/qrels/qrels.dl'+y+'-passage.txt').read()),gold)
            for j,name in enumerate(names):
                family,prompt=name.rsplit('-prompt-',1);path=f'Judgements/{family}/graded/{family}_graded_dl{y}_{prompt}.txt'
                cells+=check_col(qfile(z.extractfile(path).read()),pred[:,j])
    elif task=='judgebench23':
        with tarfile.open(BASE.parent/'syn-regrade/sources/llmjudge-originals.tar.gz') as z:
            def mapping(path):
                return {b:a for a,b in (l.split() for l in z.extractfile(path).read().decode().splitlines() if l.strip())}
            mp=(mapping('data/ids-mapping-files/qid_to_qidx.txt'),mapping('data/ids-mapping-files/docid_to_docidx.txt'))
            checked_gold=check_col(qfile(z.extractfile('llmjudge/qrels/llmjudge_test_qrel_ids.txt').read()),gold)
            assert checked_gold==check_col(qfile(z.extractfile('llmjudge/qrels/llmjudge_test_qrel_idx.txt').read(),mp),gold)
            for j,name in enumerate(names):cells+=check_col(qfile(z.extractfile('submissions/scores/'+name+'.txt').read(),mp),pred[:,j])
    else:
        rec=json.loads((BASE/'sources'/(task+'-roster.json')).read_text())
        def sentiment(lines):
            out={};bad=set()
            for record in lines.decode('utf-8-sig',errors='replace').splitlines():
                parts=record.rstrip().split('\t')
                if len(parts)<3:continue
                key=parts[0].strip()+'|'+parts[1].strip()
                try:
                    val=int(parts[2]);s=val+2 if -2<=val<=2 else 5
                except ValueError:s=5
                if key in out and out[key]!=s:bad.add(key)
                out[key]=s
            return {k:v for k,v in out.items() if k not in bad}
        source=BASE/'sources'/rec['source_zip'];assert hashlib.sha256(source.read_bytes()).hexdigest()==rec['source_sha256']
        with zipfile.ZipFile(source) as z:
            assert z.testzip() is None
            checked_gold=check_col(sentiment(z.read(rec['gold_file'])),gold)
            registered=sorted(rec['submitted_teams'])
            assert len(registered)==len(names)
            full_alignment=rec.get('join_normalization')=='same-tweet-casefold-topic'
            if full_alignment:
                gold_lines=[r.split('\t') for r in z.read(rec['gold_file']).decode('utf-8-sig').splitlines() if r.strip()]
                assert len(gold_lines)==len(ids)
            for j,k in enumerate(registered):
                raw=z.read(k);assert hashlib.sha256(raw).hexdigest()==rec['submitted_teams'][k]['sha256']
                if full_alignment:
                    submitted=[r.split('\t') for r in raw.decode('utf-8-sig').splitlines() if r.strip()]
                    assert len(submitted)==len(gold_lines)
                    by_gold_key={}
                    for gold_row, team_row in zip(gold_lines,submitted):
                        assert gold_row[0].strip()==team_row[0].strip()
                        assert gold_row[1].strip().casefold()==team_row[1].strip().casefold()
                        try: value=int(team_row[2].strip())
                        except ValueError: value=99
                        key=gold_row[0].strip()+'|'+gold_row[1].strip()
                        assert key not in by_gold_key
                        by_gold_key[key]=value+2 if -2<=value<=2 else 5
                    cells+=check_col(by_gold_key,pred[:,j])
                else:
                    cells+=check_col(sentiment(raw),pred[:,j])
    return checked_gold,cells

def run(task):
    d=registered_matrix(task);ng,cell=raw_compare(task,d)
    oracles=json.loads((BASE/'results'/(task+'-cost-oracle.json')).read_text());log=[]
    with gzip.open(BASE/'results'/(task+'-extra.csv.gz'),'rt') as f:log.extend(csv.DictReader(f))
    latent=BASE/'results'/(task+'-latent.csv')
    if latent.exists():
        with latent.open() as f:
            for row in csv.DictReader(f):
                row['direction']='coarse-fine';log.append(row)
    for direct in ('fine-coarse','coarse-fine'):
        lo,hi,y,*_=prepare(task,10,direct,'joint');truth=y.sum(0)>0
        for row in (s for s in log if s['direction']==direct):
            ix=np.array(list(map(int,row['order'].split())),int)
            assert len(ix)==len(set(ix))==int(row['paid']) and np.all(ix>=0) and np.all(ix<len(y))
            a=(lo.sum(0)+(y[ix]-lo[ix]).sum(0))>0;b=(hi.sum(0)-(hi[ix]-y[ix]).sum(0))<=0
            assert not (a&~truth).any() and not (b&truth).any()
            assert int(a.sum())==int(row['confirmed']) and int((a|b).sum())==int(row['decided'])
        o=next(r for r in oracles if r['direction']==direct);ix=np.array(o['witness'],int)
        assert len(ix)==len(set(ix))==o['clairvoyant_feasible'] and o['clairvoyant_lower']<=len(ix)
        assert np.array_equal((lo.sum(0)+(y[ix]-lo[ix]).sum(0))>0,truth)
    output={'task':task,'unique_items':ng,'original_prediction_cells_matched':cell,'additional_queues_replayed':len(log),'extra_cost_witnesses_replayed':len(oracles),'false_positive_or_negative':0}
    (BASE/'results'/(task+'-source-audit.json')).write_text(json.dumps(output,indent=2))
    print(json.dumps(output))
if __name__=='__main__':
    import sys
    run(sys.argv[1])

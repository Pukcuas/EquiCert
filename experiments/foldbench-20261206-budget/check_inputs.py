"""Verify the uncompressed public inputs and rebuild the three matrices from raw logs."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import numpy as np
import prepare_external as prep
import reuse


def rehydrate(root,stage):
    for src,dest in [('alpaca','alpaca-files'),('ifbench','ifbench'),('ifbench-b','ifbench-b'),('ifbench-c','ifbench-c'),('mife-en','mife-en')]:
        d=stage/dest;d.mkdir()
        for f in (root/'external/raw'/src).glob('*.gz'):
            if f.name=='official-input.jsonl.gz':
                out=stage/(src+'-prompts.jsonl')
            else:out=d/f.name.removesuffix('.gz')
            with gzip.open(f,'rb') as source,out.open('wb') as target:shutil.copyfileobj(source,target)
    for name in ('alpaca-download.json','en-download.json'):
        shutil.copy(root/'external'/name,stage/name)


def validate(root):
    records={}
    for p in sorted((root/'external').glob('*-inputs.json')):
        d=json.loads(p.read_text())
        for row in d.get('files',[])+d.get('inputs',[])+([d['official_input']] if 'official_input' in d else []):
            records[row['path']]=row
    for name,r in records.items():
        raw=gzip.decompress((root/name).read_bytes())
        assert len(raw)==r['bytes'] and hashlib.sha256(raw).hexdigest()==r['sha256']
    with tempfile.TemporaryDirectory(prefix='revision-rebuild-') as tmp:
        stage=Path(tmp)/'stage';stage.mkdir()
        rehydrate(root,stage)
        other=Path(tmp)/'rebuilt';(other/'external').mkdir(parents=True)
        prep.HERE=other;reuse.HERE=other
        freeze=json.loads((root/'external-freeze.json').read_text())
        prep.alpaca(stage)
        for n in ('mife-en','ifbench'):prep.instruction(stage,n,freeze)
        for panel,models in [('A',freeze['ifbench']['roster']),('B',json.loads((root/'reuse-freeze.json').read_text())['models']),('C',json.loads((root/'gain-freeze.json').read_text())['models'])]:
            reuse.make_panel(stage,panel,models)
        files=list((other/'external').glob('*.npz'))
        for p in files:
            with np.load(p) as a,np.load(root/'external'/p.name) as b:
                assert set(a.files)==set(b.files)
                for field in a.files:assert np.array_equal(a[field],b[field]),(p.name,field)
    return {'raw_files':len(records),'exact_matrix_rebuilds':sorted(p.name for p in files),'hash_failures':0}


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path);a=ap.parse_args();result=validate(Path(__file__).resolve().parent)
    if a.out:a.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))

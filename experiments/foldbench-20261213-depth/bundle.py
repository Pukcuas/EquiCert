"""Bundle both generations of results, without vendor runtimes or ONNX weights."""
from pathlib import Path
import hashlib,zipfile,json,csv,sys,os
R=Path(__file__).resolve().parent
root=R.parents[1]
prior=R.parent/'foldbench-20261213-tables'/'ACL2027_tables_replay.zip'
q=R.parent/'revision-evidence-20261205'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(1<<20),b''):h.update(x)
    return h.hexdigest()
def eligible(p):
    x=p.relative_to(R)
    return p.is_file() and not p.is_symlink() and not any(t.startswith('.') or t in ('deps','__pycache__') for t in x.parts) and not p.name.startswith('revision-') and p.suffix not in ['.pyc','.log','.zip','.onnx'] and p.name not in ('manifest.sha256','replay.sha256.txt')
current=sorted(p for p in R.rglob('*') if eligible(p))
(R/'manifest.sha256').write_text(''.join(sha(p)+'  '+p.relative_to(R).as_posix()+'\n' for p in current))
add=current+[R/'manifest.sha256',q/'literature/acquire2025.pdf',q/'sources/models/manifest.json',q/'predict.py',R.parent/'foldbench-20261208-comparison'/'近年顶会论文与引用.md']
add+=[q/'sources'/('chaosNLI_'+x+'.jsonl') for x in ['snli','mnli_m']]
add+=[q/'predictions'/m/(s+'.npz') for m in ['mobile','distil','deberta','mini2','base4'] for s in ['snli','mnli_m','alphanli']]
name=R/'ACL2027_depth_replay.zip'
tmp=R/'partial-depth.zip'
with zipfile.ZipFile(prior) as src,zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for n in src.namelist():
        assert not n.startswith('/') and '..' not in n.split('/')
        z.writestr(n,src.read(n))
    for p in add:
        n=p.relative_to(root).as_posix()
        if n in z.namelist():assert sha(p)==hashlib.sha256(src.read(n)).hexdigest()
        else:z.write(p,n)
with zipfile.ZipFile(tmp) as z:
    assert z.testzip() is None
    assert len(set(z.namelist()))==len(z.namelist())
    for p in add:assert sha(p)==hashlib.sha256(z.read(p.relative_to(root).as_posix())).hexdigest()
    for n in ('acquire','predictor','tiny','finite_more'):
        d=json.loads((R/(n+'_manifest.json')).read_text())
        for path,h in d.get('inputs',{}).items():
            if len(str(h))==64:
                assert hashlib.sha256(z.read('experiments/'+path)).hexdigest()==h,path
    print('verified',len(z.namelist()),'entries')
tmp.replace(name)
(R/'replay.sha256.txt').write_text(sha(name)+'  '+name.name+'\n')
print(name,round(name.stat().st_size/1048576,1),'MiB',sha(name))

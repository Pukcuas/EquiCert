"""Check the portable replay archive in an isolated temporary copy."""
import sys, tempfile, zipfile,os,subprocess,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory(prefix='foldbench-review-') as dest:
    with zipfile.ZipFile(R/'ACL2027_depth_replay.zip') as archive:
        assert not any(n.startswith('/') or '..' in n.split('/') for n in archive.namelist())
        archive.extractall(dest)
    d=Path(dest)/'experiments'/R.name
    sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    for s in (d/'manifest.sha256').read_text().splitlines():
        digest,r=s.split('  ',1)
        assert sha(d/r)==digest
    for wd,args in [(d,['onebit.py','--check']),(d,['audit_depth.py']),(d,['verify_prefix.py']),(d/'logic',['check.py']),(d,['pages.py'])]:
        q=subprocess.run([sys.executable,'-B',*args],cwd=wd,env={k:v for k,v in os.environ.items() if k not in ('PYTHONPATH','PYTHONHOME')},text=True,stdout=subprocess.PIPE)
        print('test',args,q.returncode,q.stdout[:128],flush=True)
        q.check_returncode()
    for n in ['intervals.csv','witness.csv','mechanism.csv','individual_cost.csv','prefix_check.json','ACL2027_depth.tex']:
        assert sha(d/n)==sha(R/n),n
    print('matched six artifacts from archive',flush=True)

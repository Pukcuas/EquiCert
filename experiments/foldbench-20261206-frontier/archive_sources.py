"""Package the exact original source objects that built each new board."""
import json,hashlib,tarfile
from pathlib import Path
from common import HERE

def archive(raw):
    dst=HERE/'sources';spec=json.loads((HERE/'source-freeze.json').read_text())
    with tarfile.open(dst/'helm-v0.2.2-originals.tar','w') as t:
        for task,models in spec['helm'].items():
            for m in models:
                for suffix in ('.instances.gz','.json.gz'):
                    key=task+'-'+m+suffix
                    t.add(raw/'helmraw/stored'/key,'helmraw/stored/'+key,recursive=False)
                for suffix in ('.instance-head','.json.hdr'):
                    key=task+'-'+m+suffix;t.add(raw/'helmraw'/key,'helmraw/'+key,recursive=False)
    with tarfile.open(dst/'sigir25-originals.tar.gz','w:gz',compresslevel=1) as t:
        for r in spec['sigir_files']:
            key='sigir-parts/'+r['path'];t.add(raw/key,key,recursive=False)
        for key in ('dl19-qrel.txt','dl20-qrel.txt'):t.add(raw/key,key,recursive=False)
if __name__=='__main__':
    import sys
    archive(Path(sys.argv[1]))

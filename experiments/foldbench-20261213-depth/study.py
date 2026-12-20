from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'foldbench-20261213-tables'))
from extend import *
R=Path(__file__).resolve().parent
EXT=('wanli','wanli-0','wanli-1','wanli-2')
def data(b):
    isext=b in EXT
    path=(R if isext else QA)/(b+'.npz')
    f=np.load(path)
    v=development(path,10)
    k=int(f['k'])
    n=len(v[1])
    single=np.ones(n,bool) if k else f['single_old'].astype(bool)
    if isext:
        assert not v[0].has_withdrawals
        assert (v[0].arc.hi[~v[0].arc.different]==-10).all()
    return v,k,single
def src(b):
    return b if b in EXT else source_tag(b)
def store_csv(path,rows):
    with (R/path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def boards():
    return EXT if 'external' in sys.argv else QA_BOARDS
def label():
    return '_external' if 'external' in sys.argv else ''
def panel(b,v,k,s):
    a=v[0].arc
    ans={}
    for z in ('bits','unanimous','full'):
        g=unpack(a.bits,k,s,pack_archive(a.bits,k,s,a.groups,z),z)
        vv=from_groups(v,g)
        if z=='full':
            assert np.array_equal(vv[0].arc.lo,a.lo) and np.array_equal(vv[0].arc.hi,a.hi)
        ans[z]=vv
    return ans
def order(b,v,seed,limit,method='pack_width'):
    t=audit.priority(b,seed,len(v[1]))
    if method=='uniform' or not len(v[0].arc.left):return np.argsort(t)[:limit]
    return obtain(*v,t,limit,method,5,board=b,seed=seed)

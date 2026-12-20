"""Fixed-archive revision audit. Candidates receive no unrevealed scores."""
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
PREV = PROJECT/'experiments/foldbench-20261206-budget'
sys.path.insert(0,str(PREV))
from experiment import OLD, audit, oldrun
from policies import Archive, Review, adaptive, ordered, static_scores
from selection import select as previous_select
from gain import queue as previous_gain

@dataclass
class Public:
    arc: Archive
    lower: np.ndarray
    upper: np.ndarray
    has_withdrawals: bool
    margin: int


class Ledger:
    def __init__(self, truth, grades, keep):
        self.truth=truth
        self.grades=grades
        self.keep=keep
        self.seen=np.zeros(len(grades),bool)

    def buy(self, ids):
        assert len(set(ids))==len(ids) and not self.seen[ids].any()
        self.seen[ids]=True
        return self.truth[ids].copy(),self.grades[ids].copy(),self.keep[ids].copy()


def development(path,margin=10):
    with np.load(path) as f:
        dat=dict(f)
    if 'cross_l' in dat:
        from reuse import arrays_for
        arc,y=arrays_for(path,'cross',margin)
        return Public(arc,dat['cross_l'].astype('i4'),dat['cross_u'].astype('i4'),False,margin),y,dat['revised'],np.ones(len(y),bool)
    arc,y=oldrun.board_arrays(dat,margin,audit)
    keep=dat['repair_keep'].astype(bool)
    return Public(arc,np.zeros_like(arc.bits,dtype='i4'),np.ones_like(arc.bits,dtype='i4'),not bool(dat.get('fixed_retention',False)),margin),y,dat['revised'],keep


def make_fixed(old,new,old_group,new_group,lower,upper,margin=10):
    old=old.astype('i4');new=new.astype('i4');lower=lower.astype('i4');upper=upper.astype('i4')
    a,b=audit.pairs(old,margin)
    diff=old[:,a]-old[:,b]
    same=new_group[:,a]==new_group[:,b]
    lo=np.where(same,-margin,1000*(lower[:,a]-upper[:,b])-margin)
    hi=np.where(same,-margin,1000*(upper[:,a]-lower[:,b])-margin)
    y=1000*(new[:,a]-new[:,b])-margin
    assert np.all(lo<=y) and np.all(y<=hi) and np.all(lower<=new) and np.all(new<=upper)
    arc=Archive(old,~same,diff,1000*diff-margin,lo,hi,new_group,a,b)
    return Public(arc,lower,upper,False,margin),y,new,np.ones(len(old),bool)


def old_paths():
    paths=sorted((PROJECT/'experiments/revision-evidence-20261205/prepared').glob('*.npz'))
    return paths+[OLD/'external/nq301-all.npz']+[PREV/'external'/('reuse-'+s+'.npz') for s in ('A','B','C')]


def origin(name):
    return name.split('-')[0] if name.startswith(('mmlu-','platinum-','chaos-','nq301-')) else name

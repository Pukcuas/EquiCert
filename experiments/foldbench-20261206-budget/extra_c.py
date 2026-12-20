"""Extra controls at exactly the same 90% budget as the locked panel-C method."""
import numpy as np
import public_test as pp
from experiment import HERE,compare
import reuse

if __name__=='__main__':
    pp.BUDGETS=(10,20,50,75,90,100)
    p=HERE/'external/reuse-C.npz';items=[('IFBench-panel-C',p)]
    for tag in ('anonymous','single','cross'):
        get=lambda f,m:reuse.arrays_for(f,tag,m)
        pp.extras(items,loader=get,prefix='reuse-extra-C-'+tag)
        compare(items,['focus','extrapolate','irt_disc'],pp.BUDGETS,16,'reuse-aux-C-'+tag+'.csv.gz',loader=get)

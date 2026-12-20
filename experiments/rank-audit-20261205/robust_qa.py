"""Cross the FiD matching rule and availability of the final eligible roster."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit import audit
from train import train

def main(root):
    out=root/"robustness"
    out.mkdir(exist_ok=True)
    directory=root/"prepared"
    for other_rule,known in ((False,True),(True,False),(True,True)):
        tag=("substring" if other_rule else "exact")+"-"+("known" if known else "unknown")
        work=out/tag;prep=work/"prepared";prep.mkdir(parents=True,exist_ok=True)
        for p in directory.glob("*.npz"):
            if not p.name.startswith("evouna"):
                # Only question IDs are needed for overlap checks. train() also produces
                # outside-source predictions, so use original boards without copying raw data.
                continue
            s=dict(np.load(p))
            if other_rule:
                s["old"][:,0]=s["X"][:,0,-1].astype(np.int16)
                s["X"][:,:,0]=s["old"]
                s["X"][:,:,1]=s["old"].mean(1)[:,None]
            if known:
                mask=s["keep"]
                s={k:(v if k=="names" else v[mask]) for k,v in s.items()}
            np.savez_compressed(prep/p.name,**s)
        # A link-free, portable training input for the overlap exclusion.
        extra={p.stem:np.load(p)["ids"] for p in directory.glob("*.npz") if p.stem in ("nq301","mmlu-filter")}
        train(prep,work/"training",extra)
        audit(prep,work/"training",work/"results")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path)
    main(p.parse_args().root)

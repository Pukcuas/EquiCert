"""Recompute development, external panels, baselines, summaries, and independent checks."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main(project,work):
    source=Path(__file__).resolve().parent
    if work.exists() and any(work.iterdir()):
        raise SystemExit('Choose an empty output directory for this reproduction.')
    work.mkdir(parents=True,exist_ok=True)
    results=work/'results';ext=work/'external'
    prepared=project/'experiments/revision-evidence-20261205/prepared'
    env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','VECLIB_MAXIMUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
    def call(file,*args):
        subprocess.run([sys.executable,'-u',str(source/file),*map(str,args)],env=env,check=True)
    for phase in ('main','sensitivity'):
        call('run.py','--project',project,'--out',results,'--phase',phase)
    call('fisher.py','--project',project,'--input',prepared,'--out',results,'--phase','main')
    call('external.py','prepare','--project',project,'--folder',ext,'--archive',source/'external/answer-equivalence-5032298.zip','--references',source/'external/SQuAD-v1.1-dev.json.gz')
    call('external.py','run','--project',project,'--folder',ext,'--out',results)
    for phase,inp in [('main',prepared),('external',ext)]:
        call('controls.py','--project',project,'--input',inp,'--out',results,'--phase',phase)
        call('rank_estimates.py','--project',project,'--out',results,'--phase',phase)
    call('rank_estimates.py','--project',project,'--out',results,'--phase','summary')
    call('summarize.py',results)
    call('verify.py','--project',project,'--out',results)
    print('Reproduction complete:',results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();main(a.project.resolve(),a.out.resolve())


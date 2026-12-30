"""Full CPU replication of the offline pilot. Uses the preflight venv and no solver."""
import argparse
from pathlib import Path
import os
import subprocess
import sys

HERE=Path(__file__).resolve().parent


def call(script,*args):
    cmd=[sys.executable,'-E','-s','-B',str(HERE/script),*map(str,args)]
    subprocess.run(cmd,check=True)


def compare(left,right):
    if left.read_bytes()!=right.read_bytes():
        raise ValueError('Numeric or byte drift in '+str(left))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot',type=Path,required=True,help='Extracted private pilot directory')
    p.add_argument('--out',type=Path,required=True,help='Fresh private destination')
    p.add_argument('--reuse-fits',action='store_true',help='Reuse the main and elite checkpoints')
    a=p.parse_args()
    os.umask(0o077)
    for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[var]='1'
    data=a.pilot/'data'
    out=a.out
    out.mkdir(parents=True)
    fits=a.pilot if a.reuse_fits else out
    if not a.reuse_fits:
        for seed in (11,23,47):
            call('learn.py','--data',data,'--seed',seed,'--out',fits/'fits')
            call('elite.py','--data',data,'--seed',seed,'--fits',fits/'elite')
    call('rank.py','--data',data,'--fits',fits/'fits','--out',out/'predicted')
    call('fields.py','--data',data,'--fits',fits/'fits','--out',out/'fields')
    call('elite.py','--data',data,'--fits',fits/'elite','--evaluate',out/'elite.csv')
    for kind,results,detail in [('predicted','results','decisions.csv'),
                                ('fields','field_results','field_decisions.csv')]:
        call('replay.py','--choices',data/'choices.csv','--scores',out/kind/'scores.csv',
             '--pairs',HERE.parent/'exp10/results/pairs.csv','--details',out/detail,'--out',out/results)
    call('components.py','--choices',data/'choices.csv','--details',out/'decisions.csv',
         '--out',out/'results/components.csv')
    for f in ('predicted/scores.csv','fields/scores.csv','decisions.csv','field_decisions.csv'):
        compare(out/f,a.pilot/f)
    for f in ('results','field_results'):
        for path in (HERE/f).iterdir():
            if path.is_file() and path.suffix in ('.csv','.json'):
                compare(out/f/path.name,path)
    compare(out/'elite.csv',HERE/'elite.csv')
    compare(out/'predicted/diagnostics.json',HERE/'diagnostics.json')
    print('Matched both score matrices, all decisions, geometry diagnostics and offline reports.')


if __name__=='__main__':
    main()

"""Recreate the five encoders per seed, metric scores and all offline decisions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent


def run(data,out,workers=2,fits=None):
    os.umask(0o077)
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[k]='1'
    def call(file,*args):
        subprocess.run([sys.executable,'-E','-s','-B',str(HERE/file),*map(str,args)],check=True)
    def same(a,b):
        if a.read_bytes()!=b.read_bytes():
            raise ValueError('Byte drift, compare '+str(a)+' against '+str(b))
    out.mkdir(parents=True)
    results=out/'results'
    call('test_metric.py','-v')
    call('folds.py','--data',data,'--out',out/'folds.json')
    same(out/'folds.json',HERE/'folds.json')
    if fits is None:
        fits=out/'fits'
        def one(g):
            call('fit.py','--data',data,'--fits',fits,'--family',g)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(one,'ABCDE'))
    def calc(spec):
        order,folder=spec
        call('metric.py','--data',data,'--fits',fits,'--out',out/folder,'--order',order)
    with ThreadPoolExecutor(max_workers=min(workers,3)) as pool:
        list(pool.map(calc,[(5,'scores'),(15,'order15'),(31,'order31')]))
    common=['--data',data,'--scores',out/'scores']
    call('evaluate.py',*common,'--fine',out/'order15','--out',results,'--private',out/'decisions.csv')
    call('diagnose.py',*common,'--out',results/'hindsight.csv')
    call('direction.py',*common,'--out',results/'direction.csv','--detail',out/'context.csv')
    call('replicate11.py','--data',data,'--detail',out/'context.csv','--summary',results/'direction.csv')
    call('stress.py','--data',data,'--out',results,'--paths',out/'stress.csv')
    call('robustness.py','--data',data,'--pilot',out,'--out',results)
    for f in results.glob('*.csv'):
        same(f,HERE/'results'/f.name)
    print('All replayed tables matched byte for byte.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--workers',type=int,choices=range(1,6),default=2)
    p.add_argument('--fits',type=Path,help='Reuse a trusted copy of the frozen JEPA checkpoints')
    run(**vars(p.parse_args()))

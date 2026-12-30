"""Offline recovery and native reconstruction of the frozen 625 AT trial."""
import argparse
import json
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'completions')]
from portable import BIN,unpack
from study import check,digest,EXTRA


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kit',type=Path,required=True,help='SeqTO_Offline_Kit.zip')
    p.add_argument('--archive',type=Path,required=True,help='SeqTO_625AT_Refinement.zip')
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--workers',type=int,choices=range(1,9),default=8)
    p.add_argument('--preflight',action='store_true',help='Verify the inputs and cached starting shortlist only')
    a=p.parse_args()
    if (sys.platform,platform.machine(),sys.version_info[:2],platform.python_implementation())!=(
            'linux','x86_64',(3,12),'CPython'):
        p.error('Use Linux x86-64 and CPython 3.12')
    os.umask(0o077)
    root=a.dest.resolve()
    if root.is_relative_to(HERE.parents[2]):
        p.error('Use a fresh private folder outside the checkout')
    root.mkdir(parents=True)
    check(shutil.disk_usage(root).free>2*1024**3,'Allow at least 2 GiB free')
    inputs,work=root/'inputs',root/'work'
    unpack(a.kit,inputs)
    work.mkdir()
    with ZipFile(a.archive) as z:
        check(z.getinfo('study/extra.txt').file_size<300000,'Unexpected exclusions')
        (work/'extra.txt').write_bytes(z.read('study/extra.txt'))
        if a.preflight:
            (work/'dreams.csv').write_bytes(z.read('study/dreams.csv'))
    check(digest(work/'extra.txt')==EXTRA,'Exclusion digest')
    env=dict(PATH=os.defpath,HOME=str(root),LANG='C.UTF-8',FEMM_DIR=str(inputs/BIN),
             QT_QPA_PLATFORM='offscreen',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
             MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PIP_CONFIG_FILE=os.devnull,
             TORCH_FORCE_WEIGHTS_ONLY_LOAD='1')

    def call(*cmd):
        subprocess.run(cmd,cwd=root,env=env,check=True)

    py=root/'venv/bin/python'
    call(sys.executable,'-I','-m','venv',root/'venv')
    call(py,'-I','-m','pip','--disable-pip-version-check','install','--no-index','--no-cache-dir',
         '--no-deps',*sorted((inputs/'wheels').glob('*.whl')))
    call(py,'-I','-m','pip','check')

    def stage(script,num):
        call(py,'-E','-s','-B',HERE/script,'--inputs',inputs,'--work',work,'--stage',str(num),
             '--workers',str(a.workers))

    def lock(num):
        path=HERE/f'lock{num}.json'
        for name,h in json.loads(path.read_text()).items():
            check(digest(work/name)==h,f'Drift in {name}. Preserve this run and compare masks and scores.')
        shutil.copyfile(path,work/'locks.json')

    if not a.preflight:
        call(py,'-E','-s','-B',HERE/'imagine.py','--inputs',inputs,'--out',work/'dreams.csv')
    stage('select_local.py',0)
    if a.preflight:
        hashes=json.loads((HERE/'lock1.json').read_text())
        for name in ('dreams.csv','picks0.csv','labels0.csv'):
            check(digest(work/name)==hashes[name],name)
        print('Verified starting shortlist and recovered forces. No new FEMM calls.')
        return
    for num in [1,2]:
        stage('select_local.py',num)
        lock(num)
        stage('measure.py',num)
    stage('measure.py',3)
    stage('paths.py',3)
    call(py,'-E','-s','-B','-S',HERE/'validate.py','--work',work,'--out',root/'results')
    for path in (HERE/'results').glob('*.csv'):
        check(path.read_bytes()==(root/'results'/path.name).read_bytes(),'Different results in '+path.name)
    print('Native rerun exactly reproduced the tables.')


if __name__=='__main__':
    main()

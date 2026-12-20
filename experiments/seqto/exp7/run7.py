"""Reconstruct Experiment 7 from its private archive and the offline SeqTO kit."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'completions')]
from portable import BIN, unpack
from plan7 import PRIOR
from solve7 import MODELS
from study import check, digest


def extract_prior(archive, prior):
    """Use only pinned prior inputs, ignoring the archived predictions and outcomes."""
    files = {**PRIOR, **{f'native3/{i}/design.fem': h for i, h in enumerate(MODELS)}}
    with ZipFile(archive) as z:
        names = z.namelist()
        for name, sha in files.items():
            member = 'prior/' + name
            check(names.count(member) == 1 and z.getinfo(member).file_size < 300000,
                  'Unexpected archive entry ' + member)
            path = prior / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(z.read(member))
            check(digest(path) == sha, 'Prior input mismatch ' + member)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kit', type=Path, required=True, help='SeqTO_Offline_Kit.zip')
    parser.add_argument('--archive', type=Path, required=True, help='Private Experiment 7 ZIP')
    parser.add_argument('--dest', type=Path, required=True, help='Fresh directory outside the checkout')
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=6)
    parser.add_argument('--preflight', action='store_true', help='Regenerate both shortlists without FEMM')
    args = parser.parse_args()
    if (sys.platform, platform.machine(), platform.python_implementation(), sys.version_info[:2]) != (
            'linux', 'x86_64', 'CPython', (3, 12)):
        parser.error('Use Linux x86-64 and CPython 3.12')
    root = args.dest.resolve()
    if root.is_relative_to(HERE.parents[2]) or root.exists():
        parser.error('Choose a fresh private directory outside the checkout')
    os.umask(0o077)
    root.mkdir(parents=True)
    needed = 2 if args.preflight else 4
    check(shutil.disk_usage(root).free >= needed * 1024**3, f'Allow at least {needed} GiB free')
    inputs, prior, work = root / 'inputs', root / 'prior', root / 'work'
    extract_prior(args.archive, prior)
    unpack(args.kit, inputs)
    env = dict(PATH=os.defpath, HOME=str(root), LANG='C.UTF-8', FEMM_DIR=str(inputs / BIN),
               QT_QPA_PLATFORM='offscreen', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PIP_CONFIG_FILE=os.devnull,
               TORCH_FORCE_WEIGHTS_ONLY_LOAD='1')

    def call(*cmd):
        subprocess.run(cmd, cwd=root, env=env, check=True)

    py = root / 'venv/bin/python'
    call(sys.executable, '-I', '-m', 'venv', root / 'venv')
    call(py, '-I', '-m', 'pip', '--disable-pip-version-check', 'install', '--no-index',
         '--no-cache-dir', '--no-deps', *sorted((inputs / 'wheels').glob('*.whl')))
    call(py, '-I', '-m', 'pip', 'check')
    common = ['--prior', prior, '--work', work]
    call(py, '-E', '-s', '-B', HERE / 'plan7.py', *common, '--inputs', inputs)
    for name, sha in json.loads((HERE / 'lock.json').read_text()).items():
        check(digest(work / name) == sha, 'Shortlist drift in ' + name)
    print('Reproduced eligibility and both frozen shortlists. Zero FEMM calls so far.', flush=True)
    if args.preflight:
        return
    for phase in ('initial', 'search', 'final'):
        call(py, '-E', '-s', '-B', HERE / 'solve7.py', *common, '--inputs', inputs,
             '--phase', phase, '--workers', str(args.workers))
    call(py, '-E', '-s', '-B', HERE / 'verify7.py', *common, '--out', root / 'results')


if __name__ == '__main__':
    main()

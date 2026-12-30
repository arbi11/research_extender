"""Recreate the locked Experiment 9 pairs, optionally performing 200 fresh FEMM solves."""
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
from frame9 import FILES, check, digest


def extract_prior(archive, prior):
    """Extract only the pinned inputs. Never use archived solver results for this run."""
    with ZipFile(archive) as z:
        entries = [n for n in z.namelist() if n.startswith('prior/') and not n.endswith('/')]
        expected = {'prior/' + name for name in FILES}
        check(len(entries) == len(expected) and set(entries) == expected,
              'Prior input list is incomplete, duplicated or unexpected')
        for name, sha in FILES.items():
            member = 'prior/' + name
            check(z.getinfo(member).file_size <= 2 * 1024**2, 'Oversized prior input ' + name)
            path = prior / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as target:
                target.write(z.read(member))
            check(digest(path) == sha, 'Prior input mismatch ' + name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kit', type=Path, required=True, help='SeqTO_Offline_Kit.zip')
    parser.add_argument('--archive', type=Path, required=True, help='SeqTO_Experiment9.zip')
    parser.add_argument('--dest', type=Path, required=True, help='Fresh private directory outside checkout')
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=8)
    parser.add_argument('--preflight', action='store_true', help='Regenerate the pairs without FEMM calls')
    args = parser.parse_args()
    if (sys.platform, platform.machine(), platform.python_implementation(), sys.version_info[:2]) != (
            'linux', 'x86_64', 'CPython', (3, 12)):
        parser.error('Use Linux x86-64 and CPython 3.12')
    root = args.dest.resolve()
    if root.is_relative_to(HERE.parents[2]) or root.exists():
        parser.error('Choose a fresh private directory outside the checkout')
    lock = json.loads((HERE / 'lock.json').read_text())
    check(isinstance(lock, dict) and lock, 'Missing selection fingerprints')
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
    for stage in ('frame9.py', 'plan9.py'):
        call(py, '-E', '-s', '-B', HERE / stage, '--inputs', inputs, *common)
    for name, sha in lock.items():
        path = work / name
        check(path.resolve().is_relative_to(work) and path.is_file() and digest(path) == sha,
              'Selection drift in ' + name)
    print('Reproduced the locked 100 pairs. Zero FEMM calls so far.', flush=True)
    if args.preflight:
        return
    call(py, '-E', '-s', '-B', HERE / 'measure9.py', '--inputs', inputs, *common,
         '--workers', str(args.workers))
    call(py, '-E', '-s', '-B', HERE / 'verify9.py', *common, '--out', root / 'results')


if __name__ == '__main__':
    main()

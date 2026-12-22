"""Rebuild the Experiment 10 sample offline, optionally spending 200 fresh FEMM calls."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
NINE = HERE.parent / 'exp9'
sys.path[:0] = [str(NINE), str(HERE.parent / 'completions')]
from run9 import extract_prior
from portable import BIN, unpack
from frame9 import check, digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kit', type=Path, required=True, help='SeqTO_Offline_Kit.zip')
    p.add_argument('--archive', type=Path, required=True, help='SeqTO_Experiment9.zip')
    p.add_argument('--dest', type=Path, required=True, help='Fresh private directory outside checkout')
    p.add_argument('--workers', type=int, choices=range(1, 9), default=8)
    p.add_argument('--preflight', action='store_true', help='Regenerate both selections with no FEMM calls')
    args = p.parse_args()
    if (sys.platform, platform.machine(), platform.python_implementation(), sys.version_info[:2]) != (
            'linux', 'x86_64', 'CPython', (3, 12)):
        p.error('Use Linux x86-64 and CPython 3.12')
    root = args.dest.resolve()
    if root.is_relative_to(HERE.parents[2]) or root.exists():
        p.error('Choose a fresh private directory outside the checkout')
    expected = json.loads((HERE / 'lock.json').read_text())
    check(set(expected) == {'choices.csv', 'frame.csv'}, 'Missing Experiment 10 fingerprints')
    previous = json.loads((NINE / 'lock.json').read_text())
    check(set(previous) == {'choices.csv', 'frame.csv'}, 'Missing Experiment 9 fingerprints')
    os.umask(0o077)
    root.mkdir(parents=True)
    needed = 2 if args.preflight else 4
    check(shutil.disk_usage(root).free >= needed * 1024**3, f'Allow at least {needed} GiB free')
    inputs, prior, nine, work = (root / name for name in ('inputs', 'prior', 'nine', 'work'))
    # Extract only the fourteen pinned inputs. Both draws are generated from scratch.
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
    python = [py, '-E', '-s', '-B']
    for stage in ('frame9.py', 'plan9.py'):
        call(*python, NINE / stage, '--prior', prior, '--inputs', inputs, '--work', nine)
    for name, value in previous.items():
        check(digest(nine / name) == value, 'Experiment 9 selection drift in ' + name)
    common = ['--prior', prior, '--nine', nine, '--work', work]
    call(*python, HERE / 'plan10.py', *common, '--inputs', inputs)
    check(json.loads((work / 'lock.json').read_text()) == expected, 'Experiment 10 selection drift')
    for name, value in expected.items():
        check(digest(work / name) == value, 'Experiment 10 selection drift in ' + name)
    print('Both 100-pair selections reproduced. Zero FEMM calls so far.', flush=True)
    if args.preflight:
        return
    call(*python, HERE / 'measure10.py', *common, '--inputs', inputs, '--workers', str(args.workers))
    call(*python, HERE / 'verify10.py', *common, '--out', root / 'results')


if __name__ == '__main__':
    main()

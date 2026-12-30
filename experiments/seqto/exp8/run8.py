"""Replay the 10,000 trajectories, audit archived decisions, or repeat 200 FEMM calls."""
import argparse
import json
import math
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
from plan8 import BLOCK, PHASES, SIZES, fingerprint
from study import check, digest, read


def member(archive, name, path):
    """Read only a requested, bounded data member into a fresh directory."""
    with ZipFile(archive) as z:
        check(z.namelist().count(name) == 1 and z.getinfo(name).file_size < 500000,
              'Missing, oversized or duplicate input ' + name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as out:
            out.write(z.read(name))


def archived_phase(archive, work, index):
    """Expose labels only after regenerating and checking this phase's selection."""
    phase = PHASES[index]
    filename = phase + '.csv'
    member(archive, 'study/' + filename, work / filename)
    choices = read(work / (phase + '_picks.csv'))
    results = read(work / filename)
    check(len(results) == len(choices) == SIZES[index], 'Incomplete ' + phase)
    for r, choice in zip(results, choices):
        check(all(r[k] == choice[k] for k in ('call', 'group', 'key')), 'Wrong order in ' + phase)
        f = float(r['force_N'])
        check(math.isfinite(f) and f > 0, 'Invalid force')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kit', type=Path, required=True, help='SeqTO_Offline_Kit.zip')
    parser.add_argument('--archive', type=Path, required=True, help='SeqTO_Experiment8.zip')
    parser.add_argument('--dest', type=Path, required=True, help='Fresh private directory outside checkout')
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=8)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--preflight', action='store_true', help='Replay imagination and select five starts only')
    mode.add_argument('--audit', action='store_true', help='Rebuild every shortlist using archived fields and forces')
    args = parser.parse_args()
    if (sys.platform, platform.machine(), platform.python_implementation(), sys.version_info[:2]) != (
            'linux', 'x86_64', 'CPython', (3, 12)):
        parser.error('Use Linux x86-64 and CPython 3.12')
    root = args.dest.resolve()
    if root.is_relative_to(HERE.parents[2]) or root.exists():
        parser.error('Choose a fresh private directory outside the checkout')
    phases = PHASES[:1] if args.preflight else PHASES
    locks = [json.loads((HERE / (phase + '_lock.json')).read_text()) for phase in phases]
    os.umask(0o077)
    root.mkdir(parents=True)
    needed = 2 if args.preflight or args.audit else 4
    check(shutil.disk_usage(root).free >= needed * 1024**3, f'Allow at least {needed} GiB free')
    inputs, prior, work = root / 'inputs', root / 'prior', root / 'work'
    for name, sha in BLOCK.items():
        member(args.archive, 'prior/' + name, prior / name)
        check(digest(prior / name) == sha, 'Prior input mismatch ' + name)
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
    for policy in range(3):
        call(py, '-E', '-s', '-B', HERE / 'imagine8.py', '--inputs', inputs, '--work', work,
             '--policy', str(policy))
    labels = {}
    for i, phase in enumerate(phases):
        cmd = [py, '-E', '-s', '-B', HERE / 'plan8.py', *common, '--inputs', inputs,
               '--phase', phase, '--workers', str(args.workers), '--action']
        call(*cmd, 'plan')
        check(fingerprint(work, i) == locks[i], 'Selection drift in ' + phase)
        if args.preflight:
            print('Reproduced 10,000 trajectories and five starts. Zero FEMM calls.')
            return
        if args.audit:
            for r in archived_phase(args.archive, work, i):
                if phase == 'repeats':
                    check(abs(labels[r['key']] - float(r['force_N'])) <= 0.001, 'Repeat drift')
                else:
                    labels[r['key']] = float(r['force_N'])
        else:
            call(*cmd, 'measure')
    if args.audit:
        print('Reproduced all four shortlists with archived labels. Zero FEMM calls.')
        return
    call(py, '-E', '-s', '-B', HERE / 'verify8.py', *common, '--out', root / 'results')


if __name__ == '__main__':
    main()

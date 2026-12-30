"""Rebuild Experiment 13 offline. Only --run requests new FEMM solves (200)."""
import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
SEQ = HERE.parent
sys.path.insert(0, str(SEQ / 'exp12'))
from run12 import extract as extract12, copy_member
from portable import BIN, unpack
from frame9 import check

PINS = {
    'training.csv': '172bc0a2c13f975c9e8d46b4e7ecedc68337508157237fac4eb9f19d164f7710',
    'twelve/choices.csv': 'df94ace04aa5dd332aa88c643b4a8699fc1595742bc1c8e3eb215d861b899979',
    'twelve/paired.csv': 'cea13cda61c51a5320a559068d9fb1a0ddbc9d03d9c7b303ff3a61c9bf0d438e',
}


def extract(archive, base, work, audit):
    """Extract pinned historical inputs. Only audit mode may see E13 outcomes."""
    extract12(archive, base, work, False)
    with ZipFile(archive) as z:
        for name, expected in PINS.items():
            check(z.getinfo(name).file_size <= 1024**2, 'Oversized input ' + name)
            copy_member(z, name, base / name, expected)
        if not audit:
            return
        # Verify the complete ZIP against the digest published separately on GitHub.
        check(z.getinfo('SHA256SUMS').file_size <= 2 * 1024**2, 'Oversized manifest')
        expected = {}
        for line in z.read('SHA256SUMS').decode().splitlines():
            sha, name = line.split(maxsplit=1)
            name = name.removeprefix('./')
            check(name not in expected, 'Duplicate manifest entry')
            expected[name] = sha
        selected = {n for n in z.namelist() if n.startswith('thirteen/') and not n.endswith('/')}
        check(selected and selected == {n for n in expected if n.startswith('thirteen/')},
              'Missing or unlisted Experiment 13 data')
        check(sum(z.getinfo(n).file_size for n in selected) <= 1024**3, 'Oversized audit data')
        for name in sorted(selected):
            relative = Path(name.removeprefix('thirteen/'))
            check(not relative.is_absolute() and '..' not in relative.parts, 'Unsafe archive path')
            path = work / relative
            check(path.resolve().is_relative_to(work), 'Unsafe archive destination')
            copy_member(z, name, path, expected[name])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kit', type=Path, required=True, help='SeqTO_Offline_Kit.zip')
    p.add_argument('--archive', type=Path, required=True, help='SeqTO_Experiment13.zip')
    p.add_argument('--dest', type=Path, required=True, help='New private directory outside checkout')
    p.add_argument('--workers', type=int, choices=range(1, 9), default=8)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight', action='store_true', help='Generate the first selection, zero solves')
    mode.add_argument('--audit', action='store_true', help='Replay decisions and verify archived data, zero solves')
    mode.add_argument('--run', action='store_true', help='Start a new search with a 200-solve budget')
    args = p.parse_args()
    if (sys.platform, platform.machine(), platform.python_implementation(), sys.version_info[:2]) != (
            'linux', 'x86_64', 'CPython', (3, 12)):
        p.error('Use Linux x86-64 and CPython 3.12')
    root = args.dest.resolve()
    if root.is_relative_to(HERE.parents[2]) or root.exists():
        p.error('Choose a fresh private directory outside the checkout')
    os.umask(0o077)
    root.mkdir(parents=True)
    needed = 4 if args.run else 3 if args.audit else 2
    check(shutil.disk_usage(root).free >= needed * 1024**3, f'Allow at least {needed} GiB free')
    inputs, base, work = (root / name for name in ('inputs', 'base', 'work'))
    extract(args.archive, base, work, args.audit)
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
    common = ['--inputs', inputs, '--base', base, '--work', work]
    plan = [*python, HERE / 'plan13.py', *common]
    if args.preflight:
        call(*plan, '--preflight')
        print('Preflight complete. Zero solves.')
        return
    if args.audit:
        call(*plan, '--audit')
    else:
        call(*plan, '--run', '--workers', str(args.workers))
    call(*python, HERE / 'verify13.py', *common, '--out', root / 'results')
    print('Archived audit complete. Zero solves.' if args.audit else 'Fresh run verified.')
    print('Results in', root / 'results')


if __name__ == '__main__':
    main()

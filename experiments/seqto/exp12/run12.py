"""Rebuild Experiment 12 offline. Only --run requests new FEMM solves (200)."""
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
SEQ = HERE.parent
sys.path[:0] = [str(SEQ / 'exp9'), str(SEQ / 'completions')]
from run9 import extract_prior
from portable import BIN, unpack
from frame9 import check, digest

POLICY = '29b151c6b3fb81094cfc07638c6a7c941fb6079f959ce3c8a52ba508de7cdb15'
SCORER = '4ef0189cc0f138f89ed1842fcb53ff26034c4b7f486e10ef61b26279a0eb18a2'


def copy_member(z, name, path, expected):
    path.parent.mkdir(exist_ok=True, parents=True)
    with z.open(name) as src, path.open('xb') as dst:
        shutil.copyfileobj(src, dst)
    check(digest(path) == expected, 'Bad checksum for ' + name)


def extract(archive, base, work, audit):
    """Read E12 measurements only in audit mode. Never execute code from the ZIP."""
    check(digest(SEQ / 'exp11/recommend.py') == SCORER, 'Experiment 11 scorer changed')
    extract_prior(archive, base / 'prior')
    pins = {'policy.json': POLICY,
            'challengers.csv': 'de936dc983d663f102a5889d5dc39a4517410fa6a3728b6ad4f53015075d9339'}
    for path, exp in (('nine', 'exp9'), ('study', 'exp10')):
        pins[path + '/choices.csv'] = json.loads((SEQ / exp / 'lock.json').read_text())['choices.csv']
    with ZipFile(archive) as z:
        names = z.namelist()
        check(len(names) == len(set(names)), 'Duplicate archive entry')
        for name, sha in pins.items():
            check(z.getinfo(name).file_size <= 1024**2, 'Oversized input ' + name)
            copy_member(z, name, base / name, sha)
        if not audit:
            return
        # The manifest checks integrity, not provenance. Verify the ZIP against
        # the published digest separately when receiving it from another machine.
        check(z.getinfo('SHA256SUMS').file_size <= 2 * 1024**2, 'Oversized manifest')
        expected = {}
        for line in z.read('SHA256SUMS').decode().splitlines():
            sha, name = line.split(maxsplit=1)
            name = name.removeprefix('./')
            check(name not in expected, 'Duplicate manifest entry')
            expected[name] = sha
        selected = {n for n in names if n.startswith('twelve/') and not n.endswith('/')}
        check(selected and selected == {n for n in expected if n.startswith('twelve/')},
              'Missing or unlisted Experiment 12 data')
        check(sum(z.getinfo(n).file_size for n in selected) <= 1024**3, 'Oversized audit data')
        for name in sorted(selected):
            path = work / name.removeprefix('twelve/')
            check(path.resolve().is_relative_to(work) and '..' not in path.parts,
                  'Unsafe archive path')
            copy_member(z, name, path, expected[name])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kit', type=Path, required=True, help='SeqTO_Offline_Kit.zip')
    p.add_argument('--archive', type=Path, required=True, help='SeqTO_Experiment12.zip')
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
    plan = [*python, HERE / 'plan12.py', *common]
    if args.preflight:
        call(*plan, '--preflight')
        print('Preflight complete. Zero solves.')
        return
    if args.audit:
        call(*plan, '--audit')
    else:
        call(*plan, '--run', '--workers', str(args.workers))
    call(*python, HERE / 'verify12.py', *common, '--out', root / 'results')
    print('Archived audit complete. Zero solves.' if args.audit else 'Fresh run verified.')
    print('Results in', root / 'results')


if __name__ == '__main__':
    main()

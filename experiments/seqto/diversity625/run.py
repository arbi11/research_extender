"""Offline reconstruction of the frozen geometric diversity trial."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
COMP = HERE.parent / 'completions'
sys.path.insert(0, str(COMP))
from portable import BIN, unpack
from check_results import ARCHIVE_SHA256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kit', type=Path, required=True)
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--dest', type=Path, required=True)
    p.add_argument('--workers', type=int, default=8, choices=range(1, 9))
    a = p.parse_args()
    if (sys.platform, platform.machine(), platform.python_implementation(),
            sys.version_info[:2]) != ('linux', 'x86_64', 'CPython', (3, 12)):
        p.error('Use CPython 3.12 on Linux x86-64')
    root = a.dest.resolve()
    if root.is_relative_to(HERE.parents[2]):
        p.error('Use a fresh private destination outside this checkout')
    os.umask(0o077)
    root.mkdir(parents=True)
    if shutil.disk_usage(root).free < 3 * 1024**3:
        p.error('Allow 3 GiB free space for the run')
    src, py = root / 'inputs', root / 'venv/bin/python'
    unpack(a.kit, src)
    with a.archive.open('rb') as f:
        if sha256(f.read()).hexdigest() != ARCHIVE_SHA256:
            p.error('Use the original completion archive')
        f.seek(0)
        with ZipFile(f) as z:
            z.extractall(root / 'old')
    env = dict(PATH=os.defpath, HOME=str(root), LANG='C.UTF-8', FEMM_DIR=str(src / BIN),
               QT_QPA_PLATFORM='offscreen', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PIP_CONFIG_FILE=os.devnull)

    def call(*cmd):
        subprocess.run(cmd, cwd=root, env=env, check=True)

    call(sys.executable, '-I', '-m', 'venv', root / 'venv')
    call(py, '-I', '-m', 'pip', '--disable-pip-version-check', 'install',
         '--no-index', '--no-cache-dir', '--no-deps', *sorted((src / 'wheels').glob('*.whl')))
    call(py, '-I', '-m', 'pip', 'check')
    params = ('--run', root, '--old', root / 'old/completions', '--workers', str(a.workers))
    work = root / 'study'
    compare = (py, '-E', '-s', '-B', '-S', HERE / 'assessment.py', '--work', work)
    for step in ['rollout.py', 'choose.py']:
        call(py, '-E', '-s', '-B', HERE / step, *params)
    call(*compare, '--plans-only')
    call(py, '-E', '-s', '-B', HERE / 'measure.py', *params)
    call(*compare, '--out', work / 'results')
    for path in sorted((HERE / 'results').glob('*.csv')):
        if path.read_text() != (work / 'results' / path.name).read_text():
            raise ValueError(f'Changed table: {path.name}')
    print('Native reproduction matched the original tables.')


if __name__ == '__main__':
    main()

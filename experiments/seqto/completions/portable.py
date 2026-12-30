"""Rebuild the frozen SeqTO trial from validated private inputs, offline."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent
BIN = 'book/_toolchain/femm-qt/linux-x86_64'
WHEEL_COUNT = 11


def unpack(kit, dest):
    expected = json.loads((HERE / 'kit_files.json').read_text())
    with zipfile.ZipFile(kit) as z:
        if len(z.namelist()) != len(expected) or set(z.namelist()) != set(expected):
            raise ValueError('Kit has missing, duplicate or unexpected names')
        if sum(f.file_size for f in z.infolist()) > 500 * 1024**2:
            raise ValueError('Kit exceeds the size of the frozen files')
        for name, digest in expected.items():
            target = dest / name
            if not target.resolve().is_relative_to(dest):
                raise ValueError('Path outside destination')
            target.parent.mkdir(exist_ok=True, parents=True)
            h = hashlib.sha256()
            with z.open(name) as source, target.open('xb') as out:
                for block in iter(lambda: source.read(1024**2), b''):
                    h.update(block)
                    out.write(block)
            if h.hexdigest() != digest:
                raise ValueError(f'Kit hash mismatch for {name}')
    for binary in ['femm_headless', 'fkn']:
        (dest / BIN / binary).chmod(0o700)
    print(f'Validated {len(expected)} private files before installing or importing.', flush=True)


def check_ports():
    # The FEMM wrapper may attach to an existing listener. Require isolated ports.
    with contextlib.ExitStack() as stack:
        for lo, hi in [(48906, 48908), (49006, 49008), (49030, 49038), (49066, 49068)]:
            for port in range(lo, hi + 1):
                sock = stack.enter_context(socket.socket())
                try:
                    sock.bind(('127.0.0.1', port))
                except OSError as exc:
                    raise RuntimeError(f'Port {port} unavailable. Use an isolated container.') from exc


def run(args):
    root = args.dest.resolve()
    if root.is_relative_to(HERE.parents[2]):
        raise ValueError('Use a fresh private destination outside the repository')
    if sys.version_info[:2] != (3, 12) or platform.python_implementation() != 'CPython':
        raise ValueError('Offline wheels require CPython 3.12')
    if sys.platform != 'linux' or platform.machine() != 'x86_64':
        raise ValueError('Native kit requires Linux x86-64')
    if not args.kit.is_file():
        raise ValueError('Supply the private offline ZIP')
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    if shutil.disk_usage(root).free < 2 * 1024**3:
        raise ValueError('Allow at least 2 GiB of free space after copying the ZIP')
    src = root / 'inputs'
    work = root / 'work'
    unpack(args.kit, src)
    work.mkdir()
    shutil.copyfile(src / 'historic.txt', work / 'historic.txt')
    shutil.copytree(src / 'seed', work / 'fresh')
    env = dict(PATH=os.defpath, HOME=str(root), LANG='C.UTF-8', FEMM_DIR=str(src / BIN),
               QT_QPA_PLATFORM='offscreen', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PIP_CONFIG_FILE=os.devnull)
    wheels = sorted((src / 'wheels').glob('*.whl'))
    if len(wheels) != WHEEL_COUNT:
        raise ValueError('Incomplete wheel set')

    def call(*cmd):
        subprocess.run(cmd, cwd=root, env=env, check=True)

    python = root / 'venv/bin/python'
    call(sys.executable, '-I', '-m', 'venv', root / 'venv')
    call(python, '-I', '-m', 'pip', '--disable-pip-version-check', 'install',
         '--no-index', '--no-cache-dir', '--no-deps', *wheels)
    call(python, '-I', '-m', 'pip', 'check')
    call(python, '-I', '-c',
         "import platform,numpy,torch; print(platform.platform(),platform.python_version(),"
         "numpy.__version__,torch.__version__); assert torch.__version__=='2.8.0+cpu'")
    base = ['--book', src / 'book', '--assets', src / 'assets', '--archive', src / 'archive']
    common = [*base, '--work', work, '--trial', src / 'trial', '--workers', str(args.workers)]

    def stage(name, *params):
        print('Running', name, flush=True)
        call(python, '-E', '-s', '-B', HERE / name, *params)

    # Start with a policy-only replay. A missing cache value here is an error.
    stage('replay_ppo.py', *common)
    if args.preflight:
        print('Preflight passed. No FEMM solves requested.')
        return
    check_ports()
    stage('fresh.py', *base, '--work', work / 'fresh', '--workers', str(args.workers),
          '--port', '48900')
    stage('prepare.py', *common)
    stage('plan.py', *common)
    stage('audit_paths.py', *common)
    stage('compare_native.py', '--work', work, '--plans-only')
    stage('verify.py', *common, '--port', '49030')
    stage('confirm.py', *common)
    results = work / 'results'
    stage('report.py', '--work', work, '--out', results)
    stage('account.py', '--work', work, '--trial', src / 'trial',
          '--out', results / 'accounting.csv')
    stage('diversity.py', '--work', work, '--out', results / 'diversity.csv')
    shutil.copyfile(work / 'confirmation.csv', results / 'confirmation.csv')
    stage('report.py', '--out', results)
    stage('compare_native.py', '--work', work)
    print('Verified outputs in', results)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kit', type=Path, required=True)
    p.add_argument('--dest', type=Path, required=True)
    p.add_argument('--workers', type=int, default=4, choices=range(1, 10))
    p.add_argument('--preflight', action='store_true', help='Stop after the cached policy replay')
    os.umask(0o077)
    run(p.parse_args())
